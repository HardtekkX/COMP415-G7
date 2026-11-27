"""Scoring service (plays KKB / Findeks): encrypted logistic-regression logit.

Holds the model weights in plaintext and never sees the applicant's data. The
bank registers its public CKKS context once (POST /contexts); each POST /score
then carries a pseudonym, the context_id, the profile and one encrypted feature
vector, and gets back the encrypted logit w . x + b ("logit" profile) or the
encrypted polynomial sigmoid p(w . x + b) ("poly" profile). The profile is read
from the context's own parameters; a request for the other profile gets 409.
Only the bank can decrypt the result; every slot but slot 0 is masked.

Logging is limited to pseudonyms, context IDs, byte sizes, timings and status
codes. Request bodies are never logged, and validation errors do not echo input.

Run:  uvicorn scoring_service.main:app --port 8001
Env:  SCORER_MODEL_PATH       weights and bias (default training/artifacts/model.json)
      SCORER_SIGMOID_POLY_PATH  public sigmoid polynomial (default common/sigmoid_poly.json)
      SCORER_MAX_CONTEXTS     contexts kept in memory, oldest evicted (default 100)
      SCORER_DEMO_ENDPOINTS   GET /activity and GET /contexts/summary for the demo
                              screen (default true; false answers 404). They have
                              no authentication: a real deployment would turn them
                              off or put them behind authentication.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import tenseal as ts
from fastapi import FastAPI, HTTPException

from common import he
from common.sigmoid_poly import SigmoidPoly
from common.api import configure_logger, quiet_validation_errors
from common.schemas import (
    ACTIVITY_FINGERPRINT_HEX,
    ACTIVITY_SLICE_CHARS,
    ActivityRecord,
    ActivityResponse,
    ContextInfo,
    ContextRequest,
    ContextResponse,
    ContextSummary,
    HealthResponse,
    ScoreRequest,
    ScoreResponse,
    b64encode,
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "training" / "artifacts" / "model.json"
SIGMOID_POLY_PATH = Path(__file__).resolve().parent.parent / "common" / "sigmoid_poly.json"
DEFAULT_MAX_CONTEXTS = 100
ACTIVITY_SIZE = 50

log = logging.getLogger("scoring_service")


@dataclass(frozen=True)
class Model:
    weights: list[float]
    bias: float

    @classmethod
    def load(cls, path: Path) -> Model:
        """model.json holds only weights and bias; the feature count is len(weights)."""
        data = json.loads(Path(path).read_text())
        weights = [float(w) for w in data["weights"]]
        if not weights:
            raise ValueError(f"{path}: no weights")
        return cls(weights=weights, bias=float(data["bias"]))

    @property
    def n_features(self) -> int:
        return len(self.weights)

    def logit_bound(self, max_abs_feature: float) -> float:
        """Largest |w . x + b| for any x with every |x_i| <= max_abs_feature."""
        return abs(self.bias) + max_abs_feature * sum(abs(w) for w in self.weights)

    def supports_poly(self, poly: SigmoidPoly) -> bool:
        """Poly mode is safe only if every in-domain logit stays where CKKS decrypts it."""
        return self.logit_bound(poly.max_abs_scaled_feature) <= poly.max_abs_logit


class ContextStore:
    """Public contexts in memory, capped at max_size; the oldest is evicted first.

    About 3 MB each, so the cap bounds memory however many uploads arrive.
    """

    def __init__(self, max_size: int):
        if max_size < 1:
            raise ValueError("max_size must be at least 1")
        self.max_size = max_size
        self._items: OrderedDict[str, tuple[ts.Context, str]] = OrderedDict()
        # Serialised size and registration time per context, for GET /contexts/summary.
        # The context bytes themselves are not kept.
        self._info: dict[str, ContextInfo] = {}
        self._lock = threading.Lock()

    def add(self, ctx: ts.Context, profile: str, size_bytes: int) -> str:
        context_id = secrets.token_hex(16)
        info = ContextInfo(
            context_id=context_id, profile=profile, size_bytes=size_bytes, registered_at=_now()
        )
        with self._lock:
            self._items[context_id] = (ctx, profile)
            self._info[context_id] = info
            while len(self._items) > self.max_size:
                evicted, _ = self._items.popitem(last=False)
                del self._info[evicted]
                log.info("context evicted context_id=%s", evicted)
        return context_id

    def get(self, context_id: str) -> tuple[ts.Context, str] | None:
        """(context, profile), or None if unknown or evicted."""
        with self._lock:
            return self._items.get(context_id)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def contexts(self) -> list[ts.Context]:
        with self._lock:
            return [ctx for ctx, _ in self._items.values()]

    def summary(self) -> ContextSummary:
        with self._lock:
            infos = [self._info[cid] for cid in self._items]
        return ContextSummary(count=len(infos), max_contexts=self.max_size, contexts=infos)


class ActivityLog:
    """The last `max_size` successful scores, for the demo's scorer screen.

    Records hold only what the scorer may log plus, for the ciphertext it
    received and the encrypted logit it returned, a base64 slice from the middle
    and a short SHA-256 fingerprint.
    """

    def __init__(self, max_size: int = ACTIVITY_SIZE):
        self._records: deque[ActivityRecord] = deque(maxlen=max_size)
        self._lock = threading.Lock()

    def add(self, record: ActivityRecord) -> None:
        with self._lock:
            self._records.append(record)

    def newest_first(self) -> list[ActivityRecord]:
        with self._lock:
            return list(reversed(self._records))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _b64_middle(data: bytes) -> str:
    """ACTIVITY_SLICE_CHARS base64 characters from the middle of `data`.

    The start of a serialized ciphertext is a header that barely changes between
    requests; the middle is encrypted payload. Only the needed bytes are encoded:
    starting on a 3-byte boundary gives the same characters as slicing the full
    base64 string at that point.
    """
    n = ACTIVITY_SLICE_CHARS // 4 * 3
    start = max(0, (len(data) - n) // 2) // 3 * 3
    return b64encode(data[start : start + n])[:ACTIVITY_SLICE_CHARS]


def _fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:ACTIVITY_FINGERPRINT_HEX]


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


def create_app(
    model_path: Path | str | None = None,
    max_contexts: int | None = None,
    demo_endpoints: bool | None = None,
    sigmoid_poly_path: Path | str | None = None,
) -> FastAPI:
    model = Model.load(Path(model_path or os.environ.get("SCORER_MODEL_PATH", DEFAULT_MODEL_PATH)))
    poly = SigmoidPoly.load(
        sigmoid_poly_path or os.environ.get("SCORER_SIGMOID_POLY_PATH", SIGMOID_POLY_PATH)
    )
    poly_ok = model.supports_poly(poly)
    store = ContextStore(
        max_contexts or int(os.environ.get("SCORER_MAX_CONTEXTS", DEFAULT_MAX_CONTEXTS))
    )
    activity = ActivityLog()
    if demo_endpoints is None:
        demo_endpoints = _env_flag("SCORER_DEMO_ENDPOINTS", True)

    app = FastAPI(title="Scoring service")
    app.state.model = model
    app.state.poly = poly
    app.state.contexts = store
    app.state.activity = activity

    quiet_validation_errors(app)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse()

    # Plain `def` endpoints: FastAPI runs them in its threadpool, so the HE work
    # does not block the event loop.
    @app.post("/contexts", response_model=ContextResponse)
    def register_context(req: ContextRequest) -> ContextResponse:
        start = time.perf_counter()
        try:
            ctx = he.load_public_context(req.context)
            profile = he.context_profile(ctx)
        except Exception:
            # Covers unparsable bytes, a context that holds a secret key, and
            # parameters that match no profile.
            log.info("context rejected size_bytes=%d status=400", len(req.context))
            raise HTTPException(400, "not a valid public CKKS context") from None
        if profile == "poly" and not poly_ok:
            log.info("context rejected size_bytes=%d status=400", len(req.context))
            raise HTTPException(400, "poly profile not supported for this model") from None
        context_id = store.add(ctx, profile, len(req.context))
        log.info(
            "context registered context_id=%s profile=%s size_bytes=%d ms=%.1f",
            context_id, profile, len(req.context), _ms_since(start),
        )
        return ContextResponse(context_id=context_id)

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest) -> ScoreResponse:
        start = time.perf_counter()
        size = len(req.ciphertext)

        def reject(status: int, detail: str) -> HTTPException:
            log.info(
                "score rejected pseudonym=%s context_id=%s ciphertext_bytes=%d status=%d",
                req.pseudonym, req.context_id, size, status,
            )
            return HTTPException(status, detail)

        entry = store.get(req.context_id)
        if entry is None:
            raise reject(404, "unknown context_id; register the context again")
        ctx, profile = entry
        if req.profile != profile:
            raise reject(409, f"context_id belongs to the {profile} profile")
        try:
            enc_x = he.load_ciphertext(ctx, req.ciphertext)
        except Exception:
            raise reject(400, "ciphertext cannot be read with this context") from None
        if enc_x.size() != model.n_features:
            raise reject(422, f"vector length must be {model.n_features}")
        try:
            if profile == "poly":
                out = he.encrypted_sigmoid_poly(ctx, enc_x, model.weights, model.bias, poly)
            else:
                out = he.encrypted_logit(ctx, enc_x, model.weights, model.bias)
        except Exception:
            raise reject(400, "ciphertext cannot be scored") from None

        ms = _ms_since(start)
        log.info(
            "score pseudonym=%s context_id=%s profile=%s ciphertext_bytes=%d logit_bytes=%d ms=%.1f",
            req.pseudonym, req.context_id, profile, size, len(out), ms,
        )
        activity.add(
            ActivityRecord(
                timestamp=_now(),
                pseudonym=req.pseudonym,
                context_id=req.context_id,
                profile=profile,
                ciphertext_bytes=size,
                ciphertext_slice=_b64_middle(req.ciphertext),
                ciphertext_sha256=_fingerprint(req.ciphertext),
                result_slice=_b64_middle(out),
                result_sha256=_fingerprint(out),
                compute_ms=round(ms, 3),
            )
        )
        return ScoreResponse(pseudonym=req.pseudonym, encrypted_logit=out, profile=profile)

    # Demo screen only. No authentication: a real deployment would set
    # SCORER_DEMO_ENDPOINTS=false (both routes then answer 404) or put them
    # behind authentication.
    if demo_endpoints:

        @app.get("/activity", response_model=ActivityResponse)
        def get_activity() -> ActivityResponse:
            return ActivityResponse(records=activity.newest_first())

        @app.get("/contexts/summary", response_model=ContextSummary)
        def contexts_summary() -> ContextSummary:
            return store.summary()

    return app


configure_logger("scoring_service")
app = create_app()
