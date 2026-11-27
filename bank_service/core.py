"""Bank-side scoring: scale, pseudonymise, encrypt, call the scorer, decrypt, decide.

The bank holds the HE secret key, the HMAC key and the scaler. It never reads
the model weights (training/artifacts/model.json belongs to the scorer).

sigmoid_location "bank" (default): the scorer returns the encrypted logit and
the bank applies the exact sigmoid. "scorer": the scorer returns the encrypted
p(logit) for the public polynomial in common/sigmoid_poly.json; the bank clamps
it to [0, 1] and compares it with its thresholds mapped through p, which gives
the exact sigmoid's decision for every logit because p is strictly increasing.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from bank_service import keys as keystore
from bank_service.config import PROFILE_FOR, BankConfig, Decision, SigmoidLocation, Thresholds
from bank_service.scorer_client import ScorerClient
from common import he
from common.sigmoid_poly import SigmoidPoly

log = logging.getLogger("bank_service")


@dataclass(frozen=True)
class Preprocessing:
    feature_order: list[str]
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def load(cls, path: Path) -> Preprocessing:
        data = json.loads(Path(path).read_text())
        order = list(data["feature_order"])
        mean, scale = np.array(data["scaler_mean"], float), np.array(data["scaler_scale"], float)
        if not len(order) == len(mean) == len(scale):
            raise ValueError(f"{path}: feature_order, scaler_mean and scaler_scale differ in length")
        return cls(order, mean, scale)

    @property
    def n_features(self) -> int:
        return len(self.feature_order)

    def transform(self, features: Mapping[str, float]) -> np.ndarray:
        """Scale named features into a vector in the exported feature order."""
        if set(features) != set(self.feature_order):
            raise ValueError("features do not match feature_order")
        raw = np.array([float(features[name]) for name in self.feature_order])
        return (raw - self.mean) / self.scale


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class OutsidePolyDomain(ValueError):
    """A scaled feature lies outside the range poly mode supports.

    `features` names the offending features (names only, never values) and
    `limit` is the bound on |scaled value|.
    """

    def __init__(self, features: list[str], limit: float):
        super().__init__("applicant is outside the range the scorer-side sigmoid supports")
        self.features = features
        self.limit = limit


def make_pseudonym(hmac_key: bytes, national_id: str) -> str:
    return hmac.new(hmac_key, national_id.encode("utf-8"), hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class ScoreResult:
    pseudonym: str
    probability_of_default: float
    decision: Decision
    logit: float | None          # None in "scorer" mode: the bank never sees it
    ciphertext_bytes: int
    encrypted_logit_bytes: int
    timings_ms: dict[str, float]
    sigmoid_location: SigmoidLocation = "bank"


class Bank:
    def __init__(
        self,
        preprocessing: Preprocessing,
        keys: keystore.BankKeys,
        scorer: ScorerClient,
        thresholds: Thresholds,
        sigmoid_location: SigmoidLocation = "bank",
        poly: SigmoidPoly | None = None,
    ):
        self.preprocessing = preprocessing
        self.keys = keys
        self.scorer = scorer
        self.thresholds = thresholds
        self.sigmoid_location = sigmoid_location
        if keys.profile != PROFILE_FOR[sigmoid_location]:
            raise ValueError(f"sigmoid_location {sigmoid_location} needs {PROFILE_FOR[sigmoid_location]} keys")
        if sigmoid_location == "scorer":
            self.poly = poly or SigmoidPoly.load()
            # p is strictly increasing, so p < p(logit(t)) iff sigmoid(z) < t.
            self.decision_thresholds = Thresholds(
                approve_below=self.poly.threshold(thresholds.approve_below),
                reject_from=self.poly.threshold(thresholds.reject_from),
            )
        else:
            self.poly = None
            self.decision_thresholds = thresholds

    @classmethod
    def from_config(cls, config: BankConfig, http: httpx.Client | None = None) -> Bank:
        pre = Preprocessing.load(config.preprocessing_path)
        keys = keystore.load_or_create(config.keys_dir, pre.n_features, config.profile)
        poly = SigmoidPoly.load() if config.sigmoid_location == "scorer" else None
        keystore.check_pair(keys, pre.n_features, poly)
        scorer = ScorerClient(
            config.scorer_url, keys.public_context, keys.scorer_context_path, http=http,
            profile=keys.profile,
        )
        return cls(pre, keys, scorer, config.thresholds, config.sigmoid_location, poly)

    def pseudonym(self, national_id: str) -> str:
        return make_pseudonym(self.keys.hmac_key, national_id)

    def score(self, national_id: str, features: Mapping[str, float]) -> ScoreResult:
        timings: dict[str, float] = {}
        start = t = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal t
            now = time.perf_counter()
            timings[name] = round((now - t) * 1000, 2)
            t = now

        pseudonym = self.pseudonym(national_id)
        x = self.preprocessing.transform(features)
        if self.poly is not None and np.max(np.abs(x)) > self.poly.max_abs_scaled_feature:
            # Beyond the domain the logit could leave the range CKKS decrypts
            # correctly with the poly chain, and the result would be garbage.
            limit = self.poly.max_abs_scaled_feature
            raise OutsidePolyDomain(
                [n for n, v in zip(self.preprocessing.feature_order, x) if abs(v) > limit], limit
            )
        lap("prepare")
        ciphertext = he.encrypt_vector(self.keys.he_context, x)
        lap("encrypt")
        encrypted = self.scorer.score(pseudonym, ciphertext)
        lap("scorer_call")
        value = he.decrypt_logit(self.keys.he_context, encrypted)
        if self.poly is None:
            logit: float | None = value
            probability = sigmoid(value)
        else:
            logit = None
            probability = min(1.0, max(0.0, value))
        decision = self.decision_thresholds.decide(probability)
        lap("decrypt")
        timings["total"] = round((time.perf_counter() - start) * 1000, 2)

        # Pseudonym, decision, sizes and timings only: no national ID, features,
        # logit or probability.
        log.info(
            "apply pseudonym=%s decision=%s sigmoid_location=%s ciphertext_bytes=%d "
            "logit_bytes=%d encrypt_ms=%.1f scorer_ms=%.1f total_ms=%.1f",
            pseudonym, decision, self.sigmoid_location, len(ciphertext), len(encrypted),
            timings["encrypt"], timings["scorer_call"], timings["total"],
        )
        return ScoreResult(
            pseudonym=pseudonym,
            probability_of_default=probability,
            decision=decision,
            logit=logit,
            ciphertext_bytes=len(ciphertext),
            encrypted_logit_bytes=len(encrypted),
            timings_ms=timings,
            sigmoid_location=self.sigmoid_location,
        )
