"""Evaluation: encrypted scoring against plaintext scoring on the test split, both modes.

Starts the scoring and bank services as separate uvicorn processes on free
ports (the bank gets a temporary keys folder, so fresh HE and HMAC keys), sends
every row of training/artifacts/test_split.csv through the bank's POST /apply,
first with the sigmoid at the bank ("logit" HE profile), then with it at the
scorer ("poly" profile, degree-5 polynomial), and compares with plaintext
scoring of the same rows. Measures (PROJECT_PLAN.md, "What we measure"): HE
error against each mode's plaintext reference (exact sigmoid / plaintext
polynomial), error against the exact sigmoid, decision agreement with exact
plaintext scoring, latency, sizes, mask range and model quality. Writes
evaluation/results.json (every number, per-row data per mode, CKKS parameters,
versions, date, machine) and evaluation/results.md (one table, a column per mode).

Run:  python -m evaluation.run [--rows N] [--out-dir DIR]
Needs `python -m training.train` first.

The evaluator is not a party to the protocol, so it may read model.json to
compute the plaintext reference. bank_service and ui never read model.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from bank_service.cli import fake_national_id
from bank_service.config import REPO_ROOT, BankConfig
from bank_service.core import Preprocessing, sigmoid
from common import he
from common.sigmoid_poly import SigmoidPoly

ARTIFACTS = REPO_ROOT / "training" / "artifacts"
TEST_SPLIT = ARTIFACTS / "test_split.csv"
MODEL = ARTIFACTS / "model.json"           # evaluator only, see module docstring
PREPROCESSING = ARTIFACTS / "preprocessing.json"
METRICS = ARTIFACTS / "metrics.json"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent

STEPS = ("prepare", "encrypt", "scorer_call", "decrypt", "total")
# The scorer's GET /activity keeps the last 50 scores; reading it every 40 rows
# means no score drops out between reads.
ACTIVITY_EVERY = 40
# sigmoid_location -> HE profile (bank_service/config.py, PROFILE_FOR).
MODES = {"bank": "logit", "scorer": "poly"}
MODE_TITLES = {"bank": "Sigmoid at the bank", "scorer": "Sigmoid at the scorer"}
PACKAGES = ("tenseal", "numpy", "scikit-learn", "pandas", "fastapi", "uvicorn", "httpx", "pydantic")


# --- services ----------------------------------------------------------------

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Service:
    """One uvicorn process; output goes to log_path."""

    def __init__(self, app: str, env: dict, log_path: Path):
        self.app, self.env, self.log_path = app, env, log_path
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen | None = None

    def start(self, timeout: float = 60) -> None:
        with self.log_path.open("a") as log:
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", self.app,
                 "--host", "127.0.0.1", "--port", str(self.port)],
                cwd=REPO_ROOT, env=self.env, stdout=log, stderr=subprocess.STDOUT,
            )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.app} exited:\n{self.log_path.read_text()}")
            try:
                if httpx.get(self.url + "/health", timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise RuntimeError(f"{self.app} did not start:\n{self.log_path.read_text()}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# --- plaintext reference ---------------------------------------------------------

class PlaintextModel:
    """w . scale(x) + b, the sigmoid and the polynomial, in-process. Evaluator only."""

    def __init__(self) -> None:
        model = json.loads(MODEL.read_text())
        self.w = np.array(model["weights"], float)
        self.b = float(model["bias"])
        self.pre = Preprocessing.load(PREPROCESSING)
        self.poly = SigmoidPoly.load()

    def score(self, features: dict) -> tuple[float, float]:
        z = float(self.pre.transform(features) @ self.w + self.b)
        return z, sigmoid(z)

    def poly_probability(self, z: float) -> float:
        """The plaintext polynomial at z, clamped as the bank clamps it."""
        return min(1.0, max(0.0, self.poly(z)))


# --- statistics ------------------------------------------------------------------

def median_p95(values: list[float]) -> dict:
    return {"median": float(np.median(values)), "p95": float(np.percentile(values, 95)), "n": len(values)}


def machine_info() -> dict:
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }


def versions() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def ckks_parameters(n_features: int, profile: str = "logit") -> dict:
    prof = he.PROFILES[profile]
    return {
        "scheme": "CKKS",
        "profile": profile,
        "poly_modulus_degree": he.POLY_MODULUS_DEGREE,
        "coeff_mod_bit_sizes": list(prof.coeff_mod_bit_sizes),
        "global_scale": f"2^{prof.scale_bits}",
        "minimal_galois_keys": he.USE_MINIMAL_GALOIS_KEYS,
        "rotation_steps": he.rotation_steps(n_features) if he.USE_MINIMAL_GALOIS_KEYS else "all powers of two",
        "scorer_context_keys": (
            "Galois and relinearisation keys (no secret or public key)" if prof.relin_keys
            else "Galois keys only (no secret, public or relinearisation keys)"
        ),
        "mask_bound": prof.mask_bound,
        "mask_range": f"[-2^{int(math.log2(prof.mask_bound))}, 2^{int(math.log2(prof.mask_bound))}]",
    }


# --- the run ---------------------------------------------------------------------

def collect_activity(scorer: Service, seen: dict) -> None:
    """Add the scorer's /activity records to `seen`, keyed by fingerprint."""
    resp = httpx.get(scorer.url + "/activity", timeout=10)
    resp.raise_for_status()
    for rec in resp.json()["records"]:
        seen[(rec["pseudonym"], rec["ciphertext_sha256"], rec["timestamp"])] = rec


def score_rows(http, bank: Service, scorer: Service, data, plain, thresholds, location: str,
               say) -> tuple[list[dict], dict]:
    """Every row through POST /apply with this sigmoid_location; per-row data and /activity."""
    names = plain.pre.feature_order
    n = len(data)
    per_row: list[dict] = []
    activity: dict = {}
    for i, (_, row) in enumerate(data.iterrows(), start=1):
        features = {k: int(row[k]) for k in names}
        national_id = fake_national_id(int(row["row_id"]))
        t0 = time.perf_counter()
        resp = http.post(bank.url + "/apply", json={
            "national_id": national_id, "features": features, "sigmoid_location": location})
        round_trip_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code != 200:
            raise RuntimeError(f"row {row['row_id']} ({location}): /apply {resp.status_code}")
        body = resp.json()
        if body.get("sigmoid_location") != location:
            raise RuntimeError(f"row {row['row_id']}: bank answered for {body.get('sigmoid_location')}")

        t0 = time.perf_counter()
        z_plain, p_plain = plain.score(features)
        plain_ms = (time.perf_counter() - t0) * 1000
        if not math.isclose(p_plain, float(row["plaintext_probability"]), abs_tol=1e-12):
            raise RuntimeError(f"row {row['row_id']}: model.json disagrees with test_split.csv")
        # The plaintext reference the HE result should match: exact sigmoid, or the polynomial.
        p_reference = p_plain if location == "bank" else plain.poly_probability(z_plain)
        pseudonym_json = json.dumps(
            {"pseudonym": body["pseudonym"], "features": features}, separators=(",", ":"))
        per_row.append({
            "row_id": int(row["row_id"]),
            "pseudonym": body["pseudonym"],
            "p_encrypted": body["probability_of_default"],
            "p_reference": p_reference,
            "p_plaintext": p_plain,
            "logit_encrypted": body["logit"],
            "logit_plaintext": z_plain,
            "decision_encrypted": body["decision"],
            "decision_plaintext": thresholds.decide(p_plain),
            "ciphertext_bytes": body["ciphertext_bytes"],
            "encrypted_logit_bytes": body["encrypted_logit_bytes"],
            "plaintext_json_bytes": len(pseudonym_json.encode()),
            "timings_ms": body["timings_ms"],
            "round_trip_ms": round_trip_ms,
            "plaintext_ms": plain_ms,
        })
        if i % ACTIVITY_EVERY == 0 or i == n:
            collect_activity(scorer, activity)
            say(f"  {location}: {i}/{n}")
    profile = MODES[location]
    return per_row, {k: v for k, v in activity.items() if v.get("profile", "logit") == profile}


def run(rows: int | None = None, out_dir: Path = DEFAULT_OUT_DIR, quiet: bool = False) -> dict:
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    data = pd.read_csv(TEST_SPLIT)
    if rows is not None:
        data = data.head(rows)
    n = len(data)
    if n < 2:
        raise ValueError("need at least 2 rows (the first is reported separately)")

    plain = PlaintextModel()
    thresholds = BankConfig.load().thresholds

    collected: dict[str, tuple[list[dict], dict]] = {}
    with tempfile.TemporaryDirectory(prefix="he-eval-") as tmp:
        tmp = Path(tmp)
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        scorer = Service("scoring_service.main:app",
                         {**env, "SCORER_DEMO_ENDPOINTS": "true"}, tmp / "scorer.log")
        # The bank starts in mode "bank"; the poly keys are made on the first
        # request with sigmoid_location = "scorer" (bank_service/main.py).
        bank_env = {**env, "BANK_KEYS_DIR": str(tmp / "keys"), "BANK_SIGMOID_LOCATION": "bank"}
        bank = None
        try:
            scorer.start()
            bank_env["BANK_SCORER_URL"] = scorer.url
            bank = Service("bank_service.main:app", bank_env, tmp / "bank.log")
            bank.start()
            say(f"scorer {scorer.url}, bank {bank.url}; scoring {n} rows in each mode")
            with httpx.Client(timeout=120) as http:
                for location in MODES:
                    collected[location] = score_rows(http, bank, scorer, data, plain, thresholds,
                                                     location, say)
                summary = http.get(scorer.url + "/contexts/summary").json()
        finally:
            if bank:
                bank.stop()
            scorer.stop()

    results = summarise(collected, summary, thresholds, plain)
    write_results(results, Path(out_dir))
    return results


def _stats(values: list[float]) -> dict:
    return {"median": statistics.median(values), "mean": statistics.fmean(values), "max": max(values)}


def summarise_mode(location: str, per_row: list[dict], activity: dict, summary: dict, plain) -> dict:
    n = len(per_row)
    profile = MODES[location]
    he_err = [abs(r["p_encrypted"] - r["p_reference"]) for r in per_row]
    vs_exact = [abs(r["p_encrypted"] - r["p_plaintext"]) for r in per_row]
    disagree = [r["row_id"] for r in per_row if r["decision_encrypted"] != r["decision_plaintext"]]

    first, rest = per_row[0], per_row[1:]
    latency = {s: median_p95([r["timings_ms"][s] for r in rest]) for s in STEPS}

    # Scorer-side compute time, matched to our rows by pseudonym (one record per
    # pseudonym in this mode: the activity was filtered by profile).
    by_pseudonym: dict[str, list[float]] = {}
    for rec in activity.values():
        by_pseudonym.setdefault(rec["pseudonym"], []).append(rec["compute_ms"])
    compute = [by_pseudonym[r["pseudonym"]][0] for r in per_row if r["pseudonym"] in by_pseudonym]
    if len(compute) != n or any(len(v) != 1 for v in by_pseudonym.values()):
        raise RuntimeError(f"{location}: scorer activity covers {len(compute)} of {n} rows")
    scorer_compute = {**median_p95(compute[1:]), "first_ms": compute[0]}

    contexts = [c for c in summary["contexts"] if c.get("profile", "logit") == profile]
    if len(contexts) != 1:
        raise RuntimeError(f"expected one {profile} context, scorer has {len(contexts)}")
    ct = [r["ciphertext_bytes"] for r in per_row]
    # POST /score body: {"pseudonym", "context_id", "ciphertext" (base64), "profile"} as JSON.
    envelope = len(json.dumps({"pseudonym": "0" * 64, "context_id": contexts[0]["context_id"],
                               "ciphertext": "", "profile": profile}, separators=(",", ":")))
    request_body = [envelope + 4 * math.ceil(b / 3) for b in ct]
    plain_json = [r["plaintext_json_bytes"] for r in per_row]

    out = {
        "sigmoid_location": location,
        "ckks": ckks_parameters(plain.pre.n_features, profile),
        "score_error": {
            "reference": "exact sigmoid" if location == "bank" else "plaintext polynomial (clamped)",
            "he_error_vs_reference": _stats(he_err),
            "error_vs_exact_sigmoid": _stats(vs_exact),
        },
        "decision_agreement": {"agree": n - len(disagree), "rows": n,
                               "share": (n - len(disagree)) / n, "disagreeing_row_ids": disagree,
                               "against": "exact plaintext sigmoid with the bank's thresholds"},
        "latency_ms": {
            "note": "steady_state: steps as timed inside the bank service (includes the bank -> "
                    "scorer HTTP hop). client_round_trip: POST /apply timed by this script, so two "
                    "HTTP hops (client -> bank -> scorer). 'first_request' includes registering "
                    "the public context with the scorer (and, with the sigmoid at the scorer, the "
                    "bank creating its poly keys, in the round trip only) and is excluded from the "
                    "medians and p95s.",
            "first_request": first["timings_ms"],
            "steady_state": latency,
            "client_round_trip": median_p95([r["round_trip_ms"] for r in rest])
            | {"first_ms": first["round_trip_ms"]},
            "scorer_compute": {**scorer_compute,
                               "note": f"compute_ms from the scorer's GET /activity, read every "
                                       f"{ACTIVITY_EVERY} rows and combined by fingerprint; covers "
                                       f"all {n} rows"},
        },
        "size_bytes": {
            "context_one_time": contexts[0]["size_bytes"],
            "ciphertext_per_request": median_p95(ct) | {"min": min(ct), "max": max(ct)},
            "score_request_body_per_request": median_p95(request_body),
            "encrypted_result_per_response": median_p95([r["encrypted_logit_bytes"] for r in per_row]),
            "plaintext_json_per_request": median_p95(plain_json),
            "plaintext_json_note": "compact JSON {pseudonym, features}: what the bank would send without HE",
        },
        "per_row": per_row,
    }
    if location == "bank":
        offset = [r["logit_encrypted"] - r["logit_plaintext"] for r in per_row]
        out["score_error"]["logit_offset"] = {"mean": statistics.fmean(offset), "std": statistics.pstdev(offset),
                                              "min": min(offset), "max": max(offset)}
    return out


def summarise(collected: dict, summary: dict, thresholds, plain) -> dict:
    n = len(next(iter(collected.values()))[0])
    model_quality = json.loads(METRICS.read_text())
    all_rows = [r for per_row, _ in collected.values() for r in per_row]
    return {
        "date_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "rows": n,
        "dataset": model_quality.get("dataset"),
        "thresholds": {"approve_below": thresholds.approve_below, "reject_from": thresholds.reject_from},
        "sigmoid_poly": {"degree": plain.poly.degree, "R": plain.poly.R,
                         "coefficients_z": list(plain.poly.coefficients),
                         "max_abs_scaled_feature": plain.poly.max_abs_scaled_feature},
        "versions": versions(),
        "machine": machine_info(),
        "plaintext_in_process_ms": median_p95([r["plaintext_ms"] for r in all_rows]),
        "model_quality": {k: model_quality[k] for k in
                          ("test_accuracy", "test_auc", "baseline_accuracy", "decision_threshold",
                           "n_train", "n_test", "seed")},
        "modes": {loc: summarise_mode(loc, per_row, activity, summary, plain)
                  for loc, (per_row, activity) in collected.items()},
    }


# --- output ----------------------------------------------------------------------

def _kb(b: float) -> str:
    return f"{b / 1000:.0f} KB" if b >= 10_000 else f"{b:.0f} B"


def markdown(r: dict) -> str:
    modes = [r["modes"][loc] for loc in MODES]
    m, pl = r["model_quality"], r["plaintext_in_process_ms"]
    mach = r["machine"]

    def ms(d):
        return f"{d['median']:.2f} / {d['p95']:.2f} ms"

    def err(d):
        return f"{d['median']:.1e} / {d['mean']:.1e} / {d['max']:.1e}"

    def per_mode(f):
        return [f(x) for x in modes]

    def offset(x):
        off = x["score_error"].get("logit_offset")
        if off is None:
            return "– (the bank never has a logit)"
        return f"{off['mean']:.2e} ± {off['std']:.1e} ({off['min']:.2e} to {off['max']:.2e})"

    steps = (("prepare", "prepare (scale + pseudonym)"), ("encrypt", "encrypt"),
             ("scorer_call", "scorer call (HTTP + HE compute)"), ("decrypt", "decrypt + decide"),
             ("total", "total inside the bank"))
    rows = [
        ("HE error vs its plaintext reference (median / mean / max)",
         per_mode(lambda x: f"{err(x['score_error']['he_error_vs_reference'])} (vs "
                            f"{x['score_error']['reference'].replace(' (clamped)', '')})")),
        ("Error vs exact sigmoid (median / mean / max)",
         per_mode(lambda x: err(x["score_error"]["error_vs_exact_sigmoid"]))),
        ("Logit offset z_enc − z_plain (mean ± std, range)", per_mode(offset)),
        ("Decision agreement with exact plaintext (approve / review / reject)",
         per_mode(lambda x: f"{x['decision_agreement']['agree']} / {x['decision_agreement']['rows']} "
                            f"({x['decision_agreement']['share']:.1%})")),
        *[(f"Latency: {name} (median / p95)", per_mode(lambda x, k=key: ms(x["latency_ms"]["steady_state"][k])))
          for key, name in steps],
        ("Latency: scorer HE compute only (median / p95)",
         per_mode(lambda x: ms(x["latency_ms"]["scorer_compute"]))),
        ("Latency: client round trip of POST /apply (median / p95)",
         per_mode(lambda x: ms(x["latency_ms"]["client_round_trip"]))),
        ("Latency: first request, scorer call incl. context registration / client round trip",
         per_mode(lambda x: f"{x['latency_ms']['first_request']['scorer_call']:.0f} ms / "
                            f"{x['latency_ms']['client_round_trip']['first_ms']:.0f} ms")),
        ("Size: public context, sent once", per_mode(lambda x: f"{x['size_bytes']['context_one_time'] / 1e6:.1f} MB")),
        ("Size: request ciphertext (raw / base64 JSON body)",
         per_mode(lambda x: f"{_kb(x['size_bytes']['ciphertext_per_request']['median'])} / "
                            f"{_kb(x['size_bytes']['score_request_body_per_request']['median'])}")),
        ("Size: reply (encrypted result)",
         per_mode(lambda x: _kb(x["size_bytes"]["encrypted_result_per_response"]["median"]))),
        ("Mask on the reply's other slots", per_mode(lambda x: x["ckks"]["mask_range"])),
        ("CKKS chain / scale", per_mode(lambda x: f"{x['ckks']['coeff_mod_bit_sizes']} / {x['ckks']['global_scale']}")),
    ]
    pj = modes[0]["size_bytes"]["plaintext_json_per_request"]["median"]
    lines = [
        f"# Evaluation results ({r['rows']} test rows, both modes)",
        "",
        f"| Measure | {MODE_TITLES['bank']} | {MODE_TITLES['scorer']} |",
        "|---|---|---|",
        *[f"| {k} | {a} | {b} |" for k, (a, b) in rows],
        "",
        f"Same features as plain JSON: {_kb(pj)}. Plaintext scoring in-process: "
        f"{pl['median'] * 1000:.1f} µs / {pl['p95'] * 1000:.1f} µs (median / p95). "
        f"Model: test accuracy {m['test_accuracy']:.3f} (baseline {m['baseline_accuracy']:.3f}), "
        f"AUC {m['test_auc']:.3f}.",
        "",
        "HE error: against the exact sigmoid with the sigmoid at the bank, against the plaintext "
        "degree-5 polynomial (clamped to [0, 1]) with the sigmoid at the scorer. Decision agreement "
        "is always against the exact plaintext sigmoid; at the scorer the bank compares the "
        "polynomial with its thresholds mapped through the polynomial.",
        "",
        "Latency excludes the first request (reported on its own line; its round trip with the "
        "sigmoid at the scorer also includes the bank creating its poly keys). The client round trip "
        "includes two HTTP hops (client → bank → scorer). Scorer HE compute covers all "
        f"{r['rows']} rows (compute_ms from the scorer's GET /activity).",
        f"N={modes[0]['ckks']['poly_modulus_degree']}, Galois keys for steps "
        f"{modes[0]['ckks']['rotation_steps']}. TenSEAL {r['versions']['tenseal']}, Python "
        f"{mach['python']}, {mach['platform']}, {mach['cpu_count']} CPUs. Run {r['date_utc']}. "
        f"Full data: results.json.",
        "",
    ]
    return "\n".join(lines)


def write_results(results: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (out_dir / "results.md").write_text(markdown(results))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", type=int, default=None, help="first N rows only (default: all)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    if not TEST_SPLIT.exists():
        print("test_split.csv missing; run python -m training.train", file=sys.stderr)
        return 1
    results = run(args.rows, args.out_dir)
    print()
    print(markdown(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
