# CLAUDE.md

`PROJECT_PLAN.md` is the source of truth for this project. Read it before making
design decisions; if this file and the plan disagree, the plan wins.

## Goal

A bank obtains a credit score for a loan applicant from an external scoring
service (playing KKB / Findeks) without the scorer seeing the applicant's data.
The bank encrypts the features with CKKS homomorphic encryption, the scorer
computes a logistic-regression logit on the ciphertext, and only the bank can
decrypt it. Threat model: honest-but-curious scorer.

Due around 14 December 2026: ~2000-word report and ~30-minute live demo.

## Architecture

Two separate services plus one offline script.

- **Bank service** (`bank_service/`, FastAPI) — holds customer data, the HE secret
  key and the HMAC key. Scales features, builds the pseudonym
  `HMAC-SHA256(bank_key, national_id)`, encrypts, sends to the scorer, decrypts,
  applies the sigmoid and shows the decision (approve / review / reject).
- **Scoring service** (`scoring_service/`, FastAPI) — holds the model weights in
  plaintext. Receives the pseudonym, the public context and the ciphertext,
  computes `w · x + b` homomorphically, returns the encrypted logit.
- **Training script** (`training/`) — trains `LogisticRegression` on the public
  dataset and exports `model.json` (weights, bias: scorer only) and
  `preprocessing.json` (feature order, scaler: bank only).

The sigmoid runs at the bank after decryption, so the encrypted part is a single
dot product.

API (see plan; binary values as base64):
- `POST /contexts` on the scorer with `{context}` (public context, no secret
  key) → `{context_id}`. Registered once; the scorer keeps it in memory (at
  most 100, oldest evicted, so the bank must re-register on a 404). 400 for a
  context that holds a secret key or matches no HE profile, and for a "poly"
  context when the model is outside the polynomial's input domain.
- `POST /score` on the scorer with `{pseudonym, context_id, ciphertext,
  profile}` (`profile` "logit" or "poly", default "logit") →
  `{pseudonym, encrypted_logit, profile}`. 404 for an unknown `context_id`, 409
  for a `profile` other than the context's, 422 for a wrong vector length or a
  malformed field (pseudonym must be 64 lowercase hex).
- `GET /health` on both services → `{"status": "ok"}`.
- Demo only (scorer screen), off with `SCORER_DEMO_ENDPOINTS=false` (then 404):
  `GET /activity` → `{records}`, last 50 successful scores newest first, each
  `{timestamp, pseudonym, context_id, profile, ciphertext_bytes, ciphertext_slice,
  ciphertext_sha256, result_slice, result_sha256, compute_ms}` (slice = 64
  base64 chars from the middle; sha256 = first 16 hex chars over the raw bytes);
  `GET /contexts/summary` → `{count, max_contexts, contexts: [{context_id,
  profile, size_bytes, registered_at}]}`.

The scorer returns the summed logit, never element-wise `w_i * x_i` (the bank
could divide by `x_i` and recover the weights). The reply ciphertext has 4096
slots and the rotate-and-add sum leaves partial sums in slots 1..; the bank can
decode all slots, so before replying the scorer adds a fresh random plaintext
that is 0 in slot 0 and uniform in [-2^20, 2^20] elsewhere
(`common/he.py: mask_extra_slots`, `tests/test_slot_leak.py`). This stops
single-response weight recovery, not model extraction: because the bank chooses
`x` and gets the exact logit of a linear model, about 11 chosen queries
(features + 1) still reveal the weights and bias. That is out of scope for HE
(would need rate limiting, auditing, contracts). Do not claim the bank cannot
learn the weights; the rule that the bank never reads `model.json` stays.

## CKKS configuration (fixed, see plan)

N=8192, coefficient chain `[60, 40, 60]`, scale 2^40, Galois keys only for the
rotation steps the sum needs (derived from the vector length), scorer context
without secret key, public key or relinearisation keys. Lives in `common/he.py`;
`USE_MINIMAL_GALOIS_KEYS=false` falls back to TenSEAL's `generate_galois_keys()`.
Measured for 10 features: context 2.9 MB (one-off), ciphertext 235 KB, logit
error about 1e-6, about 4 ms per score in-process (about 6.6 ms median as
measured by the running service, with masking; see `evaluation/results.md`). This is the
`"logit"` HE profile, used when `sigmoid_location = "bank"` (default).

Poly mode (`sigmoid_location = "scorer"` in `bank_service/config.toml`, env
`BANK_SIGMOID_LOCATION`; details in the plan, "Poly mode"): `"poly"` profile,
N=8192, chain `[40, 34, 34, 34, 34, 42]`, scale 2^34, minimal Galois keys plus
relinearisation keys (no public key: manual evaluation). The scorer evaluates the
public degree-5 polynomial on R=5 from `common/sigmoid_poly.json` in y = z/5 (1/R
folded into weights and bias), then masks slots 1.. in [-2^8, 2^8]. The bank
clamps to [0, 1] and uses thresholds mapped through the polynomial (exact
sigmoid decisions for every logit, since p is strictly increasing), records
`sigmoid_location` with each decision, and refuses applicants with a scaled
feature outside [-6, 6] (422). Measured (`evaluation/results.md`, 300 rows):
error vs the plaintext polynomial at most 4.2e-5 (5.4e-5 over 13 key sets), up
to 0.012 off the exact sigmoid, 300/300 decisions, about 92 ms scorer compute
per score, context 13.6 MB, ciphertext 437 KB, reply 94 KB. `POST /apply` takes
an optional `sigmoid_location` that overrides the config per request (the UI's
toggle); the bank builds the other mode's keys on first use. The scorer reads a
context's profile from its parameters and answers 409 to a `POST /score` with
the other `profile`. Bank keys and cached context_id per profile (`keys/`,
`keys/poly/`), one HMAC key.

## Security rules for the code

- The HE secret key never leaves the bank service. The context sent to the scorer must be serialized without the secret key.
- The HMAC key stays in the bank service.
- The scoring service never receives names, national IDs or plaintext features.
- The bank service never reads the model weights. Training exports them to `training/artifacts/model.json` (scoring service only); the bank reads only `training/artifacts/preprocessing.json` (feature order and scaler).
- The scoring service must not log anything except pseudonyms, context IDs (random, issued by the scorer), the HE profile name ("logit" / "poly"), ciphertext sizes and timings.
- The bank service must not log national IDs or plaintext feature values. It logs pseudonyms, decisions, `sigmoid_location`, sizes and timings only.
- `GET /activity` and `GET /contexts/summary` on the scorer (demo screen only) expose only what the scorer may log (pseudonyms, context IDs, profile names, sizes, timings, timestamps) plus, for each ciphertext received and each encrypted result returned, 64 base64 characters from the middle (encrypted payload, not the serialization header) and the first 16 hex characters of its SHA-256. Never plaintext features, national IDs or decrypted values. They have no authentication; `SCORER_DEMO_ENDPOINTS=false` turns them off (404), and a real deployment would turn them off or put them behind authentication.

## Tech stack

| Need | Tool |
|---|---|
| Homomorphic encryption | TenSEAL (CKKS). Fallback: OpenFHE |
| Model | scikit-learn `LogisticRegression` |
| Dataset | UCI Statlog German Credit (`german.data`), 10 features |
| Services | FastAPI, one app per party |
| Pseudonym | Python `hmac` + `hashlib` |
| Front end | Streamlit |
| Optional | HTTPS (self-signed cert), Docker Compose |

Python only. Python 3.12 is required: TenSEAL 0.3.18 ships a cp312 wheel.
Versions are pinned in `requirements.txt`.

## Repo layout

```
bank_service/       FastAPI app (POST /apply): scaling, pseudonym, encrypt, decrypt, decision;
                    cli.py scores one test-set row; config.toml; keys/ (git-ignored)
scoring_service/    FastAPI app: load weights, register contexts, encrypted dot product, demo endpoints
common/             CKKS profiles (he.py), sigmoid_poly.json + .py (public polynomial, poly mode),
                    shared request and response schemas, FastAPI helpers
training/           train.py; artifacts/: model.json (scorer), preprocessing.json (bank),
                    metrics.json, test_split.csv (git-ignored)
ui/                 Streamlit app (app.py): Home, Bank, Scorer and Comparison pages in views/;
                    demo_applicants.py writes the git-ignored demo_applicants.json
scripts/            setup_demo.py: training, then demo applicants
evaluation/         run.py (measurements over test_split.csv, both modes); results.json, results.md
notebooks/          he_spike.py (first TenSEAL test), he_params.py (CKKS parameter measurements),
                    sigmoid_poly_spike.py (evidence for the poly-mode parameters)
tests/              unit, UI and end-to-end tests
docs/               report notes and drafts
```

Datasets, binary model artifacts (`*.pkl`, `*.joblib`), keys and certificates are
git-ignored. Never commit keys.

## Commands

```bash
# Setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train (downloads german.data, writes training/artifacts/model.json,
# preprocessing.json, metrics.json and test_split.csv; test_split.csv is
# git-ignored and regenerated by this command)
python -m training.train

# Run scorer (SCORER_MODEL_PATH, SCORER_MAX_CONTEXTS=100,
# SCORER_DEMO_ENDPOINTS=true optional)
uvicorn scoring_service.main:app --port 8001

# Run bank (bank_service/config.toml: scorer URL, keys dir, decision thresholds;
# env BANK_SCORER_URL, BANK_KEYS_DIR override). First run creates the HE secret
# key and HMAC key in bank_service/keys/ (git-ignored, never commit).
uvicorn bank_service.main:app --port 8000

# Score one test applicant from the command line (scorer must be running)
python -m bank_service.cli --row-id 690

# Test (all; test_e2e.py starts both services itself and needs training run first)
python -m pytest
python -m pytest tests/test_e2e.py -s     # end to end only, prints max error

# Demo applicants (needs training; writes git-ignored ui/demo_applicants.json)
python -m ui.demo_applicants
python scripts/setup_demo.py              # training, then demo applicants

# Run UI (both services running, demo applicants created; thin HTTP client,
# never imports service code or reads model.json; env UI_BANK_URL,
# UI_SCORER_URL default to 127.0.0.1:8000 / :8001). Pages: Bank, Scorer
# (needs SCORER_DEMO_ENDPOINTS on), Comparison (six demo applicants only).
streamlit run ui/app.py
# Evaluate (needs training; starts both services itself on free ports with temp
# keys; writes evaluation/results.json and results.md; --rows N for a quick run)
python -m evaluation.run
```
