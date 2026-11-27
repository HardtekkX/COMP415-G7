"""Poly mode: the sigmoid runs at the scorer as a public degree-5 polynomial.

Covers the polynomial itself (decisions equal the exact sigmoid's for every
logit), the "poly" HE profile (accuracy, slot masking), profile tagging and
mismatch at the scorer, and the bank's sigmoid_location = "scorer" path
(clamping, mapped thresholds, input domain, keys per profile). Mode "bank"
is covered by the existing tests, which run unchanged.
"""

import base64
import builtins
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tenseal as ts
from fastapi.testclient import TestClient

from bank_service import keys as keystore
from bank_service.config import REPO_ROOT, BankConfig, Thresholds
from bank_service.core import Bank, OutsidePolyDomain, Preprocessing, sigmoid
from bank_service.main import create_app as create_bank_app
from common import he
from common.sigmoid_poly import DEGREE, PATH as POLY_PATH, R, SigmoidPoly, fit_odd
from scoring_service.main import create_app as create_scorer_app
from tests.test_bank_service import FAKE_ID, FEATURES, PREPROCESSING_PATH
from tests.test_scoring_service import B, N, PSEUDONYM, W, b64
from tests.test_slot_leak import all_slots

POLY = SigmoidPoly.load()
PRE = Preprocessing.load(PREPROCESSING_PATH)
TEST_SPLIT = REPO_ROOT / "training" / "artifacts" / "test_split.csv"
# Measured |HE - plaintext polynomial| over the 300 test rows, 3 key sets:
# max 5.4e-5 (median about 3e-5). Tolerance about 2x that.
HE_TOLERANCE = 1e-4
EXACT = Thresholds(0.25, 0.50)

needs_split = pytest.mark.skipif(not TEST_SPLIT.exists(), reason="needs python -m training.train")


def decide_poly(value: float, thresholds: Thresholds = EXACT) -> str:
    """The bank's poly-mode rule: clamp, then thresholds mapped through p."""
    mapped = Thresholds(POLY.threshold(thresholds.approve_below), POLY.threshold(thresholds.reject_from))
    return mapped.decide(min(1.0, max(0.0, value)))


def x_for_logit(z: float) -> np.ndarray:
    """A feature vector along w whose logit is exactly z."""
    return (z - B) * W / (W @ W)


# --- the polynomial ----------------------------------------------------------

def test_polynomial_file_is_the_documented_fit():
    data = json.loads(POLY_PATH.read_text())
    assert data["degree"] == DEGREE == 5 and data["R"] == R == 5.0
    assert POLY.coefficients == pytest.approx(fit_odd(DEGREE, R), abs=1e-15)
    assert POLY.coefficients[0] == 0.5
    assert POLY.coefficients[2] == POLY.coefficients[4] == 0.0      # odd around 0.5


def test_polynomial_is_strictly_increasing_everywhere():
    _, a1, _, a3, _, a5 = POLY.coefficients
    # p'(z) = a1 + 3 a3 u + 5 a5 u^2 with u = z^2 >= 0: positive at u = 0 and no real root.
    assert a1 > 0 and a5 > 0
    assert (3 * a3) ** 2 - 4 * a1 * (5 * a5) < 0


@pytest.mark.parametrize("thresholds", [EXACT, Thresholds(0.10, 0.90), Thresholds(0.05, 0.30)],
                         ids=["config", "wide", "low"])
def test_polynomial_decision_equals_exact_sigmoid_on_dense_grid(thresholds):
    z = np.linspace(-20.0, 20.0, 400_001)          # step 1e-4, far outside [-R, R]
    p = np.clip(np.polynomial.polynomial.polyval(z, POLY.coefficients), 0.0, 1.0)
    a = POLY.threshold(thresholds.approve_below)
    r = POLY.threshold(thresholds.reject_from)
    poly_dec = np.where(p < a, 0, np.where(p >= r, 2, 1))
    s = 1.0 / (1.0 + np.exp(-z))
    exact_dec = np.where(s < thresholds.approve_below, 0, np.where(s >= thresholds.reject_from, 2, 1))
    assert np.array_equal(poly_dec, exact_dec)
    # Outside [-5, 5] the polynomial is far from the sigmoid (> 1 or < 0) yet decides the same.
    assert p[z > 6].min() == 1.0 and p[z < -6].max() == 0.0


def test_reject_threshold_maps_exactly():
    assert POLY.threshold(0.5) == 0.5
    assert POLY.threshold(0.25) == pytest.approx(0.2613, abs=1e-4)
    with pytest.raises(ValueError):
        POLY.threshold(1.0)


def test_model_fits_the_polynomial_domain():
    # |b| + 6 * sum|w| must stay inside the logit range CKKS decrypts with the poly chain.
    assert abs(B) + POLY.max_abs_scaled_feature * np.abs(W).sum() <= POLY.max_abs_logit


# --- the "poly" HE profile ---------------------------------------------------

@pytest.fixture(scope="module")
def poly_pair():
    return he.make_contexts(N, profile="poly")


@pytest.fixture(scope="module")
def poly_scorer_ctx(poly_pair):
    return he.load_public_context(poly_pair[1])


def test_poly_public_context_has_relin_but_no_secret_or_public_key(poly_scorer_ctx):
    assert not poly_scorer_ctx.is_private()
    assert not poly_scorer_ctx.has_public_key()
    assert poly_scorer_ctx.has_relin_keys() and poly_scorer_ctx.has_galois_keys()
    assert he.context_profile(poly_scorer_ctx) == "poly"


def test_context_profiles_are_detected_from_parameters(poly_pair):
    logit_bank, logit_public = he.make_contexts(N)
    assert he.context_profile(he.load_public_context(logit_public)) == "logit"
    # Poly chain without relinearisation keys matches no profile.
    no_relin = poly_pair[0].serialize(save_secret_key=False, save_public_key=False,
                                      save_galois_keys=True, save_relin_keys=False)
    with pytest.raises(ValueError):
        he.context_profile(he.load_public_context(no_relin))
    other = ts.context(ts.SCHEME_TYPE.CKKS, 8192, coeff_mod_bit_sizes=[60, 40, 40, 60])
    other.global_scale = 2**40
    with pytest.raises(ValueError):
        he.context_profile(he.load_public_context(other.serialize(save_secret_key=False)))


# Every half-integer logit in [-20, 20] (none lies on a threshold: z = 0 is
# exactly p = 0.5, where no approximate scheme can promise the side).
HE_GRID = [-20.0, *(k + 0.5 for k in range(-20, 20)), 20.0]


@pytest.mark.parametrize("z", HE_GRID)
def test_he_poly_decision_matches_exact_sigmoid_across_logits(poly_pair, poly_scorer_ctx, z):
    """Under HE, outside [-5, 5] too: the decrypted p decides like sigmoid(z)."""
    bank_ctx, _ = poly_pair
    x = x_for_logit(z)
    out = he.encrypted_sigmoid_poly(poly_scorer_ctx, he.encrypt_vector(bank_ctx, x), W, B, POLY)
    value = he.decrypt_logit(bank_ctx, out)
    # The error grows with |z| and depends on the key set: over 10 key sets the
    # relative error for |z| >= 5 reached 1.5e-3 (abs error near the thresholds
    # stays about 3e-5). The decision below is what has to hold exactly.
    assert value == pytest.approx(POLY(z), rel=3e-3, abs=3e-4)
    assert decide_poly(value) == EXACT.decide(sigmoid(z))


@needs_split
def test_he_poly_matches_plaintext_polynomial_on_test_rows(poly_pair, poly_scorer_ctx):
    bank_ctx, _ = poly_pair
    rows = pd.read_csv(TEST_SPLIT).head(40)
    errors = []
    for _, row in rows.iterrows():
        x = PRE.transform({k: row[k] for k in PRE.feature_order})
        z = float(W @ x + B)
        out = he.encrypted_sigmoid_poly(poly_scorer_ctx, he.encrypt_vector(bank_ctx, x), W, B, POLY)
        value = he.decrypt_logit(bank_ctx, out)
        errors.append(abs(value - POLY(z)))
        assert decide_poly(value) == EXACT.decide(sigmoid(z)), row["row_id"]
    print(f"\n{len(rows)} rows, max |HE - plaintext polynomial| = {max(errors):.2e}")
    assert max(errors) < HE_TOLERANCE


# --- slot leak, poly mode ----------------------------------------------------

def _invert(v: float) -> float:
    """The real z with p(z) = v (unique: p is strictly increasing)."""
    c = list(POLY.coefficients)
    c[0] -= v
    roots = np.polynomial.polynomial.polyroots(c)
    return min((r.real for r in roots if abs(r.imag) < 1e-6), key=abs)


def _recover_weights(slots, x):
    z = np.array([_invert(v) for v in slots[: len(x) + 1]])
    return (z[:-1] - z[1:]) / x, z[len(x)]


def test_unmasked_poly_reply_leaks_the_weights(poly_pair, poly_scorer_ctx):
    """Control: inverting p in each slot gives the partial sums, hence the weights."""
    bank_ctx, _ = poly_pair
    x = np.random.default_rng(0).normal(size=N)
    out = he.encrypted_sigmoid_poly(poly_scorer_ctx, he.encrypt_vector(bank_ctx, x), W, B, POLY, mask=False)
    w_rec, b_rec = _recover_weights(all_slots(bank_ctx, out), x)
    assert np.max(np.abs(w_rec - W)) < 1e-2
    assert abs(b_rec - B) < 1e-2


def test_poly_weights_not_recoverable_from_one_reply(poly_pair):
    bank_ctx, public = poly_pair
    client = TestClient(create_scorer_app())
    context_id = client.post("/contexts", json={"context": b64(public)}).json()["context_id"]
    x = np.random.default_rng(0).normal(size=N)
    resp = client.post("/score", json={
        "pseudonym": PSEUDONYM, "context_id": context_id, "profile": "poly",
        "ciphertext": b64(he.encrypt_vector(bank_ctx, x)),
    })
    assert resp.status_code == 200 and resp.json()["profile"] == "poly"
    slots = all_slots(bank_ctx, base64.b64decode(resp.json()["encrypted_logit"]))
    w_rec, b_rec = _recover_weights(slots, x)
    # Inverting p is roughly a fifth root, so a mask of 256 becomes logits of
    # about +-17: recovered "weights" are noise of that size (an individual one
    # can land near a true weight by chance; the attack as a whole fails).
    assert np.median(np.abs(w_rec - W)) > 2 * np.max(np.abs(W))
    assert np.max(np.abs(w_rec - W)) > 1.0
    rest = slots[1:]
    assert np.max(np.abs(rest)) <= he.POLY.mask_bound * (1 + 1e-6) + 2
    assert np.std(rest) == pytest.approx(he.POLY.mask_bound / math.sqrt(3), rel=0.05)
    assert slots[0] == pytest.approx(POLY(float(W @ x + B)), abs=HE_TOLERANCE)


def test_poly_mask_keeps_reply_size(poly_pair, poly_scorer_ctx):
    ct = he.encrypt_vector(poly_pair[0], np.zeros(N))
    plain = he.encrypted_sigmoid_poly(poly_scorer_ctx, ct, W, B, POLY, mask=False)
    masked = he.encrypted_sigmoid_poly(poly_scorer_ctx, ct, W, B, POLY)
    assert abs(len(masked) - len(plain)) < 0.01 * len(plain)     # serialisation is compressed
    assert he.load_ciphertext(poly_pair[0], masked).size() == 1


# --- scorer: profile tagging and mismatch ------------------------------------

@pytest.fixture
def scorer():
    return TestClient(create_scorer_app())


def _register(client, public):
    resp = client.post("/contexts", json={"context": b64(public)})
    assert resp.status_code == 200
    return resp.json()["context_id"]


def _score(client, context_id, ct, profile):
    return client.post("/score", json={
        "pseudonym": PSEUDONYM, "context_id": context_id, "ciphertext": b64(ct), "profile": profile,
    })


def test_scorer_tags_contexts_with_their_profile(scorer, poly_pair):
    _, logit_public = he.make_contexts(N)
    ids = {"logit": _register(scorer, logit_public), "poly": _register(scorer, poly_pair[1])}
    summary = {c["context_id"]: c["profile"] for c in scorer.get("/contexts/summary").json()["contexts"]}
    assert summary == {ids["logit"]: "logit", ids["poly"]: "poly"}


def test_profile_mismatch_is_rejected(scorer, poly_pair):
    logit_bank, logit_public = he.make_contexts(N)
    logit_id, poly_id = _register(scorer, logit_public), _register(scorer, poly_pair[1])
    logit_ct = he.encrypt_vector(logit_bank, np.zeros(N))
    poly_ct = he.encrypt_vector(poly_pair[0], np.zeros(N))
    assert _score(scorer, logit_id, logit_ct, "poly").status_code == 409
    assert _score(scorer, poly_id, poly_ct, "logit").status_code == 409
    assert _score(scorer, poly_id, poly_ct, "poly").status_code == 200
    assert _score(scorer, logit_id, logit_ct, "logit").json()["profile"] == "logit"
    assert len(scorer.get("/activity").json()["records"]) == 2       # rejections are not scores


def test_score_request_profile_defaults_to_logit(scorer):
    bank_ctx, public = he.make_contexts(N)
    context_id = _register(scorer, public)
    resp = scorer.post("/score", json={
        "pseudonym": PSEUDONYM, "context_id": context_id,
        "ciphertext": b64(he.encrypt_vector(bank_ctx, np.zeros(N))),
    })
    assert resp.status_code == 200 and resp.json()["profile"] == "logit"


def test_scorer_refuses_poly_for_a_model_outside_the_domain(tmp_path, poly_pair):
    big = tmp_path / "model.json"
    big.write_text(json.dumps({"weights": [3.0] * N, "bias": 0.0}))   # 6 * 30 = 180 > 30
    client = TestClient(create_scorer_app(model_path=big))
    assert client.post("/contexts", json={"context": b64(poly_pair[1])}).status_code == 400
    _, logit_public = he.make_contexts(N)
    assert client.post("/contexts", json={"context": b64(logit_public)}).status_code == 200


# --- bank: sigmoid_location = "scorer" ---------------------------------------

def _config(keys_dir: Path, location: str) -> BankConfig:
    return BankConfig(
        scorer_url="http://testserver",
        keys_dir=keys_dir,
        preprocessing_path=PREPROCESSING_PATH,
        thresholds=EXACT,
        sigmoid_location=location,
    )


@pytest.fixture(scope="module")
def keys_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("bank") / "keys"


@pytest.fixture(scope="module")
def module_scorer():
    return TestClient(create_scorer_app())


@pytest.fixture(scope="module")
def poly_bank(keys_dir, module_scorer):
    return Bank.from_config(_config(keys_dir, "scorer"), http=module_scorer)


def test_config_reads_sigmoid_location(monkeypatch, tmp_path):
    from bank_service.config import DEFAULT_CONFIG_PATH

    monkeypatch.delenv("BANK_SIGMOID_LOCATION", raising=False)
    assert BankConfig.load(DEFAULT_CONFIG_PATH).sigmoid_location == "bank"
    monkeypatch.setenv("BANK_SIGMOID_LOCATION", "scorer")
    cfg = BankConfig.load(DEFAULT_CONFIG_PATH)
    assert cfg.sigmoid_location == "scorer" and cfg.profile == "poly"
    monkeypatch.setenv("BANK_SIGMOID_LOCATION", "elsewhere")
    with pytest.raises(ValueError):
        BankConfig.load(DEFAULT_CONFIG_PATH)


@needs_split
def test_poly_bank_end_to_end_matches_plaintext_polynomial(poly_bank):
    rows = pd.read_csv(TEST_SPLIT).head(20)
    for _, row in rows.iterrows():
        p_exact = float(row["plaintext_probability"])
        z = math.log(p_exact / (1 - p_exact))
        result = poly_bank.score(FAKE_ID, {k: row[k] for k in PRE.feature_order})
        assert result.sigmoid_location == "scorer" and result.logit is None
        assert result.probability_of_default == pytest.approx(
            min(1.0, max(0.0, POLY(z))), abs=HE_TOLERANCE
        ), row["row_id"]
        assert result.decision == EXACT.decide(p_exact), row["row_id"]


class _FixedScorer:
    """Stands in for ScorerClient: answers with an encryption of a fixed value."""

    def __init__(self, bank_ctx, value):
        self.ctx, self.value = bank_ctx, value

    def score(self, pseudonym, ciphertext):
        return he.encrypt_vector(self.ctx, [self.value])


@pytest.mark.parametrize("value, probability, decision", [
    (1.7, 1.0, "reject"),         # p(z) > 1 for z > 4.9
    (-0.4, 0.0, "approve"),       # p(z) < 0 for z < -4.9
    (0.26, 0.26, "approve"),      # below p(logit(0.25)) = 0.2613: approve, unlike 0.26 vs 0.25
    (0.55, 0.55, "reject"),
    (0.4, 0.4, "review"),
])
def test_poly_bank_clamps_and_uses_mapped_thresholds(poly_bank, value, probability, decision):
    bank = Bank(poly_bank.preprocessing, poly_bank.keys, _FixedScorer(poly_bank.keys.he_context, value),
                EXACT, "scorer", POLY)
    result = bank.score(FAKE_ID, FEATURES)
    assert result.probability_of_default == pytest.approx(probability, abs=1e-5)
    assert result.decision == decision


def test_poly_bank_refuses_applicants_outside_the_domain(keys_dir, module_scorer):
    outside = {**FEATURES, "duration_months": 120}            # scaled: (120 - 20.8) / 12.3 = 8.1
    assert np.max(np.abs(PRE.transform(outside))) > POLY.max_abs_scaled_feature
    api = TestClient(create_bank_app(_config(keys_dir, "scorer"), http=module_scorer))
    resp = api.post("/apply", json={"national_id": FAKE_ID, "features": outside})
    assert resp.status_code == 422
    assert "120" not in resp.text
    with pytest.raises(OutsidePolyDomain):
        api.app.state.bank.score(FAKE_ID, outside)
    # Mode "bank" scores the same applicant.
    bank_api = TestClient(create_bank_app(_config(keys_dir, "bank"), http=module_scorer))
    resp = bank_api.post("/apply", json={"national_id": FAKE_ID, "features": outside})
    assert resp.status_code == 200 and resp.json()["sigmoid_location"] == "bank"


def test_apply_records_the_mode(keys_dir, module_scorer):
    for location in ("bank", "scorer"):
        api = TestClient(create_bank_app(_config(keys_dir, location), http=module_scorer))
        body = api.post("/apply", json={"national_id": FAKE_ID, "features": FEATURES}).json()
        assert body["sigmoid_location"] == location
        assert (body["logit"] is None) == (location == "scorer")


def test_keys_and_context_ids_are_kept_per_profile(keys_dir, module_scorer, poly_bank):
    logit_bank = Bank.from_config(_config(keys_dir, "bank"), http=module_scorer)
    logit_bank.score(FAKE_ID, FEATURES)
    poly_bank.score(FAKE_ID, FEATURES)
    assert logit_bank.keys.keys_dir == keys_dir and poly_bank.keys.keys_dir == keys_dir / "poly"
    for d, profile in ((keys_dir, "logit"), (keys_dir / "poly", "poly")):
        public = (d / keystore.PUBLIC_CONTEXT).read_bytes()
        assert he.context_profile(he.load_public_context(public)) == profile
        assert (d / keystore.SCORER_CONTEXT).exists()
    cached = {json.loads((d / keystore.SCORER_CONTEXT).read_text())["context_id"]
              for d in (keys_dir, keys_dir / "poly")}
    assert len(cached) == 2
    # One HMAC key: the pseudonym does not depend on where the sigmoid runs.
    assert not (keys_dir / "poly" / keystore.HMAC_KEY).exists()
    assert logit_bank.pseudonym(FAKE_ID) == poly_bank.pseudonym(FAKE_ID)


def test_bank_refuses_keys_of_the_wrong_profile(poly_bank):
    with pytest.raises(ValueError):
        Bank(poly_bank.preprocessing, poly_bank.keys, poly_bank.scorer, EXACT, "bank")


def test_poly_bank_never_opens_model_json(keys_dir, module_scorer, monkeypatch):
    opened = []
    real_open = io.open

    def guarded_open(file, *args, **kwargs):
        opened.append(str(file))
        if str(file).endswith("model.json"):
            raise AssertionError(f"bank opened {file}")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(builtins, "open", guarded_open)
    Bank.from_config(_config(keys_dir, "scorer"), http=module_scorer).score(FAKE_ID, FEATURES)
    assert any(p.endswith("sigmoid_poly.json") for p in opened)
    assert any(p.endswith("preprocessing.json") for p in opened)


# --- mode "bank" is unchanged -------------------------------------------------

def test_bank_mode_is_unchanged(tmp_path, module_scorer):
    """Default mode: same key layout and meta.json as before, exact sigmoid on the logit."""
    cfg = _config(tmp_path / "keys", "bank")
    bank = Bank.from_config(cfg, http=module_scorer)
    assert sorted(p.name for p in cfg.keys_dir.iterdir()) == [
        "he_context.seal", "hmac.key", "meta.json", "public_context.seal"]
    assert json.loads((cfg.keys_dir / "meta.json").read_text()) == {"n_features": N}
    assert he.context_profile(he.load_public_context(bank.keys.public_context)) == "logit"
    assert bank.decision_thresholds is bank.thresholds and bank.poly is None
    result = bank.score(FAKE_ID, FEATURES)
    assert result.sigmoid_location == "bank"
    x = PRE.transform(FEATURES)
    assert result.logit == pytest.approx(float(W @ x + B), abs=1e-4)
    assert result.probability_of_default == sigmoid(result.logit)
    assert result.decision == EXACT.decide(result.probability_of_default)
    assert sorted(p.name for p in cfg.keys_dir.iterdir()) == [
        "he_context.seal", "hmac.key", "meta.json", "public_context.seal", "scorer_context.json"]


# --- POST /apply picks the mode per request (the UI's toggle) ----------------------

def test_apply_sigmoid_location_overrides_config_per_request(keys_dir, module_scorer):
    api = TestClient(create_bank_app(_config(keys_dir, "bank"), http=module_scorer))
    body = {"national_id": FAKE_ID, "features": FEATURES}
    assert api.post("/apply", json=body).json()["sigmoid_location"] == "bank"          # config default
    poly = api.post("/apply", json={**body, "sigmoid_location": "scorer"}).json()
    assert poly["sigmoid_location"] == "scorer" and poly["logit"] is None
    exact = api.post("/apply", json={**body, "sigmoid_location": "bank"}).json()
    assert exact["sigmoid_location"] == "bank" and exact["logit"] is not None
    assert poly["decision"] == exact["decision"]
    assert poly["pseudonym"] == exact["pseudonym"]
    assert set(api.app.state.banks) == {"bank", "scorer"}
    assert api.post("/apply", json={**body, "sigmoid_location": "nowhere"}).status_code == 422


def test_poly_guard_422_names_features_but_not_values(keys_dir, module_scorer):
    api = TestClient(create_bank_app(_config(keys_dir, "bank"), http=module_scorer))
    outside = {**FEATURES, "duration_months": 120, "credit_amount": 900_000}
    resp = api.post("/apply", json={"national_id": FAKE_ID, "features": outside, "sigmoid_location": "scorer"})
    assert resp.status_code == 422
    body = resp.json()
    assert body["reason"] == "outside_poly_domain"
    assert body["max_abs_scaled_feature"] == POLY.max_abs_scaled_feature
    assert body["fields"] == ["body.features.duration_months", "body.features.credit_amount"]
    assert "120" not in resp.text and "900" not in resp.text and FAKE_ID not in resp.text


def test_demo_applicants_and_test_rows_are_inside_the_poly_domain():
    rows = []
    demo = REPO_ROOT / "ui" / "demo_applicants.json"
    if demo.exists():
        rows += [a["features"] for a in json.loads(demo.read_text())["applicants"]]
    if TEST_SPLIT.exists():
        rows += [{k: r[k] for k in PRE.feature_order} for _, r in pd.read_csv(TEST_SPLIT).iterrows()]
    if not rows:
        pytest.skip("needs training and demo applicants")
    worst = max(np.max(np.abs(PRE.transform(f))) for f in rows)
    assert worst <= POLY.max_abs_scaled_feature, worst
