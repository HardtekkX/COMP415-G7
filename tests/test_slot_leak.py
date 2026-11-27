"""The scorer's reply must not let the bank recover the weights from one response.

The reply is one CKKS ciphertext with N/2 = 4096 slots. TenSEAL reports its
size as 1 and decrypt() returns slot 0 only, but the bank holds the secret key
and can decode every slot with SEAL directly. TenSEAL's sum rotates by 1, 2, 4,
8 and adds, so without masking slot j holds b + sum_{i >= j} w_i x_i (the bias,
added as a scalar, lands in every slot; slot 10 holds b alone). The bank knows
x, so w_j = (slot_j - slot_{j+1}) / x_j. The scorer therefore masks every slot
except slot 0 (common.he.mask_extra_slots).

This closes the single-response leak only: from the logit alone a linear model
can still be extracted with about n_features + 1 chosen queries (out of scope
for HE; see docs/report_notes.md).
"""

import base64
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tenseal as ts
import tenseal.sealapi as sealapi
from fastapi.testclient import TestClient

from common import he
from scoring_service.main import create_app
from tests.test_scoring_service import B, N, PSEUDONYM, W, b64

ROOT = Path(__file__).resolve().parent.parent
TEST_SPLIT = ROOT / "training" / "artifacts" / "test_split.csv"
PREPROCESSING = ROOT / "training" / "artifacts" / "preprocessing.json"
N_SLOTS = he.POLY_MODULUS_DEGREE // 2


def all_slots(bank_ctx: ts.Context, encrypted: bytes) -> np.ndarray:
    """Bank side: decrypt every slot of the reply, not just TenSEAL's size."""
    vec = ts.ckks_vector_from(bank_ctx, encrypted)
    seal_ctx = bank_ctx.data.seal_context()
    plain = sealapi.Plaintext()
    sealapi.Decryptor(seal_ctx, bank_ctx.data.secret_key()).decrypt(vec.ciphertext()[0], plain)
    return np.array(sealapi.CKKSEncoder(seal_ctx).decode_double(plain))


def recover_weights(slots: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float]:
    """The attack: weights from adjacent partial sums, bias from slot N."""
    s = slots[: len(x) + 1]
    return (s[:-1] - s[1:]) / x, float(s[len(x)])


@pytest.fixture(scope="module")
def bank():
    return he.make_contexts(N)


@pytest.fixture(scope="module")
def scorer_ctx(bank):
    return he.load_public_context(bank[1])


def one_reply(bank, x: np.ndarray) -> bytes:
    """One POST /score through the scoring service, as the bank sends it."""
    bank_ctx, public = bank
    client = TestClient(create_app())
    context_id = client.post("/contexts", json={"context": b64(public)}).json()["context_id"]
    resp = client.post(
        "/score",
        json={
            "pseudonym": PSEUDONYM,
            "context_id": context_id,
            "ciphertext": b64(he.encrypt_vector(bank_ctx, x)),
        },
    )
    assert resp.status_code == 200
    return base64.b64decode(resp.json()["encrypted_logit"])


def x_row(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=N)


def test_unmasked_reply_leaks_the_weights(bank, scorer_ctx):
    """Control: the attack works on the reply without the mask (what masking closes)."""
    x = x_row()
    out = he.encrypted_logit(scorer_ctx, he.encrypt_vector(bank[0], x), W, B, mask=False)
    w_rec, b_rec = recover_weights(all_slots(bank[0], out), x)
    assert np.max(np.abs(w_rec - W)) < 1e-3
    assert abs(b_rec - B) < 1e-3


def test_weights_not_recoverable_from_one_reply(bank):
    x = x_row()
    slots = all_slots(bank[0], one_reply(bank, x))
    w_rec, b_rec = recover_weights(slots, x)
    # Recovered values are mask noise: thousands of times larger than any weight.
    assert np.min(np.abs(w_rec - W)) > 100 * np.max(np.abs(W))
    assert abs(b_rec - B) > 100
    # Every slot except 0 looks like the mask: within the bound and spread over it.
    rest = slots[1:]
    assert np.max(np.abs(rest)) <= he.MASK_BOUND * (1 + 1e-6)
    assert np.std(rest) == pytest.approx(he.MASK_BOUND / math.sqrt(3), rel=0.05)
    # Slot 0 is still the logit.
    assert slots[0] == pytest.approx(W @ x + B, abs=1e-4)


def test_mask_is_fresh_per_reply(bank):
    x = x_row()
    a, b = (all_slots(bank[0], one_reply(bank, x)) for _ in range(2))
    assert a[0] == pytest.approx(b[0], abs=1e-4)
    assert np.min(np.abs(a[1:20] - b[1:20])) > 1e-3


def test_random_mask():
    m = np.array(he.random_mask(N_SLOTS))
    assert m.shape == (N_SLOTS,)
    assert m[0] == 0.0
    assert np.all(np.abs(m[1:]) <= he.MASK_BOUND)
    assert len(np.unique(m[1:])) == N_SLOTS - 1
    assert he.random_mask(N_SLOTS)[1:] != m[1:].tolist()


def test_reply_size_and_format_unchanged(bank, scorer_ctx):
    ct = he.encrypt_vector(bank[0], x_row())
    plain = he.encrypted_logit(scorer_ctx, ct, W, B, mask=False)
    masked = he.encrypted_logit(scorer_ctx, ct, W, B)
    assert len(masked) == len(plain)
    assert he.load_ciphertext(bank[0], masked).size() == 1


def test_mask_rejects_unexpected_input(scorer_ctx, bank):
    with pytest.raises(ValueError):
        he.mask_extra_slots(scorer_ctx, he.encrypt_vector(bank[0], x_row()))  # size 10


@pytest.mark.skipif(not TEST_SPLIT.exists(), reason="needs python -m training.train")
def test_slot0_accuracy_unchanged_on_test_split(bank, scorer_ctx):
    """|p_enc - p_plain| over the test split, without and with the mask, same keys."""
    from bank_service.core import Preprocessing, sigmoid

    pre = Preprocessing.load(PREPROCESSING)
    rows = pd.read_csv(TEST_SPLIT)
    err = {False: [], True: []}
    for _, row in rows.iterrows():
        x = pre.transform({k: row[k] for k in pre.feature_order})
        p_plain = sigmoid(float(W @ x + B))
        ct = he.encrypt_vector(bank[0], x)
        for mask in (False, True):
            z = he.decrypt_logit(bank[0], he.encrypted_logit(scorer_ctx, ct, W, B, mask=mask))
            err[mask].append(abs(sigmoid(z) - p_plain))
    before, after = max(err[False]), max(err[True])
    print(f"\n{len(rows)} rows, max |p_enc - p_plain|: unmasked {before:.2e}, masked {after:.2e}")
    assert after < 1e-5
    assert after <= 1.05 * before + 1e-9
