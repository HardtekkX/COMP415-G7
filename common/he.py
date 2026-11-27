"""CKKS configuration and helpers shared by the bank and the scoring service.

Two named profiles (see PROJECT_PLAN.md, "CKKS configuration"), both N = 8192
with Galois keys only for the rotation steps the encrypted sum needs, and a
scorer context without secret or public key:

  "logit"  chain [60, 40, 60], scale 2^40, no relinearisation keys. The scorer
           computes w . x + b: one ciphertext x plaintext multiply (the single
           40-bit level), a rotate-and-add sum and a plaintext add. The sigmoid
           runs at the bank after decryption (sigmoid_location = "bank").
  "poly"   chain [40, 34, 34, 34, 34, 42], scale 2^34, relinearisation keys.
           The scorer also evaluates the public degree-5 sigmoid polynomial
           (common/sigmoid_poly.json), depth 4 (sigmoid_location = "scorer").

A context's profile is read from its own parameters (context_profile), so a
label cannot disagree with the keys.

Usage:
    bank_ctx, public_ctx = make_contexts(n_features)      # bank, at startup
    scorer_ctx = load_public_context(public_ctx)          # scorer, POST /contexts
    ct = encrypt_vector(bank_ctx, x)                       # bank
    out = encrypted_logit(scorer_ctx, ct, w, b)            # scorer ("logit")
    out = encrypted_sigmoid_poly(scorer_ctx, ct, w, b, p)  # scorer ("poly")
    value = decrypt_logit(bank_ctx, out)                   # bank: slot 0
"""

from __future__ import annotations

import math
import os
import secrets
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import tenseal as ts
import tenseal.sealapi as sealapi  # noqa: F401  registers SEAL types (GaloisTool) used below

from common.sigmoid_poly import SigmoidPoly

POLY_MODULUS_DEGREE = 8192


@dataclass(frozen=True)
class Profile:
    name: str
    coeff_mod_bit_sizes: tuple[int, ...]   # data primes, then the special prime
    scale_bits: int
    relin_keys: bool                       # needed for ciphertext x ciphertext
    mask_bound: float                      # see "Masking" below


LOGIT = Profile("logit", (60, 40, 60), 40, relin_keys=False, mask_bound=2.0**20)
POLY = Profile("poly", (40, 34, 34, 34, 34, 42), 34, relin_keys=True, mask_bound=2.0**8)
PROFILES = {p.name: p for p in (LOGIT, POLY)}

# The logit profile's values under their old names.
COEFF_MOD_BIT_SIZES = LOGIT.coeff_mod_bit_sizes
GLOBAL_SCALE_BITS = LOGIT.scale_bits


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


# True: Galois keys only for the steps the sum needs (2.9 MB public context for
# 10 features). False: TenSEAL's generate_galois_keys(), every power-of-two step.
USE_MINIMAL_GALOIS_KEYS = _env_flag("USE_MINIMAL_GALOIS_KEYS", True)


def rotation_steps(n_slots: int) -> list[int]:
    """Rotation steps TenSEAL's sum uses for an n-slot vector.

    The sum rotates by 1, 2, 4, ... up to (not including) the next power of two
    >= n_slots; 10 slots -> [1, 2, 4, 8], 17 slots -> [1, 2, 4, 8, 16].
    """
    if n_slots < 1:
        raise ValueError("n_slots must be at least 1")
    return [1 << i for i in range(math.ceil(math.log2(n_slots)))]


def _replace_with_minimal_galois_keys(ctx: ts.Context, steps: list[int]) -> None:
    """Overwrite ctx's Galois keys with keys for `steps` only.

    Entirely in memory: TenSEAL's context exposes its SEAL context, secret key
    and Galois key object (by reference), so the sealapi KeyGenerator writes the
    new keys straight into the context. The secret key is never serialised.
    """
    seal_ctx = ctx.data.seal_context()
    # create_galois_keys(list) takes Galois elements, not rotation steps.
    elts = seal_ctx.key_context_data().galois_tool().get_elts_from_steps(steps) if steps else []
    keygen = sealapi.KeyGenerator(seal_ctx, ctx.data.secret_key())
    keygen.create_galois_keys(elts, ctx.data.galois_keys())


def make_contexts(
    n_features: int, minimal_galois_keys: bool | None = None, profile: str = "logit"
) -> tuple[ts.Context, bytes]:
    """Build the bank's private context and the serialised public context.

    Returns (bank_ctx, public_ctx_bytes). bank_ctx holds the secret key and must
    stay in the bank service. public_ctx_bytes is what POST /contexts sends:
    Galois keys, plus relinearisation keys for the "poly" profile; never the
    secret or public key.
    """
    if minimal_galois_keys is None:
        minimal_galois_keys = USE_MINIMAL_GALOIS_KEYS
    prof = PROFILES[profile]

    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=POLY_MODULUS_DEGREE,
        coeff_mod_bit_sizes=list(prof.coeff_mod_bit_sizes),
    )
    ctx.global_scale = 2**prof.scale_bits
    # Allocates the context's Galois key object (~80 ms); the minimal path then
    # overwrites its contents.
    ctx.generate_galois_keys()
    if minimal_galois_keys:
        _replace_with_minimal_galois_keys(ctx, rotation_steps(n_features))

    public = ctx.serialize(
        save_public_key=False,
        save_secret_key=False,
        save_galois_keys=True,
        save_relin_keys=prof.relin_keys,
    )
    return ctx, public


def serialize_private_context(bank_ctx: ts.Context) -> bytes:
    """Bank side: secret and public key only, for the bank's own key file.

    Galois keys are left out on purpose: the bank never rotates, and TenSEAL
    does not store them for a secret-key context anyway (it regenerates the
    full ~17 MB default set on load). The scorer's Galois keys live in the
    public context bytes from make_contexts, which the bank stores separately.
    """
    if not bank_ctx.is_private():
        raise ValueError("expected the bank's private context")
    return bank_ctx.serialize(
        save_public_key=True,
        save_secret_key=True,
        save_galois_keys=False,
        save_relin_keys=False,
    )


def load_private_context(data: bytes) -> ts.Context:
    """Bank side: load the context written by serialize_private_context."""
    ctx = ts.context_from(data)
    if not ctx.is_private():
        raise ValueError("context has no secret key")
    ctx.auto_rescale = True
    return ctx


def load_public_context(public_ctx: bytes) -> ts.Context:
    """Scorer side: load the bank's public context. Refuses a private one."""
    ctx = ts.context_from(public_ctx)
    if ctx.is_private():
        raise ValueError("context contains a secret key; refusing it")
    ctx.auto_rescale = True  # flags are not serialised; keep TenSEAL's default explicit
    return ctx


def context_profile(ctx: ts.Context) -> str:
    """The profile whose parameters ctx has; ValueError if none matches.

    Compares the full coefficient chain (special prime included), the global
    scale and whether relinearisation keys are present.
    """
    chain = tuple(
        q.bit_count() for q in ctx.data.seal_context().key_context_data().parms().coeff_modulus()
    )
    for prof in PROFILES.values():
        if (
            chain == prof.coeff_mod_bit_sizes
            and ctx.global_scale == 2.0**prof.scale_bits
            and ctx.has_relin_keys() == prof.relin_keys
        ):
            return prof.name
    raise ValueError("context matches no HE profile")


def encrypt_vector(bank_ctx: ts.Context, x: Sequence[float]) -> bytes:
    return ts.ckks_vector(bank_ctx, list(map(float, x))).serialize()


def load_ciphertext(scorer_ctx: ts.Context, ciphertext: bytes) -> ts.CKKSVector:
    """Scorer side: deserialise an encrypted feature vector (raises on bad bytes)."""
    return ts.ckks_vector_from(scorer_ctx, ciphertext)


def encrypted_logit(
    scorer_ctx: ts.Context,
    ciphertext: bytes | ts.CKKSVector,
    weights: Sequence[float],
    bias: float,
    mask: bool = True,
) -> bytes:
    """Scorer side: w . x + b on the ciphertext. Returns the summed logit only.

    Slot 0 holds the logit; every other slot is masked (mask_extra_slots), so
    the reply does not carry the partial sums the rotate-and-add leaves there.
    mask=False exists only so tests can show the leak it closes.
    """
    enc_x = (
        ciphertext
        if isinstance(ciphertext, ts.CKKSVector)
        else load_ciphertext(scorer_ctx, ciphertext)
    )
    if enc_x.size() != len(weights):
        raise ValueError(f"ciphertext has {enc_x.size()} slots, model has {len(weights)} weights")
    out = enc_x.dot(list(map(float, weights))) + float(bias)
    return mask_extra_slots(scorer_ctx, out.serialize(), LOGIT.mask_bound) if mask else out.serialize()


def encrypted_sigmoid_poly(
    scorer_ctx: ts.Context,
    ciphertext: bytes | ts.CKKSVector,
    weights: Sequence[float],
    bias: float,
    poly: SigmoidPoly,
    mask: bool = True,
) -> bytes:
    """Scorer side ("poly" profile): p(w . x + b) on the ciphertext, slot 0 only.

    Manual evaluation in y = z / R with p(z) = sum b_k y^k, b_k = a_k R^k
    (no public key needed, unlike TenSEAL's polyval). A scaled logit
    b_k y = (b_k w / R) . x + b_k b / R is just another dot product with
    scaled plaintext weights, so neither R nor the coefficients cost a level:
        y, b1 y, b3 y, b5 y   level 1 (plaintext multiply each)
        y2 = y * y            level 2
        y4 = y2 * y2          level 3
        (b3 y) y2, (b5 y) y4  level 3 and 4
    Odd powers only (a0 = 0.5, a2 = a4 = 0). Then the slots other than slot 0
    are masked as in the logit profile.
    """
    if poly.degree != 5 or any(poly.coefficients[k] for k in (2, 4)):
        raise ValueError("expected an odd degree-5 polynomial")
    enc_x = (
        ciphertext
        if isinstance(ciphertext, ts.CKKSVector)
        else load_ciphertext(scorer_ctx, ciphertext)
    )
    if enc_x.size() != len(weights):
        raise ValueError(f"ciphertext has {enc_x.size()} slots, model has {len(weights)} weights")
    w = np.asarray(weights, dtype=float)
    b0, b1, _, b3, _, b5 = poly.y_coefficients()

    def lin(a: float) -> ts.CKKSVector:   # a * y, folded into the weights
        return enc_x.dot((a / poly.R * w).tolist()) + a * float(bias) / poly.R

    y = lin(1.0)
    y2 = y * y
    y4 = y2 * y2
    out = (lin(b1) + lin(b3) * y2 + lin(b5) * y4 + float(b0)).serialize()
    return mask_extra_slots(scorer_ctx, out, POLY.mask_bound) if mask else out


# --- Masking the slots the bank does not read ---------------------------------
#
# The reply is one ciphertext with N/2 = 4096 slots. TenSEAL calls its size 1,
# but the bank holds the secret key and can decode every slot. TenSEAL's sum
# rotates by 1, 2, 4, 8 and adds, so slot j holds the partial sum
# b + sum_{i >= j} w_i x_i (and the slots before slot 0, cyclically, hold
# prefix sums): adjacent slots differ by w_j x_j, and the bank knows x_j. So
# before replying, the scorer adds a fresh plaintext that is 0 in slot 0 and
# uniform in [-M, M] in every other slot, M = the profile's mask_bound.
#
# "logit" profile, M = 2^20. Lower limit: a uniform mask on [-M, M] hides a value v
# with statistical distance |v| / M per slot. Partial sums of honestly scaled
# inputs are at most 4.4 in size over all 1000 German Credit rows, so the
# distance is about 4e-6 per slot. Upper limit: after the multiply and rescale
# one 60-bit prime is left at scale 2^40, so decryption needs every
# coefficient of the plaintext to stay below 2^59 / 2^40 = 2^19 (in slot
# units). For uniform slot values the coefficients are much smaller than the
# slots (largest of the 8192 about M / 15), so the limit is M of about 2^23.
# Measured over the 300 test rows with one key set: M up to 2^20 leaves the
# slot 0 error exactly as without a mask, 2^22 starts to add error, and 2^24
# breaks decryption. 2^20 keeps a 16x margin to that.
#
# This hides the partial sums of honestly scaled inputs. A bank that sends
# inflated x (partial sums comparable to M) would learn coarse bounds on them,
# but it gets the exact logit anyway, and a linear model whose logit is
# returned can be extracted from about n_features + 1 chosen queries (see
# docs/report_notes.md). Masking closes the single-response leak only.
#
# "poly" profile, M = 2^8. Slot j holds p((partial sum_j + b) / R) instead, at
# most about 1.1 in size for honestly scaled inputs (statistical distance
# about 4e-3 per slot: a coarse one-sided bound at best, never a value). The
# last prime is 40 bits at scale 2^34, so the room is far smaller: measured
# with 30 fresh masks each on replies for logits -20, 0 and 20 (slot 0 up to
# p(20) = 589), M up to 1024 left slot 0 within 4e-9 of the unmasked value,
# 1280 broke 30 of 90 decryptions, 2048 all of them. 2^8 keeps a 5x margin.
MASK_BOUND = LOGIT.mask_bound
_SIZES_ONE = b"\x0a\x01\x01"     # CKKSVectorProto field 1 (packed sizes) = [1]


def _sizes_field(n: int) -> bytes:
    varint = bytearray()
    while True:
        byte, n = n & 0x7F, n >> 7
        varint.append(byte | (0x80 if n else 0))
        if not n:
            break
    return b"\x0a" + bytes([len(varint)]) + bytes(varint)


def random_mask(n_slots: int, bound: float = MASK_BOUND) -> list[float]:
    """0 in slot 0, uniform in [-bound, bound] elsewhere; from the secrets module.

    53 random bits per slot from os.urandom (via secrets), fresh on every call.
    """
    raw = np.frombuffer(secrets.token_bytes(8 * n_slots), dtype=np.uint64)
    unit = (raw >> np.uint64(11)).astype(np.float64) * 2.0**-53      # [0, 1)
    mask = (2.0 * unit - 1.0) * bound
    mask[0] = 0.0
    return mask.tolist()


def mask_extra_slots(
    scorer_ctx: ts.Context, encrypted: bytes, bound: float | None = None
) -> bytes:
    """Scorer side: add random_mask() to a serialised size-1 CKKSVector.

    bound defaults to the mask_bound of scorer_ctx's profile.

    TenSEAL only adds a plaintext of the vector's own size, and a size-1
    vector's ciphertext() is a copy, so the size recorded in the
    serialisation is widened to all N/2 slots, the mask added with TenSEAL's
    own add_plain, and the size set back to 1. Slot 0 and the reply's format
    and byte size are unchanged.
    """
    if not encrypted.startswith(_SIZES_ONE):
        raise ValueError("expected a serialised CKKSVector of size 1")
    if bound is None:
        bound = PROFILES[context_profile(scorer_ctx)].mask_bound
    n_slots = POLY_MODULUS_DEGREE // 2
    wide = ts.ckks_vector_from(scorer_ctx, _sizes_field(n_slots) + encrypted[len(_SIZES_ONE):])
    wide.add_(random_mask(n_slots, bound))
    out = wide.serialize()
    prefix = _sizes_field(n_slots)
    if not out.startswith(prefix):
        raise ValueError("unexpected CKKSVector serialisation")
    return _SIZES_ONE + out[len(prefix):]


def decrypt_logit(bank_ctx: ts.Context, encrypted: bytes) -> float:
    """Bank side: slot 0 of the reply (the logit, or p(logit) in poly mode)."""
    return ts.ckks_vector_from(bank_ctx, encrypted).decrypt()[0]
