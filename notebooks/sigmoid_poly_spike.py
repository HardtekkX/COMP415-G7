"""Spike: sigmoid on the scorer side under CKKS, as a polynomial approximation.

Second mode next to the current one (sigmoid at the bank after decryption).
Nothing in bank_service, scoring_service, common or ui is changed; this script
only reads training/artifacts/ and reuses training.train's data loading and two
helpers from common.he.

  1. Logit range over the training and test rows.
  2. Least-squares odd polynomials p(z) = 0.5 + a1 z + a3 z^3 + ... of degree
     3, 5, 7 over symmetric intervals [-R, R]: max error, error at the two
     decision thresholds, monotonicity, decision flips on the test rows
     (thresholding p directly, and with the thresholds mapped through p).
  3. CKKS: minimum depth for TenSEAL's polyval and for a manual evaluation,
     then sizes, scorer time and HE-vs-plaintext-polynomial error for the
     candidate parameter sets, over the test rows.
  4. Slot-leak check: the scorer's reply is one ciphertext with N/2 slots, of
     which the bank reads slot 0. The other slots must not carry anything the
     bank can use to recover the weights.

The sigmoid is odd around 0.5 (sigmoid(-z) = 1 - sigmoid(z)), so the fit uses
odd powers only plus the fixed constant 0.5; that halves the coefficients and
makes p(0) = 0.5 exact, so the reject threshold (p = 0.5, logit 0) is exact.

Manual evaluation, depth = 1 (plaintext weights) + ceil(log2(deg + 1)):
  the scorer works in y = z / R in [-1, 1], with p(z) = 0.5 + sum b_k y^k and
  b_k = a_k R^k (all O(1)). A scaled logit b_k y = (b_k w / R) . x + b_k b / R
  is just another dot product with scaled plaintext weights, so neither R nor
  the coefficients cost a level:
    y, t_k = b_k y          level 1 (one plaintext multiply each)
    y2 = y * y              level 2
    y4 = y2 * y2            level 3
    b3 y^3 = t3 * y2        level 3
    b5 y^5 = t5 * y4        level 4
    b7 y^7 = (t7 * y2) * y4 level 4
  deg 3 -> depth 3, deg 5 and 7 -> depth 4.

Run:  python -m notebooks.sigmoid_poly_spike [--rows N]   (about 10 min for 300 rows)
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import tenseal as ts
import tenseal.sealapi as sealapi
from sklearn.model_selection import train_test_split

from common.he import _replace_with_minimal_galois_keys, rotation_steps
from training import train as T

ROOT = Path(__file__).resolve().parent.parent
CONFIG = tomllib.loads((ROOT / "bank_service" / "config.toml").read_text())["decision"]
APPROVE_BELOW = CONFIG["approve_below"]          # 0.25
REJECT_FROM = CONFIG["reject_from"]              # 0.50
Z_APPROVE = math.log(APPROVE_BELOW / (1 - APPROVE_BELOW))   # -1.0986
Z_REJECT = math.log(REJECT_FROM / (1 - REJECT_FROM))        # 0

DEGREES = (3, 5, 7)
HALF_WIDTHS = (5.0, 6.0, 8.0)   # intervals [-R, R]; observed logits are in [-4.3, 2.0]
GRID = 20001


# ---------------------------------------------------------------- 1. logits

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def load_logits():
    raw = pd.read_csv(T.fetch_dataset(), sep=" ", header=None, names=T.RAW_COLUMNS)
    X, y = T.build_features(raw)
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=T.TEST_SIZE, random_state=T.SEED, stratify=y
    )
    model = json.loads(T.MODEL_PATH.read_text())
    prep = json.loads(T.PREPROCESSING_PATH.read_text())
    assert prep["feature_order"] == list(X.columns)
    w, b = np.array(model["weights"]), float(model["bias"])
    mean, scale = np.array(prep["scaler_mean"]), np.array(prep["scaler_scale"])

    def scaled(df):
        return (df.to_numpy(dtype=float) - mean) / scale

    xs_train, xs_test = scaled(X_train), scaled(X_test)
    z_train, z_test = xs_train @ w + b, xs_test @ w + b
    # Worst case for an applicant whose features stay inside the training
    # min/max box: each feature at the end that pushes the logit down / up.
    lo, hi = xs_train.min(axis=0), xs_train.max(axis=0)
    corners = np.stack([np.where(w > 0, lo, hi), np.where(w > 0, hi, lo)])

    # Same rows and numbers as the saved test split.
    saved = pd.read_csv(T.TEST_PATH)
    assert list(saved["row_id"]) == list(X_test.index)
    assert np.allclose(sigmoid(z_test), saved["plaintext_probability"], atol=1e-12)
    return w, b, xs_test, z_train, z_test, corners


def describe(name, z):
    p1, p99 = np.percentile(z, [1, 99])
    return f"{name:<6}{len(z):>5}{z.min():>9.3f}{p1:>9.3f}{p99:>9.3f}{z.max():>9.3f}"


# ---------------------------------------------------------------- 2. polynomials

def fit_odd(deg, R):
    """Least squares over a dense grid; returns numpy coefficients, lowest first."""
    grid = np.linspace(-R, R, GRID)
    powers = list(range(1, deg + 1, 2))
    basis = np.stack([grid**k for k in powers], axis=1)
    sol, *_ = np.linalg.lstsq(basis, sigmoid(grid) - 0.5, rcond=None)
    coeffs = np.zeros(deg + 1)
    coeffs[0] = 0.5
    coeffs[powers] = sol
    return coeffs


def poly(coeffs, z):
    return np.polynomial.polynomial.polyval(z, coeffs)


def decide(p, approve_below=APPROVE_BELOW, reject_from=REJECT_FROM):
    p = np.asarray(p)
    return np.where(p < approve_below, 0, np.where(p < reject_from, 1, 2))  # approve/review/reject


def monotone_half_width(coeffs, R):
    """Largest M <= R with p' > 0 on (-M, M). p' is even, so check [0, R]."""
    grid = np.linspace(0.0, R, GRID)
    deriv = np.polynomial.polynomial.polyval(grid, np.polynomial.polynomial.polyder(coeffs))
    bad = np.nonzero(deriv <= 0)[0]
    return float(R if len(bad) == 0 else grid[bad[0]])


def safe_range(coeffs, mapped):
    """Logit interval around the thresholds on which mapped-threshold decisions
    on p(z) equal the exact-sigmoid decisions (plaintext, searched on [-30, 30])."""
    g = np.linspace(-30, 30, 600001)
    bad = decide(poly(coeffs, g), *mapped) != decide(sigmoid(g))
    lo = g[bad & (g < 0)].max() if (bad & (g < 0)).any() else -np.inf
    hi = g[bad & (g > 0)].min() if (bad & (g > 0)).any() else np.inf
    return lo, hi


def analyse(deg, R, z_test, z_train):
    c = fit_odd(deg, R)
    grid = np.linspace(-R, R, GRID)
    exact_test, exact_train = decide(sigmoid(z_test)), decide(sigmoid(z_train))
    mapped = (poly(c, Z_APPROVE), poly(c, Z_REJECT))
    return {
        "deg": deg, "R": R, "coeffs": c,
        "max_err": float(np.max(np.abs(poly(c, grid) - sigmoid(grid)))),
        "err_approve": float(poly(c, Z_APPROVE) - APPROVE_BELOW),
        "err_reject": float(poly(c, Z_REJECT) - REJECT_FROM),
        "mono_M": (M := monotone_half_width(c, R)),
        "monotonic": M >= R,
        # monotonic where the data is: every observed logit inside (-M, M)
        "mono_on_data": bool(np.max(np.abs(np.concatenate([z_train, z_test]))) < M),
        "flips_direct": int(np.sum(decide(poly(c, z_test)) != exact_test)),
        "flips_direct_train": int(np.sum(decide(poly(c, z_train)) != exact_train)),
        "flips_mapped": int(np.sum(decide(poly(c, z_test), *mapped) != exact_test)),
        "mapped": mapped,
        "safe": safe_range(c, mapped),
        "outside": int(np.sum(np.abs(np.concatenate([z_train, z_test])) > R)),
    }


# ---------------------------------------------------------------- 3. CKKS

def make_scorer_pair(n, bits, scale_bits, n_slots, public_key=False, relin=True):
    """Bank context (secret key) and the scorer's public context bytes.

    Like common.he.make_contexts, but the scorer also gets the relinearisation
    keys (ciphertext x ciphertext multiplies). No secret key; no public key
    unless public_key (TenSEAL's polyval encrypts internally and needs it).
    """
    assert sum(bits) <= sealapi.CoeffModulus.MaxBitCount(n, sealapi.SEC_LEVEL_TYPE.TC128), \
        f"{bits} exceeds the 128-bit bound for N={n}"
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=n, coeff_mod_bit_sizes=bits)
    ctx.global_scale = 2**scale_bits
    ctx.generate_galois_keys()
    _replace_with_minimal_galois_keys(ctx, rotation_steps(n_slots))
    pub = ctx.serialize(save_public_key=public_key, save_secret_key=False,
                        save_galois_keys=True, save_relin_keys=relin)
    scorer = ts.context_from(pub)
    assert not scorer.is_private()
    scorer.auto_rescale = True
    return ctx, pub, scorer


def y_coeffs(coeffs, R):
    """Coefficients of p in y = z / R, so p(z) = sum b_k y^k with b_k = a_k R^k.

    The scorer evaluates in y, which lies in [-1, 1], with O(1) coefficients.
    Evaluating in z instead folds tiny coefficients (a7 ~ 1e-5) into the
    weights: the fresh CKKS noise (~1e-6 absolute) is then a few percent of
    a7 z, and the later multiplies by z^6 (~2000) blow it up to ~5e-3.
    """
    return coeffs * R ** np.arange(len(coeffs))


def he_polyval(enc_x, w, b, coeffs, R):
    y = enc_x.dot((w / R).tolist()) + b / R
    return y.polyval(y_coeffs(coeffs, R).tolist())


def he_manual(enc_x, w, b, coeffs, R):
    bk = y_coeffs(coeffs, R)
    deg = len(bk) - 1

    def lin(a):  # a * y with the coefficient folded into the plaintext weights
        return enc_x.dot((a / R * w).tolist()) + a * b / R

    out = lin(bk[1])
    if deg >= 3:
        y = lin(1.0)
        y2 = y * y
        out = out + lin(bk[3]) * y2
    if deg >= 5:
        y4 = y2 * y2
        out = out + lin(bk[5]) * y4
    if deg >= 7:
        out = out + (lin(bk[7]) * y2) * y4
    return out + float(bk[0])


METHODS = {"polyval": he_polyval, "manual": he_manual}


def try_once(n, bits, scale_bits, method, coeffs, R, w, b, x, z):
    try:
        bank, _, scorer = make_scorer_pair(n, bits, scale_bits, len(w),
                                           public_key=method == "polyval")
        enc_x = ts.ckks_vector_from(scorer, ts.ckks_vector(bank, x.tolist()).serialize())
        out = METHODS[method](enc_x, w, b, coeffs, R).serialize()
        got = ts.ckks_vector_from(bank, out).decrypt()[0]
        return abs(got - poly(coeffs, z)) < 1e-3
    except Exception:  # noqa: BLE001  out of levels / scale out of bounds
        return False


def min_depth(method, coeffs, R, w, b, x, z):
    for depth in range(1, 8):
        if try_once(16384, [60] + [40] * depth + [60], 40, method, coeffs, R, w, b, x, z):
            return depth
    return None


def run_params(label, n, bits, scale_bits, method, coeffs, R, w, b, xs, zs, rows,
               full_sum=False):
    """Score `rows` test rows. full_sum: the bank pads x to all N/2 slots and the
    scorer pads w the same way, so TenSEAL's sum rotates over every slot and
    each slot holds the full logit (Galois keys for log2(N/2) steps, not 4)."""
    width = n // 2 if full_sum else len(w)
    pad = lambda v: np.concatenate([v, np.zeros(width - len(v))])  # noqa: E731
    w_sent = pad(w)
    bank, pub, scorer = make_scorer_pair(n, bits, scale_bits, width,
                                         public_key=method == "polyval",
                                         relin=coeffs is not None)
    req, resp, times, errs, got_all = [], [], [], [], []
    leak = None
    for x, z in zip(xs[:rows], zs[:rows]):
        ct = ts.ckks_vector(bank, pad(x).tolist()).serialize()
        enc_x = ts.ckks_vector_from(scorer, ct)
        start = time.perf_counter()
        if coeffs is None:      # current mode: logit only
            out = (enc_x.dot(w_sent.tolist()) + b).serialize()
            target = z
        else:
            out = METHODS[method](enc_x, w_sent, b, coeffs, R).serialize()
            target = poly(coeffs, z)
        times.append((time.perf_counter() - start) * 1000)
        got = ts.ckks_vector_from(bank, out).decrypt()[0]
        if leak is None:
            leak = recover_weights(all_slots(bank, out), x, w, coeffs, R)
        req.append(len(ct))
        resp.append(len(out))
        errs.append(abs(got - target))
        got_all.append(got)
    return {
        "label": label + (" fullsum" if full_sum else ""),
        "params": f"N={n} {bits} 2^{scale_bits}",
        "ctx": len(pub), "req": statistics.median(req), "resp": statistics.median(resp),
        "ms": statistics.median(times), "err_max": max(errs),
        "err_med": statistics.median(errs), "got": np.array(got_all), "leak": leak,
    }


# ---------------------------------------------------------------- 4. slot leak

def all_slots(bank, out_bytes):
    """Bank side: decrypt every slot of the reply, not just the TenSEAL size."""
    vec = ts.ckks_vector_from(bank, out_bytes)
    plain = sealapi.Plaintext()
    sealapi.Decryptor(bank.data.seal_context(), bank.data.secret_key()).decrypt(
        vec.ciphertext()[0], plain)
    return np.array(sealapi.CKKSEncoder(bank.data.seal_context()).decode_double(plain))


def invert_poly(coeffs, R, v):
    """The real z in [-R, R] closest to 0 with p(z) = v (unique where p is monotonic)."""
    c = coeffs.copy()
    c[0] -= v
    roots = np.polynomial.polynomial.polyroots(c)
    real = [r.real for r in roots if abs(r.imag) < 1e-6 and abs(r.real) <= R]
    return min(real, key=abs) if real else np.nan


def recover_weights(slots, x, w, coeffs, R):
    """What the bank (which knows x and decrypts every slot) can learn.

    TenSEAL's sum rotates by 1, 2, 4, 8 and adds, so with the minimal keys
    slot j of the reply holds b + sum_{i>=j} w_i x_i (the bias lands in every
    slot; slot 10 holds b alone). Then w_j = (slot_j - slot_{j+1}) / x_j. In
    the polynomial mode slot j holds p(b + ...); p is monotonic over the
    range, so the bank inverts it first. Returns max |w_recovered - w|: ~1e-5
    means the weights leak; ~max|w| (0.8) means nothing was recovered.
    """
    s = slots[:len(w) + 1]
    if coeffs is not None:
        s = np.array([invert_poly(coeffs, R, v) for v in s])
    recovered = (s[:-1] - s[1:]) / x
    return float(np.nanmax(np.abs(recovered - w)))


# ---------------------------------------------------------------- main

def fmt_bytes(n):
    return f"{n / 1e6:.2f} MB" if n >= 1e6 else f"{n / 1e3:.0f} KB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=300, help="test rows run under HE")
    args = ap.parse_args()

    w, b, xs_test, z_train, z_test, corners = load_logits()
    zbox = corners @ w + b

    print("1. Logits  (w . x_scaled + b)")
    print(f"{'split':<6}{'rows':>5}{'min':>9}{'p1':>9}{'p99':>9}{'max':>9}")
    print(describe("train", z_train))
    print(describe("test", z_test))
    print(f"   thresholds: approve p < {APPROVE_BELOW} (z < {Z_APPROVE:.4f}), "
          f"reject p >= {REJECT_FROM} (z >= {Z_REJECT:.4f})")

    print("\n2. Odd least-squares fits p(z) = 0.5 + sum a_k z^k over [-R, R]")
    head = (f"{'deg':>3}{'R':>4}{'max err':>10}{'err@p.25':>10}{'err@p.50':>10}"
            f"{'monot':>7}{'mono |z|<':>10}{'flips':>7}{'(train)':>8}{'mapped':>8}{'|z|>R':>7}{'safe z range':>16}  coefficients a1, a3, ...")
    print(head)
    print("-" * len(head))
    fits = {}
    for deg in DEGREES:
        for R in HALF_WIDTHS:
            r = analyse(deg, R, z_test, z_train)
            fits[deg, R] = r
            co = ", ".join(f"{a:+.3e}" for a in r["coeffs"][1::2])
            print(f"{deg:>3}{R:>4.0f}{r['max_err']:>10.4f}{r['err_approve']:>+10.4f}"
                  f"{r['err_reject']:>+10.1e}{'yes' if r['monotonic'] else 'NO':>7}"
                  f"{r['mono_M']:>10.2f}"
                  f"{r['flips_direct']:>7}{r['flips_direct_train']:>8}{r['flips_mapped']:>8}"
                  f"{r['outside']:>7}{'(%.2f, %.2f)' % r['safe']:>16}  {co}")
    zmax = float(np.max(np.abs(np.concatenate([z_train, z_test]))))
    print(f"   monot = monotonic over all of [-R, R]; mono |z|< = p' > 0 on (-M, M) "
          f"(observed max |z| = {zmax:.2f});")
    print(f"   logit range of the training-feature box: [{zbox[0]:.2f}, {zbox[1]:.2f}] "
          "(each scaled feature at its training min or max)")
    print("   safe z range = where mapped-threshold decisions equal the exact sigmoid "
          "(inf = everywhere on [-30, 30]);")
    print("   flips = test decisions that differ from the exact sigmoid when the bank "
          "thresholds p directly (train in brackets);\n   mapped = thresholds mapped "
          "through p, i.e. approve if p(z) < p(-1.0986), reject if p(z) >= p(0).")

    # Most promising per degree: monotonic over every observed logit (so mapped
    # thresholds are valid), safe over the feature box if any interval is,
    # then fewest direct flips, then smallest error.
    best = {}
    for deg in DEGREES:
        ok = [fits[deg, R] for R in HALF_WIDTHS if fits[deg, R]["mono_on_data"]]
        ok = [r for r in ok if r["safe"][0] < zbox[0] and r["safe"][1] > zbox[1]] or ok
        best[deg] = min(ok, key=lambda r: (r["flips_direct"], r["max_err"]))
    print("   picked for HE: " + ", ".join(f"deg {d} on [-{best[d]['R']:.0f}, {best[d]['R']:.0f}]"
                                         for d in DEGREES))

    print("\n3a. Minimum multiplicative depth (N=16384, [60, 40 x depth, 60], scale 2^40)")
    x0, z0 = xs_test[0], z_test[0]
    depths = {}
    for deg in DEGREES:
        for method in METHODS:
            depths[deg, method] = min_depth(method, best[deg]["coeffs"], best[deg]["R"],
                                            w, b, x0, z0)
        print(f"   deg {deg}:  polyval {depths[deg, 'polyval']}   manual {depths[deg, 'manual']}")

    print(f"\n3b. Parameter sets, {args.rows} test rows each (current mode first)")
    args_common = (w, b, xs_test, z_test, args.rows)
    runs = [run_params("current: logit only", 8192, [60, 40, 60], 40, None, None, None,
                       *args_common)]
    # 128-bit bound: N=8192 -> 218 bits, N=16384 -> 438 bits (asserted).
    sets_by_depth = {
        # [58, 40, 40, 40, 40] keeps scale 2^40 but its special prime (last)
        # is smaller than q0: key-switching noise swamps the result.
        3: [(8192, [50, 38, 38, 38, 50], 38), (8192, [58, 40, 40, 40, 40], 40),
            (8192, [40, 26, 26, 26, 40], 26), (16384, [60, 40, 40, 40, 60], 40)],
        4: [(8192, [40, 34, 34, 34, 34, 42], 34), (8192, [44, 32, 32, 32, 32, 44], 32),
            (8192, [40, 26, 26, 26, 26, 40], 26), (16384, [60, 40, 40, 40, 40, 60], 40)],
    }
    for deg in DEGREES:
        c, R = best[deg]["coeffs"], best[deg]["R"]
        d = depths[deg, "manual"]
        label = f"deg {deg} R={R:.0f}"
        for i, (n, bits, sb) in enumerate(sets_by_depth[d]):
            variants = [("manual", False)]
            if i == 0:   # best N=8192 set: also polyval and the leak fix
                variants += [("polyval", False), ("manual", True), ("polyval", True)]
            for method, full in variants:
                try:
                    runs.append(run_params(f"{label} {method}", n, bits, sb, method, c, R,
                                           *args_common, full_sum=full) | {"deg": deg})
                except Exception as exc:  # noqa: BLE001
                    print(f"   {label} {method} N={n} {bits}: FAILED "
                          f"{type(exc).__name__}: {exc}")
    runs.append(run_params("current: logit only", 8192, [60, 40, 60], 40, None, None, None,
                           *args_common, full_sum=True))

    print("\n3c. Training-box corner applicants under HE (first parameter set per degree)")
    for deg in DEGREES:
        c, R = best[deg]["coeffs"], best[deg]["R"]
        n, bits, sb = sets_by_depth[depths[deg, "manual"]][0]
        r = run_params("corner", n, bits, sb, "polyval", c, R, w, b, corners, zbox, 2)
        exact_c = decide(sigmoid(zbox))
        got_c = decide(r["got"], *best[deg]["mapped"])
        names = ["approve", "review", "reject"]
        print(f"   deg {deg} R={R:.0f}: " + "; ".join(
            f"z={zz:+.2f} p_exact={sigmoid(zz):.3f} p_HE={g:+.3f} "
            f"{names[d]}{'' if d == e else ' (exact: ' + names[e] + ')'}"
            for zz, g, d, e in zip(zbox, r["got"], got_c, exact_c)))

    print("\n4. Slot leak: weights the bank recovers from the first reply (other slots)")
    for r in runs:
        print(f"   {r['label']:<28}{r['params']:<38} max |w_rec - w| = {r['leak']:.1e}"
              f"{'   LEAKS' if r['leak'] < 1e-2 else ''}")
    print(f"   (max |w| = {np.max(np.abs(w)):.2f}: an error that size means nothing recovered)")

    print("\nSUMMARY")
    head = (f"{'mode':<28}{'params':<38}{'pub ctx':>10}{'request':>9}{'reply':>8}"
            f"{'ms':>7}{'HE err max':>11}{'med':>9}{'flips':>6}")
    print(head)
    print("-" * len(head))
    exact = decide(sigmoid(z_test[:args.rows]))
    for r in runs:
        if "deg" in r:
            bst = best[r["deg"]]
            # mapped thresholds: decision vs the exact sigmoid, HE noise included
            flips = int(np.sum(decide(r["got"], *bst["mapped"]) != exact))
        else:
            flips = int(np.sum(decide(sigmoid(r["got"])) != exact))
        print(f"{r['label']:<28}{r['params']:<38}{fmt_bytes(r['ctx']):>10}"
              f"{fmt_bytes(r['req']):>9}{fmt_bytes(r['resp']):>8}{r['ms']:>7.1f}"
              f"{r['err_max']:>11.1e}{r['err_med']:>9.1e}{flips:>6}"
              f"{'  leaks' if r['leak'] < 1e-2 else ''}")
    print("ms = median scorer compute (dot product + polynomial, excluding (de)serialisation);"
          "\nHE err = |HE result - plaintext polynomial| (logit for the current mode);"
          "\nflips = test decisions that differ from the exact sigmoid, mapped thresholds;"
          "\nleaks = the bank can recover the weights from the reply's other slots (section 4);"
          "\nfullsum = x and w padded to N/2 slots so every slot holds the full sum.")


if __name__ == "__main__":
    main()
