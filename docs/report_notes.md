# Report notes

Material for the report that is not in the plan or the README.

## Limitations to cover in the report

### Scope and scenario

- A real bureau combines records from many banks. Here one bank supplies all
  features. Cross-bank linking under encryption is out of scope.
- Whether HE ciphertext still counts as a customer secret under Turkish law
  (Banking Law No. 5411, Article 73) is untested. We present HE as a technical
  measure, not a legal exemption.

### What each party can still learn

- **One reply no longer reveals the weights; many replies still do.**
  - *Single-response leak (found and fixed).* The reply is one CKKS ciphertext
    with 4096 slots. The bank reads slot 0, but it holds the secret key and can
    decode every slot. TenSEAL's sum rotates by 1, 2, 4, 8 and adds, so slot j
    held the partial sum `b + sum_{i>=j} w_i x_i`, and slot 10 held `b` alone.
    The bank knows `x`, so `(slot_j - slot_{j+1}) / x_j = w_j`: every weight
    and the bias came out of a single reply, to about 3e-6. So returning the
    summed logit instead of each `w_i * x_i` was not enough on its own.
    The scorer now adds a fresh random plaintext before replying, 0 in slot 0
    and uniform in [-2^20, 2^20] in every other slot (53 bits per slot from the
    `secrets` module). Why that range: partial sums of scaled inputs are at
    most 4.4 in size over all 1000 rows, so the mask hides each within
    statistical distance about 4e-6. On the other side, the one 60-bit prime
    left after the rescale bounds the plaintext: 2^22 starts to add error and
    2^24 breaks decryption. Measured on the 300 test rows with the same keys:
    max |p_enc − p_plain| was 4.12e-7 with and without the mask; the reply
    stays 131,216 bytes and the context 2.9 MB; about 1 ms extra per score.
    `tests/test_slot_leak.py` runs the attack on an unmasked reply (it works)
    and on a real reply from the scoring service (it fails).
  - *Model extraction (not fixed, out of scope for HE).* The bank chooses `x`
    and learns the exact logit `w · x + b` of a linear model. About 11 chosen
    queries (10 features + 1) give 11 linear equations, which solve for every
    weight and the bias. Encryption cannot prevent this, because the logit is
    the output the bank is meant to get. Countermeasures would be outside the
    cryptography: rate limits and auditing of queries at the scorer, and
    contractual terms with the bank. Noise on the logit would slow extraction,
    not stop it. Poly mode (sigmoid at the scorer) does not even slow it: the
    polynomial is public and strictly increasing, so the bank inverts it and
    gets the logit back to about 2e-4.
  - *Masking strength differs by mode.* With the sigmoid at the bank the mask
    is uniform in [-2^20, 2^20] over slot values of at most about 4.4
    (statistical distance about 4e-6 per slot). With the sigmoid at the scorer
    it is only [-2^8, 2^8] over values of about 1.1 (about 4e-3 per slot),
    because the poly chain ends in a 40-bit prime at scale 2^34 and a larger
    mask breaks decryption. Both stop the single-reply attack in tests.
    Neither mode resists model extraction with about 11 chosen queries: in bank
    mode the bank reads the logit directly, in poly mode it inverts the public,
    strictly increasing polynomial to get the logit back.
  - So the precise claim is: *the bank cannot recover the weights from a
    single response, and the bank service never reads `model.json`*. Not "the
    bank cannot learn the weights".
  - A bank that sends inflated, unscaled `x` (partial sums comparable to
    2^20) would get coarse bounds on the masked partial sums. It learns
    nothing it could not get faster by extraction.
- **The pseudonym is stable.** It is `HMAC-SHA256(bank_key, national_id)`, so
  the same person always gets the same pseudonym. The scorer cannot reverse it
  without the bank's key, but it can link every request for the same person
  and count how often they apply. This is intentional (it plays the role of a
  bureau's customer key) but should be stated. A fresh random pseudonym per
  request would prevent linking, at the cost of the scorer being unable to keep
  any history.

### Poly mode (sigmoid at the scorer)

- **What it buys.** The bank's normal output is a probability, not the logit,
  and the decision is still exactly the sigmoid's: the degree-5 polynomial is
  strictly increasing on the whole real line (its derivative has no real root),
  so thresholding it at p(logit(t)) is the same as thresholding sigmoid at t.
  Tested on 400,001 logits over [-20, 20] in plaintext, and under HE on all
  300 test rows with 13 key sets and 42 logits over [-20, 20] with 10 of them
  (0 flips; closest row 1.1e-3 from a mapped threshold against an HE error of
  at most 5.4e-5). The HE error depends on the key set; its relative size
  grows for |z| >= 5 (up to 1.5e-3), far from any threshold.
- **What it does not buy.** Model extraction: the polynomial is public, so the
  bank inverts it (see above). The probability shown is the polynomial, up to
  0.012 off the true sigmoid on the test rows and clamped to [0, 1] beyond
  about |z| = 4.9.
- **Cost** (`evaluation/results.md`, 300 rows). Scorer HE compute 92 ms
  median instead of 6.6 ms; 112 ms per applicant inside the bank instead of
  18 ms; public context 13.6 MB instead of 2.9 MB (relinearisation keys and a
  longer chain); ciphertext 437 KB instead of 235 KB; reply 94 KB instead of
  131 KB. The first request takes about 1.7 s (the bank creates its poly keys
  and registers the larger context). HE error against the plaintext polynomial
  at most 4.2e-5 in that run; up to 0.012 off the exact sigmoid.
- **Input domain.** With the poly chain the last prime is 40 bits at scale
  2^34. Measured: decryption is correct (relative error about 1e-4) up to
  |z| of about 35, degrades at 40 and is garbage at 64, which the bank's own
  input schema allows (credit_amount up to 1,000,000). The bank cannot see z,
  so it refuses applicants with any scaled feature outside [-6, 6] (dataset
  maximum 5.29), and the scorer accepts poly contexts only if
  |b| + 6 Σ|w_i| ≤ 30 (19.4 for the current model). Bank mode has no such
  limit.
- **Weaker slot mask.** The mask is uniform in [-2^8, 2^8] instead of
  [-2^20, 2^20] (larger breaks decryption: 1280 already failed 30 of 90
  trials). Masked slot values are p(partial sums), about 1 in size, so the
  statistical distance is about 4e-3 per slot instead of 4e-6: still no value,
  only at best a one-sided bound, and the single-reply attack fails in tests.

### Accuracy of the numbers

- **The test split was used for feature decisions.** The test split was looked
  at while choosing the feature encodings, so the reported test accuracy 0.760
  (baseline 0.700) and AUC 0.770 are not from an untouched holdout and are
  likely a little optimistic.
- **CKKS is approximate.** Wrong parameters give wrong scores or low security.
  With the chosen parameters (N=8192, chain [60, 40, 60], scale 2^40) the
  largest probability error over all 300 test rows is 2.6e-7 in the committed
  run (`evaluation/results.json`, masking included), and all 300 decisions
  agree with plaintext scoring. The maximum depends on the key set: runs with
  fresh keys have given 5e-8 to 7.2e-7.
- **The logit error is a near-constant offset per key set, not random noise.**
  In the committed run over all 300 test rows the decrypted logit was below the
  exact plaintext logit every time, by 0.73e-6 to 1.50e-6 (mean −1.13e-6, standard
  deviation 1.7e-7). The offset is fixed by the key set, not by the
  applicant: it varies by key set, a few e-6 at most, either sign (fresh key
  sets on 27 November gave means from −3.3e-6 to +1.1e-6, some near zero).
  (Earlier notes said "below every time" and then "0.8e-6 to 2.6e-6 in size";
  each held only for the key sets measured then.) Report it as a small bias per key set
  from the CKKS encoding and rescaling, not as noise that averages out over
  applicants. It is far too small to change any decision at the 0.25 / 0.50
  thresholds unless a probability lies within about 1e-6 of a threshold.
