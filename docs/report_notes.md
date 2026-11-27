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
    contractual terms with the bank. Noise on the logit or a server-side
    polynomial sigmoid would slow extraction, not stop it.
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

### Accuracy of the numbers

- **The test split was used for feature decisions.** The test split was looked
  at while choosing the feature encodings, so the reported test accuracy 0.760
  (baseline 0.700) and AUC 0.770 are not from an untouched holdout and are
  likely a little optimistic.
- **CKKS is approximate.** Wrong parameters give wrong scores or low security.
  With the chosen parameters (N=8192, chain [60, 40, 60], scale 2^40) the
  largest probability error over all 300 test rows is 3.9e-7 in the committed
  run (`evaluation/results.json`), and all 300 decisions agree with plaintext
  scoring. The maximum depends on the key set: 30-row runs with fresh keys gave
  1.7e-7 to 6.1e-7.
- **The logit error is a near-constant offset per key set, not random noise.**
  In the committed run over all 300 test rows the decrypted logit was above the
  exact plaintext logit every time, by 1.0e-6 to 1.75e-6 (mean 1.38e-6, standard
  deviation 1.7e-7). The offset is fixed by the key set, not by the
  applicant: in runs with fresh keys it was sometimes below and sometimes above,
  with means from 0.8e-6 to 2.6e-6 in size. (An earlier note said "below every
  time"; that held for one key set only.) Report it as a small bias per key set
  from the CKKS encoding and rescaling, not as noise that averages out over
  applicants. It is far too small to change any decision at the 0.25 / 0.50
  thresholds unless a probability lies within about 1e-6 of a threshold.
