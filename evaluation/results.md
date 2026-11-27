# Evaluation results (300 test rows, both modes)

| Measure | Sigmoid at the bank | Sigmoid at the scorer |
|---|---|---|
| HE error vs its plaintext reference (median / mean / max) | 1.9e-07 / 1.7e-07 / 2.6e-07 (vs exact sigmoid) | 2.6e-05 / 2.6e-05 / 4.2e-05 (vs plaintext polynomial) |
| Error vs exact sigmoid (median / mean / max) | 1.9e-07 / 1.7e-07 / 2.6e-07 | 7.6e-03 / 7.0e-03 / 1.2e-02 |
| Logit offset z_enc − z_plain (mean ± std, range) | -1.13e-06 ± 1.7e-07 (-1.50e-06 to -7.28e-07) | – (the bank never has a logit) |
| Decision agreement with exact plaintext (approve / review / reject) | 300 / 300 (100.0%) | 300 / 300 (100.0%) |
| Latency: prepare (scale + pseudonym) (median / p95) | 0.06 / 0.08 ms | 0.07 / 0.11 ms |
| Latency: encrypt (median / p95) | 3.53 / 3.91 ms | 8.57 / 9.10 ms |
| Latency: scorer call (HTTP + HE compute) (median / p95) | 13.78 / 14.96 ms | 102.82 / 105.86 ms |
| Latency: decrypt + decide (median / p95) | 0.54 / 0.77 ms | 0.58 / 0.77 ms |
| Latency: total inside the bank (median / p95) | 17.96 / 19.46 ms | 112.05 / 115.23 ms |
| Latency: scorer HE compute only (median / p95) | 6.63 / 7.12 ms | 92.42 / 95.16 ms |
| Latency: client round trip of POST /apply (median / p95) | 20.22 / 21.86 ms | 114.22 / 117.45 ms |
| Latency: first request, scorer call incl. context registration / client round trip | 145 ms / 154 ms | 559 ms / 1673 ms |
| Size: public context, sent once | 2.9 MB | 13.6 MB |
| Size: request ciphertext (raw / base64 JSON body) | 235 KB / 314 KB | 437 KB / 582 KB |
| Size: reply (encrypted result) | 131 KB | 94 KB |
| Mask on the reply's other slots | [-2^20, 2^20] | [-2^8, 2^8] |
| CKKS chain / scale | [60, 40, 60] / 2^40 | [40, 34, 34, 34, 34, 42] / 2^34 |

Same features as plain JSON: 294 B. Plaintext scoring in-process: 74.8 µs / 98.0 µs (median / p95). Model: test accuracy 0.760 (baseline 0.700), AUC 0.770.

HE error: against the exact sigmoid with the sigmoid at the bank, against the plaintext degree-5 polynomial (clamped to [0, 1]) with the sigmoid at the scorer. Decision agreement is always against the exact plaintext sigmoid; at the scorer the bank compares the polynomial with its thresholds mapped through the polynomial.

Latency excludes the first request (reported on its own line; its round trip with the sigmoid at the scorer also includes the bank creating its poly keys). The client round trip includes two HTTP hops (client → bank → scorer). Scorer HE compute covers all 300 rows (compute_ms from the scorer's GET /activity).
N=8192, Galois keys for steps [1, 2, 4, 8]. TenSEAL 0.3.18, Python 3.12.3, Linux-5.15.167.4-microsoft-standard-WSL2-x86_64-with-glibc2.39, 16 CPUs. Run 2026-11-27T20:22:48+00:00. Full data: results.json.
