"""evaluation.run on 10 rows: starts both services, writes both result files.

Writes to a temporary folder, so the committed evaluation/results.* stay as
they are. Needs `python -m training.train` to have been run.
"""

import json

import pytest

from evaluation.run import TEST_SPLIT, run

pytestmark = pytest.mark.skipif(
    not TEST_SPLIT.exists(), reason="test_split.csv missing; run python -m training.train"
)


def test_evaluation_on_10_rows_in_both_modes(tmp_path):
    results = run(rows=10, out_dir=tmp_path, quiet=True)

    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["rows"] == 10
    assert set(saved["modes"]) == {"bank", "scorer"}
    assert saved["versions"]["tenseal"] and saved["machine"]["python"]
    assert results["model_quality"]["test_auc"] == saved["model_quality"]["test_auc"]

    bank, poly = saved["modes"]["bank"], saved["modes"]["scorer"]
    assert bank["ckks"]["coeff_mod_bit_sizes"] == [60, 40, 60] and bank["ckks"]["mask_bound"] == 2**20
    assert poly["ckks"]["coeff_mod_bit_sizes"] == [40, 34, 34, 34, 34, 42] and poly["ckks"]["mask_bound"] == 2**8
    for mode, he_tol in ((bank, 1e-5), (poly, 1e-4)):
        assert len(mode["per_row"]) == 10
        assert mode["score_error"]["he_error_vs_reference"]["max"] < he_tol
        assert mode["decision_agreement"]["agree"] == 10
        latency = mode["latency_ms"]
        assert latency["steady_state"]["total"]["n"] == 9          # first request reported separately
        assert set(latency["first_request"]) >= {"prepare", "encrypt", "scorer_call", "decrypt", "total"}
        assert latency["scorer_compute"]["n"] == 9                 # all rows matched in /activity
        assert latency["client_round_trip"]["median"] > latency["steady_state"]["total"]["median"]
        sizes = mode["size_bytes"]
        assert sizes["context_one_time"] > sizes["ciphertext_per_request"]["median"] > \
            sizes["plaintext_json_per_request"]["median"]
    # The polynomial is approximate; the exact sigmoid is what the bank-mode HE matches.
    assert poly["score_error"]["error_vs_exact_sigmoid"]["max"] < 0.02
    assert "logit_offset" in bank["score_error"] and "logit_offset" not in poly["score_error"]
    assert all(r["logit_encrypted"] is None for r in poly["per_row"])
    assert poly["size_bytes"]["context_one_time"] > bank["size_bytes"]["context_one_time"]

    table = (tmp_path / "results.md").read_text()
    assert "| Measure | Sigmoid at the bank | Sigmoid at the scorer |" in table
    assert "[-2^20, 2^20] | [-2^8, 2^8]" in table
    assert "two HTTP hops" in table
