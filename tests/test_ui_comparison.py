"""Comparison page smoke tests: Streamlit AppTest with a mocked HTTP layer (no services)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

import ui.client
from common.sigmoid_poly import SigmoidPoly

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "ui" / "app.py")
PAGE = "views/comparison.py"
DEMO = json.loads(ui.client.DEMO_APPLICANTS_PATH.read_text()) if ui.client.DEMO_APPLICANTS_PATH.exists() else None

pytestmark = pytest.mark.skipif(DEMO is None, reason="needs ui/demo_applicants.json (python -m ui.demo_applicants)")

OFFSET = 1.5e-7          # HE error, sigmoid at the bank
POLY_OFFSET = 2.0e-5     # HE error vs the plaintext polynomial, sigmoid at the scorer
TIMINGS = {"prepare": 0.1, "encrypt": 4.0, "scorer_call": 13.0, "decrypt": 0.5, "total": 17.6}
POLY_TIMINGS = {"prepare": 0.1, "encrypt": 6.0, "scorer_call": 101.0, "decrypt": 0.6, "total": 107.7}
POLY = SigmoidPoly.load()


def poly_p(a: dict) -> float:
    p = a["plaintext_probability"]
    return min(1.0, max(0.0, POLY(math.log(p / (1 - p)))))


class FakeBank:
    """POST /apply in both modes: the plaintext reference shifted by a small HE error."""

    def __init__(self):
        self.requests: list[dict] = []
        self.flip: tuple[str, str] | None = None   # (national_id, mode) whose decision comes back wrong
        self.status = 200
        self.body: dict | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/apply"
        body = json.loads(request.content)
        self.requests.append(body)
        if self.status != 200:
            return httpx.Response(self.status, json=self.body or {"detail": "error"})
        a = next(a for a in DEMO["applicants"] if a["national_id"] == body["national_id"])
        mode = body["sigmoid_location"]
        decision = a["expected_decision"]
        if self.flip == (body["national_id"], mode):
            decision = "review" if decision != "review" else "approve"
        poly = mode == "scorer"
        return httpx.Response(200, json={
            "pseudonym": "ab" * 32,
            "probability_of_default": poly_p(a) - POLY_OFFSET if poly else a["plaintext_probability"] - OFFSET,
            "decision": decision,
            "logit": None if poly else 0.0,
            "ciphertext_bytes": 436_789 if poly else 235_123,
            "encrypted_logit_bytes": 94_321 if poly else 131_216,
            "timings_ms": POLY_TIMINGS if poly else TIMINGS,
            "sigmoid_location": mode,
        })


@pytest.fixture
def fake_bank(monkeypatch) -> FakeBank:
    fake = FakeBank()
    monkeypatch.setattr(ui.client, "is_up", lambda s: True)
    monkeypatch.setattr(ui.client, "_TRANSPORT", httpx.MockTransport(fake))
    return fake


def open_page() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=15).run()
    at.switch_page(PAGE).run()
    assert not at.exception, at.exception
    return at


def compare(at: AppTest, index: int = 0) -> AppTest:
    at.selectbox(key="cmp_applicant").set_value(index).run()
    at.button(key="cmp_compare").click().run()
    assert not at.exception, at.exception
    return at


def metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def text(at: AppTest) -> str:
    return "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])


def test_page_starts_empty(fake_bank):
    at = open_page()
    assert "press **Compare**" in at.info[0].value
    assert not at.metric and not fake_bank.requests


def test_compare_scores_both_modes_and_shows_four_probabilities(fake_bank):
    a = DEMO["applicants"][2]
    at = compare(open_page(), 2)
    assert fake_bank.requests == [
        {"national_id": a["national_id"], "features": a["features"], "sigmoid_location": "bank"},
        {"national_id": a["national_id"], "features": a["features"], "sigmoid_location": "scorer"},
    ]
    m = metrics(at)
    assert m["Exact sigmoid (plaintext)"] == f"{a['plaintext_probability']:.9f}"
    assert m["Polynomial (plaintext)"] == f"{poly_p(a):.9f}"
    assert m["Encrypted, sigmoid at bank"] == f"{a['plaintext_probability'] - OFFSET:.9f}"
    assert m["Encrypted, sigmoid at scorer"] == f"{poly_p(a) - POLY_OFFSET:.9f}"


def test_table_shows_errors_and_decisions_under_each_path(fake_bank):
    a = DEMO["applicants"][2]
    exp = a["expected_decision"]
    t = text(compare(open_page(), 2))
    assert f"| Exact sigmoid, plaintext | {a['plaintext_probability']:.9f} | – | – | {exp} |" in t
    gap = abs(poly_p(a) - a["plaintext_probability"])
    assert f"| Polynomial, plaintext | {poly_p(a):.9f} | – | {gap:.2e} | {exp} ✅ |" in t
    assert f"| 1.50e-07 | 1.50e-07 | {exp} ✅ |" in t                   # bank mode
    assert f"| 2.00e-05 | {abs(poly_p(a) - POLY_OFFSET - a['plaintext_probability']):.2e} | {exp} ✅ |" in t
    assert "up to about 0.012 off the exact sigmoid" in t


def test_polynomial_decision_uses_mapped_thresholds():
    """Plaintext polynomial decisions equal the exact ones for every demo applicant."""
    lo, hi = DEMO["thresholds"]["approve_below"], DEMO["thresholds"]["reject_from"]
    for a in DEMO["applicants"]:
        p = poly_p(a)
        d = "approve" if p < POLY.threshold(lo) else "reject" if p >= POLY.threshold(hi) else "review"
        assert d == a["expected_decision"], a["label"]


def test_mismatch_is_shown(fake_bank):
    a = DEMO["applicants"][0]
    fake_bank.flip = (a["national_id"], "scorer")
    t = text(compare(open_page(), 0))
    assert "| review ❌ |" in t and "| approve ✅ |" in t


def test_sizes_and_timings_for_both_modes(fake_bank):
    a = DEMO["applicants"][0]
    at = compare(open_page(), 0)
    plain = len(json.dumps({"features": a["features"]}, separators=(",", ":")))
    t = text(at)
    assert "| Request: CKKS ciphertext | 235,123 bytes | 436,789 bytes |" in t
    assert "| Reply: encrypted result | 131,216 bytes | 94,321 bytes |" in t
    assert "| Scorer call | 13.0 ms | 101.0 ms |" in t
    assert "| Total | 17.6 ms | 107.7 ms |" in t
    assert f"plain JSON: {plain:,} bytes" in t
    assert f"about {235_123 / plain:,.0f}× larger" in t
    [chart] = at.get("vega_lite_chart")
    spec = json.loads(chart.proto.spec)
    mark = spec["mark"]
    assert (mark["type"] if isinstance(mark, dict) else mark) == "bar"
    assert "Total 17.6 ms with the sigmoid at the bank, 107.7 ms at the scorer" in t


def test_switching_applicant_clears_the_result(fake_bank):
    at = compare(open_page(), 0)
    at.selectbox(key="cmp_applicant").set_value(1).run()
    assert not at.metric


def test_run_all_six_fills_one_row_per_applicant(fake_bank):
    at = open_page()
    at.button(key="cmp_run_all").click().run()
    assert not at.exception, at.exception
    ids = [a["national_id"] for a in DEMO["applicants"]]
    assert [r["national_id"] for r in fake_bank.requests] == [i for i in ids for _ in range(2)]
    assert [r["sigmoid_location"] for r in fake_bank.requests] == ["bank", "scorer"] * 6
    df = at.dataframe[0].value
    assert list(df["Applicant"]) == [a["label"] for a in DEMO["applicants"]]
    assert list(df["Match"]) == ["✅"] * 6
    assert list(df["Exact decision"]) == [a["expected_decision"] for a in DEMO["applicants"]]
    assert list(df["Decision (scorer)"]) == [a["expected_decision"] for a in DEMO["applicants"]]
    t = text(at)
    assert "**Sigmoid at bank:** largest HE error 1.50e-07, 6/6 decisions match" in t
    assert "**Sigmoid at scorer:** largest HE error 2.00e-05" in t and "6/6 decisions match" in t


def test_run_all_counts_a_mismatch(fake_bank):
    fake_bank.flip = (DEMO["applicants"][4]["national_id"], "scorer")
    at = open_page()
    at.button(key="cmp_run_all").click().run()
    assert at.dataframe[0].value["Match"].iloc[4] == "❌"
    assert "**Sigmoid at bank:** largest HE error 1.50e-07, 6/6 decisions match" in text(at)
    assert "5/6 decisions match" in text(at)


@pytest.mark.parametrize("button", ["cmp_compare", "cmp_run_all"])
def test_bank_error_is_a_message_not_a_traceback(fake_bank, button):
    fake_bank.status = 502
    at = open_page()
    at.button(key=button).click().run()
    assert not at.exception
    assert len(at.error) == 1 and "could not get a score" in at.error[0].value
    assert not at.metric and not at.dataframe


def test_poly_guard_refusal_is_explained(fake_bank):
    fake_bank.status = 422
    fake_bank.body = {"detail": "x", "reason": "outside_poly_domain", "max_abs_scaled_feature": 6.0,
                      "fields": ["body.features.credit_amount"]}
    at = compare(open_page(), 0)
    assert not at.exception
    assert "cannot be scored with the sigmoid at the scorer" in at.error[0].value
    assert "Credit amount (DM)" in at.error[0].value
