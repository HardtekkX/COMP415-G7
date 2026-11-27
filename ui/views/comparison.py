"""Comparison screen: plaintext results next to the encrypted results, in both modes.

Uses the six demo applicants only. Their exact plaintext probability (computed
by training, full float precision) and decision are stored in
ui/demo_applicants.json. The plaintext polynomial value is the public
polynomial (common/sigmoid_poly.json) applied to the logit of that probability.
The encrypted results come from the bank's POST /apply, once with the sigmoid
at the bank and once with it at the scorer. This page never reads the model
weights; the UI has none.
"""

from __future__ import annotations

import json
import math

import altair as alt
import pandas as pd
import streamlit as st

from common.sigmoid_poly import SigmoidPoly
from ui.client import (
    BANK,
    POLY_MAX_ERROR_TEXT,
    SCORER,
    SIGMOID_LOCATIONS,
    ApplyError,
    apply,
    require_demo_data,
    require_service,
)

STEPS = [
    ("prepare", "Prepare"),
    ("encrypt", "Encrypt"),
    ("scorer_call", "Scorer call"),
    ("decrypt", "Decrypt + decide"),
]
MODE_LABEL = {"bank": "Sigmoid at the bank", "scorer": "Sigmoid at the scorer"}
POLY = SigmoidPoly.load()

S = st.session_state


def decide(p: float, approve_below: float, reject_from: float) -> str:
    # Same rule as the bank (bank_service/config.py, Thresholds.decide).
    if p < approve_below:
        return "approve"
    if p >= reject_from:
        return "reject"
    return "review"


def plain_json_bytes(features: dict[str, int]) -> int:
    """Size of the same ten features sent as compact plain JSON."""
    return len(json.dumps({"features": features}, separators=(",", ":")).encode())


def plaintext_poly(p_exact: float) -> float:
    """The polynomial at the plaintext logit, clamped as the bank clamps it."""
    z = math.log(p_exact / (1.0 - p_exact))
    return min(1.0, max(0.0, POLY(z)))


def score(applicant: dict, thresholds: dict) -> dict:
    """Score one demo applicant in both modes and compare. Raises ApplyError."""
    lo, hi = thresholds["approve_below"], thresholds["reject_from"]
    exact_p = applicant["plaintext_probability"]
    poly_p = plaintext_poly(exact_p)
    resp = {loc: apply(applicant["national_id"], applicant["features"], loc) for loc in SIGMOID_LOCATIONS}
    exact_decision = applicant["expected_decision"]
    out = {
        "label": applicant["label"],
        "exact_p": exact_p,
        "exact_decision": exact_decision,
        "poly_p": poly_p,
        # Thresholds mapped through the polynomial, as the bank does in poly mode.
        "poly_decision": decide(poly_p, POLY.threshold(lo), POLY.threshold(hi)),
        "plain_bytes": plain_json_bytes(applicant["features"]),
    }
    for loc, r in resp.items():
        reference = exact_p if loc == "bank" else poly_p
        out[loc] = {
            "p": r["probability_of_default"],
            "decision": r["decision"],
            "match": r["decision"] == exact_decision,
            "he_error": abs(r["probability_of_default"] - reference),   # vs its plaintext reference
            "vs_exact": abs(r["probability_of_default"] - exact_p),
            "ciphertext_bytes": r["ciphertext_bytes"],
            "reply_bytes": r["encrypted_logit_bytes"],
            "timings": r["timings_ms"],
        }
    return out


def run(applicants: list[dict], thresholds: dict) -> tuple[list[dict], str | None]:
    results = []
    try:
        for a in applicants:
            results.append(score(a, thresholds))
    except ApplyError as exc:
        return results, str(exc)
    except Exception as exc:  # noqa: BLE001 - never show a stack trace on stage
        return results, f"**Unexpected error in the UI:** {type(exc).__name__}."
    return results, None


def on_applicant_change() -> None:
    S.cmp_one = None
    S.cmp_one_error = None


def timing_chart(result: dict) -> alt.Chart:
    df = pd.DataFrame([
        {"Step": label, "Mode": MODE_LABEL[loc], "ms": result[loc]["timings"][key]}
        for loc in SIGMOID_LOCATIONS
        for key, label in STEPS
        if key in result[loc]["timings"]
    ])
    return (
        alt.Chart(df, height=60 * len(STEPS) + 30)
        .mark_bar()
        .encode(
            y=alt.Y("Step:N", sort=None, title=None),
            yOffset=alt.YOffset("Mode:N"),
            x=alt.X("ms:Q", title="milliseconds"),
            color=alt.Color("Mode:N", title=None, legend=alt.Legend(orient="bottom")),
            tooltip=["Mode", "Step", alt.Tooltip("ms:Q", format=".1f")],
        )
    )


def mark(decision: str, expected: str) -> str:
    return f"{decision} ✅" if decision == expected else f"{decision} ❌"


# --- Page -------------------------------------------------------------------------

st.title("Comparison")
st.caption(
    "The same applicant scored four ways: exactly and with the polynomial in plaintext, "
    "and through the encrypted path with the sigmoid at the bank and at the scorer."
)
require_service(BANK)
require_service(SCORER)
DATA = require_demo_data()
APPLICANTS = DATA["applicants"]
THRESHOLDS = DATA["thresholds"]

if "cmp_one" not in S:
    S.cmp_applicant = 0
    S.cmp_one = None
    S.cmp_one_error = None
    S.cmp_all = None
    S.cmp_all_error = None

# --- One applicant ------------------------------------------------------------------
st.subheader("One applicant")
pick, go = st.columns([4, 1], vertical_alignment="bottom")
with pick:
    st.selectbox(
        "Demo applicant",
        options=range(len(APPLICANTS)),
        format_func=lambda i: f"{APPLICANTS[i]['label']} (test-set row {APPLICANTS[i]['row_id']})",
        key="cmp_applicant",
        on_change=on_applicant_change,
    )
with go:
    if st.button("Compare", type="primary", key="cmp_compare", width="stretch"):
        with st.spinner("Scoring through the encrypted path, in both modes…"):
            results, S.cmp_one_error = run([APPLICANTS[S.cmp_applicant]], THRESHOLDS)
        S.cmp_one = results[0] if results else None

if S.cmp_one_error:
    st.error(S.cmp_one_error)
elif S.cmp_one is None:
    st.info("Pick an applicant and press **Compare**.")
else:
    r = S.cmp_one
    bank, poly = r["bank"], r["scorer"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Exact sigmoid (plaintext)", f"{r['exact_p']:.9f}",
              help="Computed by training on the plaintext features.")
    c2.metric("Polynomial (plaintext)", f"{r['poly_p']:.9f}",
              help="The public degree-5 polynomial at the plaintext logit, clamped to [0, 1].")
    c3.metric("Encrypted, sigmoid at bank", f"{bank['p']:.9f}",
              help="The bank decrypted the scorer's encrypted logit and applied the exact sigmoid.")
    c4.metric("Encrypted, sigmoid at scorer", f"{poly['p']:.9f}",
              help="The scorer evaluated the polynomial on the ciphertext; the bank decrypted the probability.")

    exp = r["exact_decision"]
    st.markdown(
        "| Path | Probability | HE error (vs its plaintext reference) | vs exact sigmoid | Decision |\n"
        "|---|---:|---:|---:|---|\n"
        f"| Exact sigmoid, plaintext | {r['exact_p']:.9f} | – | – | {exp} |\n"
        f"| Polynomial, plaintext | {r['poly_p']:.9f} | – | {abs(r['poly_p'] - r['exact_p']):.2e} | "
        f"{mark(r['poly_decision'], exp)} |\n"
        f"| Encrypted, sigmoid at bank | {bank['p']:.9f} | {bank['he_error']:.2e} | "
        f"{bank['vs_exact']:.2e} | {mark(bank['decision'], exp)} |\n"
        f"| Encrypted, sigmoid at scorer | {poly['p']:.9f} | {poly['he_error']:.2e} | "
        f"{poly['vs_exact']:.2e} | {mark(poly['decision'], exp)} |"
    )
    st.caption(
        "✅ = same decision as the exact plaintext sigmoid. With the sigmoid at the scorer the "
        "probability is the polynomial's (up to " + POLY_MAX_ERROR_TEXT + " off the exact sigmoid "
        "on the test rows), but the bank maps its thresholds through the same polynomial, so the "
        "decision is the exact one."
    )

    size, timing = st.columns(2, gap="large")
    with size:
        st.markdown("**Sizes and timings per request**")
        rows = [
            ("Request: CKKS ciphertext", f"{bank['ciphertext_bytes']:,} bytes", f"{poly['ciphertext_bytes']:,} bytes"),
            ("Reply: encrypted result", f"{bank['reply_bytes']:,} bytes", f"{poly['reply_bytes']:,} bytes"),
        ]
        rows += [
            (label, f"{bank['timings'].get(key, 0.0):,.1f} ms", f"{poly['timings'].get(key, 0.0):,.1f} ms")
            for key, label in STEPS + [("total", "Total")]
        ]
        st.markdown(
            "| | Sigmoid at bank | Sigmoid at scorer |\n|---|---:|---:|\n"
            + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)
        )
        st.caption(
            f"The same ten features as plain JSON: {r['plain_bytes']:,} bytes (the ciphertext is "
            f"about {bank['ciphertext_bytes'] / r['plain_bytes']:,.0f}× larger with the sigmoid at "
            f"the bank, {poly['ciphertext_bytes'] / r['plain_bytes']:,.0f}× at the scorer). Sizes are "
            f"fixed by the CKKS parameters, whatever the feature values are."
        )
    with timing:
        st.markdown("**Timing breakdown**")
        st.altair_chart(timing_chart(r), width="stretch")
        st.caption(
            f"Total {bank['timings'].get('total', 0.0):,.1f} ms with the sigmoid at the bank, "
            f"{poly['timings'].get('total', 0.0):,.1f} ms at the scorer, measured by the bank."
        )

# --- All six ------------------------------------------------------------------------
st.divider()
st.subheader("All six demo applicants")
if st.button("Run all six", key="cmp_run_all"):
    with st.spinner("Scoring six applicants through the encrypted path, in both modes…"):
        S.cmp_all, S.cmp_all_error = run(APPLICANTS, THRESHOLDS)

if S.cmp_all_error:
    st.error(S.cmp_all_error)
if S.cmp_all:
    st.dataframe(
        [
            {
                "Applicant": r["label"],
                "Exact p": f"{r['exact_p']:.9f}",
                "Polynomial p": f"{r['poly_p']:.9f}",
                "Encrypted p (bank)": f"{r['bank']['p']:.9f}",
                "Encrypted p (scorer)": f"{r['scorer']['p']:.9f}",
                "Exact decision": r["exact_decision"],
                "Decision (bank)": r["bank"]["decision"],
                "Decision (scorer)": r["scorer"]["decision"],
                "Match": "✅" if r["bank"]["match"] and r["scorer"]["match"] else "❌",
                "Total ms (bank / scorer)": (
                    f"{r['bank']['timings'].get('total', 0.0):.1f} / "
                    f"{r['scorer']['timings'].get('total', 0.0):.1f}"
                ),
            }
            for r in S.cmp_all
        ],
        key="cmp_all_table",
        hide_index=True,
        width="stretch",
    )
    n = len(S.cmp_all)
    st.markdown(
        f"**Sigmoid at bank:** largest HE error {max(r['bank']['he_error'] for r in S.cmp_all):.2e}, "
        f"{sum(r['bank']['match'] for r in S.cmp_all)}/{n} decisions match  \n"
        f"**Sigmoid at scorer:** largest HE error {max(r['scorer']['he_error'] for r in S.cmp_all):.2e}"
        f" (vs the plaintext polynomial), largest gap to the exact sigmoid "
        f"{max(r['scorer']['vs_exact'] for r in S.cmp_all):.2e}, "
        f"{sum(r['scorer']['match'] for r in S.cmp_all)}/{n} decisions match"
    )
elif not S.cmp_all_error:
    st.info("Press **Run all six** to score every demo applicant in both modes.")
