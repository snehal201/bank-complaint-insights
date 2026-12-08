"""Complaint triage demo: paste a complaint, see template check, team, topic and relief risk.

Run:  .venv\\Scripts\\streamlit run app\\streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from complaints.service import AUTO_ROUTE_CONFIDENCE, ComplaintAnalyzer  # noqa: E402

st.set_page_config(page_title="Complaint Triage Demo", page_icon="🏦", layout="wide")

# Written for this demo; not real complaints.
EXAMPLES = {
    "Overdraft fee": (
        "I was charged a $35 overdraft fee on my checking account even though my balance was "
        "positive when the card purchase was approved. The payment posted two days later and the "
        "bank reordered my transactions. I asked for a refund at the branch and was told no."
    ),
    "Payment scam": (
        "I sent $900 with Zelle to someone selling a used car online. After the payment the seller "
        "blocked me and the listing disappeared. My bank says the payment was authorized by me so "
        "they will not return the money, even though I reported the scam within one hour."
    ),
    "Mortgage escrow": (
        "My mortgage servicer increased my monthly payment by $400 because of an escrow shortage, "
        "but my property tax did not change. They paid the homeowners insurance twice and now say "
        "I owe the difference. I have sent proof three times and nobody corrects the escrow account."
    ),
    "Template-style letter": (
        "I am writing to formally express my concerns regarding Zelle's handling of disputes, "
        "particularly in light of the recent CFPB lawsuit highlighting serious issues with the "
        "platform. Despite reporting discrepancies, my financial institution and Zelle failed to "
        "investigate my claims adequately. They told me recovering lost funds was impossible and "
        "tracking these transactions was unfeasible. The CFPB's findings show that Zelle has "
        "neglected to protect consumers and allowed repeat offenders to exploit the system, "
        "leaving users vulnerable to scams."
    ),
}


@st.cache_resource(show_spinner="Loading models...")
def analyzer() -> ComplaintAnalyzer:
    return ComplaintAnalyzer()


a = analyzer()

with st.sidebar:
    st.header("About")
    st.write(
        "Demo for a fictional bank's complaint team. Models were trained on real public "
        "complaints about US banks (CFPB Consumer Complaint Database, Jan-Feb 2025)."
    )
    st.markdown(
        "- **Template check:** near-copy of 5+ known complaints\n"
        f"- **Routing:** auto-routed when the model is at least {AUTO_ROUTE_CONFIDENCE:.0%} sure "
        "(64% of test complaints, 94% correct)\n"
        "- **Relief risk:** where the complaint ranks by how likely it ends with a fix or refund; the top 20% of "
        "scores held 43% of relief cases in testing"
    )
    st.caption("Bank and app names are masked for the relief model, so it scores the problem, "
               "not the bank.")

st.title("Complaint Triage Demo")
st.write("Paste a customer complaint. The demo checks for template letters, picks the team, "
         "names the topic and estimates whether the bank will owe the customer a fix.")

cols = st.columns(len(EXAMPLES))
for col, (name, text) in zip(cols, EXAMPLES.items()):
    if col.button(name, use_container_width=True):
        st.session_state["text"] = text

text = st.text_area("Complaint text", key="text", height=170,
                    placeholder="At least 10 words...")

c1, c2 = st.columns(2)
products = ["Let the model decide"] + sorted(a.issues_by_product)
product = c1.selectbox("Product (optional)", products)
product = None if product == products[0] else product
issues = ["(not given)"] + (a.issues_by_product.get(product, []) if product else [])
issue = c2.selectbox("Issue (optional)", issues, disabled=product is None)
issue = None if issue == issues[0] else issue

if st.button("Analyse complaint", type="primary"):
    try:
        r = a.analyze(text, product, issue)
    except ValueError as e:
        st.warning(str(e))
        st.stop()

    m1, m2, m3 = st.columns(3)
    tiles = [
        (m1, "Template check", "Template" if r.is_template else "Individual",
         f"{r.n_twins:,} near-copies among known complaints"),
        (m2, "Team", r.team, f"Model is {r.team_confidence:.0%} sure"),
        (m3, "Relief risk", r.relief_band.capitalize(),
         f"Position in the queue by relief score ({r.relief_probability:.2f}). "
         "The score ranks complaints; it is not a probability."),
    ]
    for col, label, value, note in tiles:
        col.caption(label)
        col.markdown(f"#### {value}")
        col.caption(note)

    st.subheader("Suggested handling")
    if r.is_template:
        st.info("**Template queue.** This text closely matches many known complaints. Template "
                "complaints were closed with relief in under 1% of cases; answer them in a batch "
                "with a reviewed standard reply, and check for any individual detail.")
    if r.auto_route:
        st.success(f"**Route automatically to {r.team}.**")
    else:
        st.warning(f"**Manual triage.** The model is only {r.team_confidence:.0%} sure "
                   f"(threshold {AUTO_ROUTE_CONFIDENCE:.0%}); best guess: {r.team}.")
    if r.relief_band in ("top 10%", "top 20%"):
        st.error(f"**Priority review.** Relief risk is in the {r.relief_band} of the queue: the "
                 "bank has probably made a mistake that it will need to fix.")
    else:
        st.write(f"Relief risk is {r.relief_band}; normal priority "
                 f"(average relief rate: {a.relief_base_rate:.0%}).")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Team probabilities")
        st.bar_chart(pd.DataFrame(r.team_ranking, columns=["Team", "Probability"])
                     .set_index("Team"), horizontal=True)
    with right:
        st.subheader("Topic")
        st.write(f"**{r.topic}**")
        st.caption(f"Topic weight {r.topic_weight:.3f}. Relief model used product: "
                   f"{r.product_used}.")

    with st.expander("Cleaned text the models saw"):
        st.write(r.text)
