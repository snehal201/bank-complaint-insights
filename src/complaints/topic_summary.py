"""Named topics (k=16) and the business summary: size, relief rate, templates.

Names were given by reading the top words and the strongest example complaints
in reports/topics/topics_k16.md. Refit the model and the numbers change, so
re-check the names after any refit.

Usage:  python -m complaints.topic_summary
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
ASSIGN = ROOT / "models" / "topic_assignments_k16.parquet"
OUT = ROOT / "reports" / "topics" / "summary.md"

TOPIC_NAMES = {
    0: "Can't reach the bank: phone, email, identity checks",
    1: "Cash App account and card problems",
    2: "Formal legal letters (foreclosure, disputes)",
    3: "Template-style: Zelle dispute handling (residual)",
    4: "Direct deposit / paycheck not credited",
    5: "Loan and mortgage payments: misapplied, late, escrow",
    6: "Overdraft and account fees",
    7: "Credit card use, balance and charges",
    8: "Wrong information on credit report",
    9: "Checks, deposits and funds held",
    10: "Template-style: Cash App 'unfair practices' (residual)",
    11: "Student loan repayment, forbearance, forgiveness",
    12: "Money sent to the wrong person / scam (Zelle)",
    13: "Poor customer service",
    14: "Disputed or unauthorised transactions, fraud refunds",
    15: "Account closed by the bank",
}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    texts = pd.read_parquet(PROCESSED / "bank_texts.parquet",
                            columns=["complaint_id", "product", "company_response"])
    flags = pd.read_parquet(PROCESSED / "template_flags.parquet")
    df = texts.merge(flags[["complaint_id", "is_template"]], on="complaint_id")
    df["relief"] = df["company_response"].str.contains("relief", case=False, na=False)
    df["monetary"] = df["company_response"].eq("Closed with monetary relief")

    tmpl, indiv = df[df["is_template"]], df[~df["is_template"]]
    topics = indiv.merge(pd.read_parquet(ASSIGN), on="complaint_id")
    topics["topic_name"] = topics["topic"].map(TOPIC_NAMES)
    table = (topics.groupby("topic_name")
             .agg(complaints=("complaint_id", "size"), relief=("relief", "mean"),
                  monetary=("monetary", "mean"),
                  main_product=("product", lambda s: s.value_counts().index[0]))
             .sort_values("complaints", ascending=False))
    table["share"] = table["complaints"] / len(topics)

    lines = [
        "# Complaint topics: summary (Jan-Feb 2025, bank products)",
        "",
        "## 1. Most complaints with text are mass-submitted templates",
        f"- {len(df):,} bank complaints with text; **{len(tmpl):,} ({pct(len(tmpl) / len(df))})** "
        "are near-duplicates of at least 5 other complaints (TF-IDF cosine > 0.5).",
        f"- Relief rate: templates **{pct(tmpl['relief'].mean())}**, individual complaints "
        f"**{pct(indiv['relief'].mean())}**.",
        "- Templates by product: " + ", ".join(
            f"{k} {v:,}" for k, v in tmpl["product"].value_counts().head(3).items()) + ".",
        "- Business meaning: template complaints take handling time but almost never lead to "
        "a remedy. Detecting them on arrival lets the team batch them and spend its time on "
        "individual cases.",
        "",
        f"## 2. What individual complaints are about ({len(topics):,} complaints, 16 topics)",
        "",
        "| Topic | Complaints | Share | Relief rate | Monetary relief | Main product |",
        "|---|---:|---:|---:|---:|---|",
        *[f"| {name} | {r.complaints:,} | {pct(r.share)} | {pct(r.relief)} | {pct(r.monetary)} "
          f"| {r.main_product} |" for name, r in table.iterrows()],
        "",
        "Relief rate = share of complaints the company closed with monetary or non-monetary "
        "relief. Method: TF-IDF (1-2 grams, company names removed) + NMF, k = 16; topic = "
        "highest NMF weight.",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
