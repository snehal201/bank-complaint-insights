"""First look at the bank complaints: volumes, products, issues, responses.

Writes reports/eda_summary.md and charts under reports/figures/.
Usage:  python -m complaints.eda
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "bank_complaints.parquet"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def md_table(s: pd.Series, name: str, total: int) -> str:
    rows = [f"| {name} | Complaints | Share |", "|---|---:|---:|"]
    rows += [f"| {k} | {v:,} | {pct(v / total)} |" for k, v in s.items()]
    return "\n".join(rows)


def save_barh(s: pd.Series, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(s) + 1.2))
    s.sort_values().plot.barh(ax=ax, color="#2f6690")
    ax.set_title(title, loc="left")
    ax.set_xlabel("Complaints")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(DATA)
    FIG.mkdir(parents=True, exist_ok=True)
    n = len(df)
    last_full_month = (df["date_received"].max().to_period("M") - 1).to_timestamp()

    monthly = (df[df["date_received"] < last_full_month + pd.offsets.MonthBegin(1)]
               .set_index("date_received").resample("MS").size())
    fig, ax = plt.subplots(figsize=(10, 4))
    for product, s in (df[df["date_received"] < last_full_month + pd.offsets.MonthBegin(1)]
                       .groupby([pd.Grouper(key="date_received", freq="MS"), "product"]).size()
                       .unstack().fillna(0).items()):
        if s.sum() > 0.05 * n:
            ax.plot(s.index, s.values, label=product)
    ax.set_title("Monthly bank complaints by product", loc="left")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "monthly_by_product.png", dpi=130)
    plt.close(fig)

    by_product = df["product"].value_counts()
    top_issues = df["issue"].value_counts().head(15)
    top_companies = df["company"].value_counts().head(15)
    responses = df["company_response"].value_counts()
    save_barh(by_product, "Complaints by product", FIG / "by_product.png")
    save_barh(top_issues, "Top 15 issues", FIG / "top_issues.png")
    save_barh(top_companies, "Top 15 companies by complaint count", FIG / "top_companies.png")

    relief = df["company_response"].str.contains("relief", case=False, na=False)
    monetary = df["company_response"].eq("Closed with monetary relief")
    relief_by_product = (df.assign(relief=relief).groupby("product")["relief"].mean()
                         .sort_values(ascending=False))

    lines = [
        "# First data look: bank complaints (CFPB)",
        "",
        f"- Complaints: **{n:,}** from {df['date_received'].min():%Y-%m-%d} "
        f"to {df['date_received'].max():%Y-%m-%d}",
        f"- With a written narrative (usable for NLP): **{df['has_narrative'].sum():,}** "
        f"({pct(df['has_narrative'].mean())})",
        f"- Companies: {df['company'].nunique():,}; the top 15 account for "
        f"{pct(top_companies.sum() / n)} of complaints",
        f"- Timely company response: {pct(df['timely_response'].mean())}",
        f"- Closed with any relief: {pct(relief.mean())} "
        f"(monetary relief: {pct(monetary.mean())})",
        f"- Monthly volume, last 12 full months: min {monthly.tail(12).min():,}, "
        f"max {monthly.tail(12).max():,}",
        "",
        "## By product", md_table(by_product, "Product", n), "",
        "## Top 15 issues", md_table(top_issues, "Issue", n), "",
        "## Top 15 companies", md_table(top_companies, "Company", n), "",
        "Counts are not adjusted for company size; large banks have more customers, "
        "so they get more complaints. Compare rates only with a customer-count denominator.", "",
        "## Company responses", md_table(responses, "Response", n), "",
        "## Share closed with relief, by product",
        "| Product | Relief rate |", "|---|---:|",
        *[f"| {k} | {pct(v)} |" for k, v in relief_by_product.items()],
        "",
        "Charts: `reports/figures/`.",
    ]
    (REPORTS / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:9]))
    print(f"\nWrote {REPORTS / 'eda_summary.md'}")


if __name__ == "__main__":
    main()
