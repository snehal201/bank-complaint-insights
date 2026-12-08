"""Filter the raw CFPB export down to bank-product complaints and save as parquet.

Keeps complaints about products a retail bank sells (accounts, cards, transfers,
mortgages, consumer loans) received on or after START_DATE. Credit-bureau and
debt-collection complaints are dropped: they are mostly about bureaus and
collectors, not banks.

Usage:  python -m complaints.prepare
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_ZIP = ROOT / "data" / "raw" / "complaints.csv.zip"
OUT = ROOT / "data" / "processed" / "bank_complaints.parquet"

START_DATE = "2023-01-01"

BANK_PRODUCTS = {
    "Checking or savings account",
    "Credit card",
    "Credit card or prepaid card",
    "Prepaid card",
    "Money transfer, virtual currency, or money service",
    "Mortgage",
    "Vehicle loan or lease",
    "Payday loan, title loan, or personal loan",
    "Payday loan, title loan, personal loan, or advance loan",
    "Student loan",
}

# Raw CSV header -> snake_case name used everywhere else in the project.
COLUMNS = {
    "Date received": "date_received",
    "Product": "product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Consumer complaint narrative": "narrative",
    "Company public response": "company_public_response",
    "Company": "company",
    "State": "state",
    "Tags": "tags",
    "Submitted via": "submitted_via",
    "Date sent to company": "date_sent_to_company",
    "Company response to consumer": "company_response",
    "Timely response?": "timely_response",
    "Complaint ID": "complaint_id",
}


def clean_chunk(chunk: pd.DataFrame, start_date: str = START_DATE) -> pd.DataFrame:
    """Rename, filter to bank products and date range, and type the columns.

    The CFPB stopped publishing complaint narratives in August 2026, so current
    exports have no narrative column; it is then added as all-missing.
    """
    chunk = chunk.rename(columns=COLUMNS)
    if "narrative" not in chunk:
        chunk = chunk.assign(narrative=None)
    chunk = chunk[list(COLUMNS.values())]
    chunk = chunk[chunk["product"].isin(BANK_PRODUCTS)]
    chunk = chunk.assign(
        date_received=pd.to_datetime(chunk["date_received"], errors="coerce"),
        date_sent_to_company=pd.to_datetime(chunk["date_sent_to_company"], errors="coerce"),
    )
    chunk = chunk[chunk["date_received"] >= pd.Timestamp(start_date)]
    narrative = chunk["narrative"].fillna("").str.strip()
    return chunk.assign(
        narrative=narrative.where(narrative != "", None),
        has_narrative=narrative != "",
        timely_response=chunk["timely_response"].eq("Yes"),
        days_to_company=(chunk["date_sent_to_company"] - chunk["date_received"]).dt.days,
    )


def prepare(raw_zip: Path = RAW_ZIP, out: Path = OUT, chunksize: int = 500_000) -> pd.DataFrame:
    parts = []
    header = pd.read_csv(raw_zip, compression="zip", nrows=0).columns
    reader = pd.read_csv(
        raw_zip, compression="zip", dtype=str, chunksize=chunksize,
        usecols=[c for c in COLUMNS if c in header], keep_default_na=False, na_values=[""],
    )
    for i, chunk in enumerate(reader, 1):
        parts.append(clean_chunk(chunk))
        print(f"  chunk {i}: kept {sum(len(p) for p in parts):,} rows so far", flush=True)
    df = pd.concat(parts, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Saved {len(df):,} bank complaints to {out}")
    return df


if __name__ == "__main__":
    prepare()
