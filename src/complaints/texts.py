"""Extract bank complaints that have a written narrative from the CFPB archive.

The archive (https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/
cfpb-consumer-complaint-database-narratives-archive/) holds narratives published up to
14 Aug 2026. Put one or more archive zips in data/raw/archive/.

Usage:  python -m complaints.texts
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from complaints.prepare import BANK_PRODUCTS, clean_chunk

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_DIR = ROOT / "data" / "raw" / "archive"
OUT = ROOT / "data" / "processed" / "bank_texts.parquet"

# The CFPB masks personal details as XX/XX/XXXX or XXXX and wraps amounts in {$..}.
_MASK = re.compile(r"X{2,}(?:/(?:X{2,}|\d{2,4}|<?year>?))*")
_AMOUNT = re.compile(r"\{\$[\d,]+(?:\.\d+)?\}")
_SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Remove CFPB masking tokens, replace amounts with a placeholder, squash spaces."""
    text = _AMOUNT.sub(" amount ", text)
    text = _MASK.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def extract(archive_dir: Path = ARCHIVE_DIR, out: Path = OUT) -> pd.DataFrame:
    zips = sorted(archive_dir.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"No archive zips in {archive_dir}")
    parts = []
    for z in zips:
        for chunk in pd.read_csv(z, compression="zip", dtype=str, chunksize=200_000,
                                 keep_default_na=False, na_values=[""]):
            chunk = chunk[chunk["Product"].isin(BANK_PRODUCTS)]
            parts.append(clean_chunk(chunk, start_date="2011-01-01"))
        print(f"  {z.name}: {sum(len(p) for p in parts):,} bank rows so far", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df = df[df["has_narrative"]].drop_duplicates("complaint_id")
    df = df.assign(text=df["narrative"].map(clean_text))
    df = df[df["text"].str.split().str.len() >= 10].reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Saved {len(df):,} bank complaints with text to {out}")
    return df


if __name__ == "__main__":
    extract()
