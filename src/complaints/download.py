"""Download the CFPB Consumer Complaint Database bulk export (zip, ~375 MB).

Source: https://www.consumerfinance.gov/data-research/consumer-complaints/
Usage:  python -m complaints.download
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

URL = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
TARGET = RAW_DIR / "complaints.csv.zip"


def download(url: str = URL, target: Path = TARGET) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        print(f"Already downloaded: {target} ({target.stat().st_size / 1e6:.0f} MB)")
        return target
    tmp = target.with_suffix(".part")

    def progress(blocks: int, block_size: int, total: int) -> None:
        if total > 0 and blocks % 2000 == 0:
            done = min(blocks * block_size, total)
            print(f"  {done / 1e6:6.0f} / {total / 1e6:.0f} MB", flush=True)

    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, tmp, reporthook=progress)
    tmp.replace(target)
    print(f"Saved {target} ({target.stat().st_size / 1e6:.0f} MB)")
    return target


if __name__ == "__main__":
    download()
    sys.exit(0)
