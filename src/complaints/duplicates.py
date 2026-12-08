"""Flag template (mass-submitted, near-duplicate) complaints.

A complaint counts as a template complaint when at least MIN_TWINS other
complaints have a TF-IDF cosine similarity above SIM_THRESHOLD with it.
In Jan-Feb 2025 about 60% of bank complaints with text were templates, and
they were almost never closed with relief, so topics and models are built on
individual complaints and templates are analysed separately.

Usage:  python -m complaints.duplicates
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from complaints.topics import build_vectorizer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "bank_texts.parquet"
OUT = ROOT / "data" / "processed" / "template_flags.parquet"
MODELS = ROOT / "models"

SIM_THRESHOLD = 0.5
MIN_TWINS = 5


def count_twins(X, threshold: float = SIM_THRESHOLD, chunk: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """For each row of an L2-normalised sparse matrix: max similarity to another row,
    and how many other rows exceed the threshold."""
    n = X.shape[0]
    maxsim = np.zeros(n, np.float32)
    twins = np.zeros(n, np.int32)
    XT = X.T.tocsc()
    for s in range(0, n, chunk):
        S = (X[s:s + chunk] @ XT).toarray()
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = 0
        maxsim[s:s + chunk] = S.max(axis=1)
        twins[s:s + chunk] = (S > threshold).sum(axis=1)
    return maxsim, twins


def main() -> None:
    df = pd.read_parquet(DATA, columns=["complaint_id", "text"])
    vec = build_vectorizer()
    X = vec.fit_transform(df["text"]).astype(np.float32)
    maxsim, twins = count_twins(X)
    # Index used by the demo app to check a new complaint against all known ones.
    MODELS.mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vec, "matrix": X.tocsr()}, MODELS / "template_index.joblib",
                compress=3)
    out = pd.DataFrame({"complaint_id": df["complaint_id"], "max_similarity": maxsim,
                        "n_twins": twins, "is_template": twins >= MIN_TWINS})
    out.to_parquet(OUT, index=False)
    print(f"Template complaints: {out['is_template'].sum():,} of {len(out):,} "
          f"({out['is_template'].mean():.1%})")


if __name__ == "__main__":
    main()
