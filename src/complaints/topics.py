"""Topic model of complaint texts: TF-IDF + NMF.

NMF on TF-IDF gives topics that are easy to read and explain to non-technical
stakeholders, and it runs in minutes on a laptop.

Runs on individual complaints only; template complaints are flagged by
complaints.duplicates and analysed separately.

Usage:  python -m complaints.topics 10 15 20 25    (one report per topic count)
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "bank_texts.parquet"
FLAGS = ROOT / "data" / "processed" / "template_flags.parquet"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports" / "topics"

# Words that appear in almost every complaint and carry no topic meaning.
DOMAIN_STOP = {
    "amount", "told", "said", "called", "call", "calls", "asked", "would", "could", "also",
    "get", "got", "still", "never", "even", "back", "since", "one", "time", "times",
    "please", "help", "know", "want", "make", "made", "going", "went", "like", "just",
    "dont", "did", "didnt", "im", "ive", "able", "day", "days", "said", "says", "us",
}
STOP_WORDS = sorted(ENGLISH_STOP_WORDS | DOMAIN_STOP)
SEED = 42

# Generic words in company names that do describe a problem, so they stay in.
_KEEP_FROM_NAMES = {"bank", "credit", "card", "cards", "union", "mortgage", "loan", "loans",
                    "savings", "financial", "payment", "payments", "money", "cash", "app",
                    "student", "auto", "home", "services", "service", "national", "federal"}


def company_stop_words(companies: pd.Series, min_count: int = 30) -> set[str]:
    """Name tokens of frequent companies, so topics describe problems, not banks."""
    names = companies.value_counts()
    tokens = " ".join(names[names >= min_count].index).lower()
    words = {w for w in pd.Series(tokens.split()).str.replace(r"[^a-z]", "", regex=True) if len(w) > 2}
    return words - _KEEP_FROM_NAMES


def build_vectorizer(extra_stop: set[str] | None = None) -> TfidfVectorizer:
    stop = sorted(set(STOP_WORDS) | (extra_stop or set()))
    return TfidfVectorizer(
        stop_words=stop, lowercase=True, token_pattern=r"(?u)\b[a-z][a-z]{2,}\b",
        ngram_range=(1, 2), min_df=25, max_df=0.4, max_features=30_000, sublinear_tf=True,
    )


def topic_diversity(components: np.ndarray, top_n: int = 15) -> float:
    """Share of unique words among all topics' top words (1.0 = no overlap)."""
    top = np.argsort(components, axis=1)[:, -top_n:]
    return len(np.unique(top)) / top.size


def fit(k: int, X, vec: TfidfVectorizer, df: pd.DataFrame) -> tuple[NMF, np.ndarray]:
    nmf = NMF(n_components=k, init="nndsvda", random_state=SEED, max_iter=800)
    W = nmf.fit_transform(X)
    terms = np.array(vec.get_feature_names_out())
    topic = W.argmax(axis=1)
    weak = W.max(axis=1) < 0.01
    relief = df["company_response"].str.contains("relief", case=False, na=False).to_numpy()
    base = relief.mean()

    lines = [
        f"# Topics, k = {k}",
        "",
        f"- Complaints: {len(df):,}; no clear topic (max weight < 0.01): {weak.mean():.1%}",
        f"- Topic diversity (unique share of top-15 words): {topic_diversity(nmf.components_):.2f}",
        f"- Reconstruction error: {nmf.reconstruction_err_:.1f}",
        f"- Overall relief rate: {base:.1%}",
        "",
        "| # | Share | Relief rate | Main product | Top words |",
        "|---:|---:|---:|---|---|",
    ]
    for t in np.argsort(-np.bincount(topic[~weak], minlength=k)):
        m = (topic == t) & ~weak
        words = ", ".join(terms[np.argsort(nmf.components_[t])[::-1][:10]])
        product = df.loc[m, "product"].value_counts().index[0] if m.any() else "-"
        lines.append(f"| {t} | {m.mean():.1%} | {relief[m].mean():.1%} | {product} | {words} |")

    lines += ["", "## Example complaints (start of text, strongest match)", ""]
    for t in range(k):
        idx = np.argsort(W[:, t])[::-1][:2]
        lines.append(f"**Topic {t}**")
        lines += [f"- {df['text'].iloc[i][:220]}..." for i in idx]
        lines.append("")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"topics_k{k}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:6 + 3 + k]), flush=True)
    return nmf, W


def main(ks: list[int]) -> None:
    df = pd.read_parquet(DATA, columns=["complaint_id", "product", "issue", "company",
                                        "company_response", "text"])
    flags = pd.read_parquet(FLAGS)
    df = df.merge(flags[["complaint_id", "is_template"]], on="complaint_id")
    print(f"Leaving out {df['is_template'].sum():,} template complaints "
          "(see complaints.duplicates)")
    df = df[~df["is_template"]].reset_index(drop=True)
    vec = build_vectorizer(company_stop_words(df["company"]))
    X = vec.fit_transform(df["text"])
    print(f"TF-IDF matrix: {X.shape[0]:,} complaints x {X.shape[1]:,} terms\n")
    MODELS.mkdir(exist_ok=True)
    for k in ks:
        nmf, W = fit(k, X, vec, df)
        joblib.dump({"vectorizer": vec, "nmf": nmf}, MODELS / f"topics_k{k}.joblib")
        pd.DataFrame({"complaint_id": df["complaint_id"], "topic": W.argmax(axis=1),
                      "topic_weight": W.max(axis=1)}).to_parquet(
            MODELS / f"topic_assignments_k{k}.parquet", index=False)
        print()


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [15])
