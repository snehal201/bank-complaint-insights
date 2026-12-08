"""Routing classifier: read a complaint, predict the team that should handle it.

Teams are built from the CFPB product field. Training uses individual complaints
(template complaints are caught earlier by complaints.duplicates). The split is
by time, as it would be in production: train on complaints received before
TEST_START, test on the rest.

Usage:  python -m complaints.routing
"""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports" / "routing"

TEST_START = "2025-02-10"
SEED = 42

TEAMS = {
    "Checking or savings account": "Accounts",
    "Money transfer, virtual currency, or money service": "Payments & transfers",
    "Credit card": "Cards",
    "Credit card or prepaid card": "Cards",
    "Prepaid card": "Cards",
    "Mortgage": "Mortgages",
    "Student loan": "Student loans",
    "Vehicle loan or lease": "Consumer lending",
    "Payday loan, title loan, or personal loan": "Consumer lending",
    "Payday loan, title loan, personal loan, or advance loan": "Consumer lending",
}


def to_team(products: pd.Series) -> pd.Series:
    teams = products.map(TEAMS)
    if teams.isna().any():
        raise ValueError(f"Unmapped products: {sorted(products[teams.isna()].unique())}")
    return teams


def tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=3, max_df=0.5,
                           sublinear_tf=True, stop_words="english")


def candidates() -> dict[str, Pipeline]:
    return {
        "Baseline: always the biggest team": Pipeline(
            [("tfidf", tfidf()), ("clf", DummyClassifier(strategy="most_frequent"))]),
        "TF-IDF + logistic regression": Pipeline(
            [("tfidf", tfidf()),
             ("clf", LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))]),
        "TF-IDF + linear SVM": Pipeline(
            [("tfidf", tfidf()), ("clf", LinearSVC(C=0.5, class_weight="balanced",
                                                  random_state=SEED))]),
    }


def coverage_table(proba: np.ndarray, classes: np.ndarray, y: pd.Series,
                   thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)) -> list[str]:
    """Auto-route only when the model is confident; the rest go to a person."""
    pred = classes[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    rows = ["| Confidence at least | Auto-routed | Accuracy of auto-routed | Sent to a person |",
            "|---:|---:|---:|---:|"]
    for t in thresholds:
        m = conf >= t
        acc = (pred[m] == y.to_numpy()[m]).mean() if m.any() else float("nan")
        rows.append(f"| {t:.1f} | {m.mean():.1%} | {acc:.1%} | {1 - m.mean():.1%} |")
    return rows


def main() -> None:
    texts = pd.read_parquet(PROCESSED / "bank_texts.parquet",
                            columns=["complaint_id", "product", "date_received", "text"])
    flags = pd.read_parquet(PROCESSED / "template_flags.parquet")
    df = texts.merge(flags[["complaint_id", "is_template"]], on="complaint_id")
    df["team"] = to_team(df["product"])
    indiv = df[~df["is_template"]]
    train = indiv[indiv["date_received"] < TEST_START]
    test = indiv[indiv["date_received"] >= TEST_START]
    tmpl_test = df[df["is_template"] & (df["date_received"] >= TEST_START)]
    print(f"Train {len(train):,} | test {len(test):,} (from {TEST_START})")

    results, fitted = [], {}
    for name, pipe in candidates().items():
        pipe.fit(train["text"], train["team"])
        pred = pipe.predict(test["text"])
        results.append((name, accuracy_score(test["team"], pred),
                        f1_score(test["team"], pred, average="macro")))
        fitted[name] = pipe
        print(f"  {name}: accuracy {results[-1][1]:.3f}, macro F1 {results[-1][2]:.3f}")

    best_name = max(results, key=lambda r: r[2])[0]
    # The probability table needs predict_proba, so the deployed model is logistic
    # regression unless the SVM is clearly better.
    lr_name = "TF-IDF + logistic regression"
    lr_f1 = dict((r[0], r[2]) for r in results)[lr_name]
    chosen = lr_name if dict((r[0], r[2]) for r in results)[best_name] - lr_f1 < 0.01 else best_name
    model = fitted[chosen]
    pred = model.predict(test["text"])
    report = classification_report(test["team"], pred, digits=3, output_dict=True)

    REPORTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(test["team"], pred, normalize="true",
                                            values_format=".2f", cmap="Blues", ax=ax,
                                            xticks_rotation=35, colorbar=False)
    ax.set_title(f"Routing: share of each true team (rows) sent to each team\n{chosen}",
                 loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    lines = [
        "# Routing classifier",
        "",
        f"- Task: predict the handling team from the complaint text ({len(TEAMS)} products "
        f"grouped into {len(set(TEAMS.values()))} teams).",
        f"- Data: individual bank complaints, Jan-Feb 2025. Train: {len(train):,} received "
        f"before {TEST_START}; test: {len(test):,} received from {TEST_START} on.",
        "",
        "## Model comparison (test set)",
        "| Model | Accuracy | Macro F1 |", "|---|---:|---:|",
        *[f"| {n} | {a:.1%} | {f:.3f} |" for n, a, f in results],
        "",
        f"Chosen model: **{chosen}**.",
        "",
        "## Per team (chosen model)",
        "| Team | Precision | Recall | F1 | Test complaints |", "|---|---:|---:|---:|---:|",
        *[f"| {t} | {r['precision']:.1%} | {r['recall']:.1%} | {r['f1-score']:.3f} | "
          f"{int(r['support']):,} |" for t, r in report.items() if isinstance(r, dict)
          and t not in ("macro avg", "weighted avg")],
        "",
        "Confusion matrix: `reports/routing/confusion_matrix.png`.",
    ]
    cm = pd.crosstab(test["team"], pd.Series(pred, index=test.index), normalize="index")
    off = cm.where(~np.eye(len(cm), dtype=bool)).stack().sort_values(ascending=False)
    (true_t, pred_t), share = off.index[0], off.iloc[0]
    lines += ["", f"Biggest mix-up: {share:.0%} of **{true_t}** complaints are sent to "
              f"**{pred_t}**. These are often genuinely ambiguous (for example a Zelle payment "
              "made from a checking account), so a shared queue or a clear routing rule for "
              "them is worth more than a better model."]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(test["text"])
        lines += ["", "## How much routing can be automated",
                  "Route automatically only when the model is confident enough; "
                  "everything else goes to a person.", "",
                  *coverage_table(proba, model.classes_, test["team"])]
    if len(tmpl_test):
        tp = model.predict(tmpl_test["text"])
        lines += ["", "## Template complaints (not used in training)",
                  f"On {len(tmpl_test):,} template complaints from the test period, the model "
                  f"picks the right team {accuracy_score(tmpl_test['team'], tp):.1%} of the time."]

    (REPORTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "routing.joblib")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
