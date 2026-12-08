"""Relief risk: which complaints are likely to end with the customer getting relief?

Target: the company closed the complaint with monetary or non-monetary relief.
Use: put likely-relief complaints at the front of the queue, so the cases where the
bank was probably wrong are fixed first and fastest.

Features: complaint text (TF-IDF, company names removed) + product, issue, sub-issue.
The company is left out on purpose: inside one bank it is constant, and the model
should learn which problems lead to relief, not which banks pay.
Individual complaints only; 'Untimely response' cases have no outcome and are dropped.
Time split as in complaints.routing.

Usage:  python -m complaints.relief
"""
from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from complaints.routing import TEST_START
from complaints.topics import STOP_WORDS, company_stop_words

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports" / "relief"
CATEGORICAL = ["product", "issue", "sub_issue"]
SEED = 42


def load() -> pd.DataFrame:
    texts = pd.read_parquet(PROCESSED / "bank_texts.parquet")
    flags = pd.read_parquet(PROCESSED / "template_flags.parquet")
    df = texts.merge(flags[["complaint_id", "is_template"]], on="complaint_id")
    df = df[~df["is_template"] & df["company_response"].str.startswith("Closed")].copy()
    df["relief"] = df["company_response"].str.contains("relief").astype(int)
    df[CATEGORICAL] = df[CATEGORICAL].fillna("(none)")
    return df.reset_index(drop=True)


# Brand names and nicknames customers use that the company-name list misses.
# Found by reading the model's top words; without this the model learns banks, not problems.
BRAND_RE = re.compile(
    r"\b(cash\s?app|zelle|venmo|pay\s?pal|citi(bank|group)?|boa|bofa|bank of america|amex|"
    r"american express|vystar|revolut|comenity|macy'?s|jp\s?morgan|morgan|newrez|chase|"
    r"wells\s?fargo|wells|fargo|capital\s?one|navy\s?federal|nfcu|synchrony|discover|"
    r"chime|sofi|ally|usaa|pnc|td|truist|mohela|nelnet|aidvantage|santander|coinbase|vanilla|marcus)\b",
    re.IGNORECASE)


def mask_brands(text: pd.Series) -> pd.Series:
    return text.str.replace(BRAND_RE, " ", regex=True)


class Features:
    """TF-IDF on text + one-hot categories, fitted on training data only."""

    def __init__(self, companies: pd.Series):
        stop = sorted(set(STOP_WORDS) | company_stop_words(companies, min_count=5))
        self.tfidf = TfidfVectorizer(stop_words=stop, token_pattern=r"(?u)\b[a-z][a-z]{2,}\b",
                                     ngram_range=(1, 2), min_df=5, max_df=0.5,
                                     max_features=40_000, sublinear_tf=True)
        self.onehot = OneHotEncoder(handle_unknown="ignore", min_frequency=20)

    def fit_transform(self, df: pd.DataFrame):
        return hstack([self.tfidf.fit_transform(mask_brands(df["text"])),
                       self.onehot.fit_transform(df[CATEGORICAL])]).tocsr()

    def transform(self, df: pd.DataFrame):
        return hstack([self.tfidf.transform(mask_brands(df["text"])),
                       self.onehot.transform(df[CATEGORICAL])]).tocsr()

    def names(self) -> np.ndarray:
        return np.concatenate([self.tfidf.get_feature_names_out(),
                               self.onehot.get_feature_names_out(CATEGORICAL)])


def lift_table(y: np.ndarray, score: np.ndarray, shares=(0.1, 0.2, 0.3)) -> list[str]:
    """If the team reviews the top x% riskiest complaints first, what do they catch?"""
    order = np.argsort(-score)
    base = y.mean()
    rows = ["| Review first | Relief rate in that group | Lift vs. random | Share of all relief cases caught |",
            "|---:|---:|---:|---:|"]
    for s in shares:
        top = order[: int(round(s * len(y)))]
        rate = y[top].mean()
        rows.append(f"| top {s:.0%} | {rate:.1%} | {rate / base:.1f}x | {y[top].sum() / y.sum():.1%} |")
    return rows


def main() -> None:
    df = load()
    train = df[df["date_received"] < TEST_START]
    test = df[df["date_received"] >= TEST_START]
    y_tr, y_te = train["relief"].to_numpy(), test["relief"].to_numpy()
    print(f"Train {len(train):,} (relief {y_tr.mean():.1%}) | test {len(test):,} (relief {y_te.mean():.1%})")

    feats = Features(df["company"])
    X_tr, X_te = feats.fit_transform(train), feats.transform(test)

    models = {
        "Logistic regression": LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"),
        "XGBoost": XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.08,
                                 subsample=0.8, colsample_bytree=0.5, min_child_weight=3,
                                 scale_pos_weight=(1 - y_tr.mean()) / y_tr.mean(),
                                 eval_metric="aucpr", random_state=SEED, n_jobs=-1),
    }
    scores, rows = {}, []
    # Category-only model: is the text worth anything beyond product and issue?
    cat = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
    lr_cat = LogisticRegression(max_iter=3000, class_weight="balanced").fit(
        cat.fit_transform(train[CATEGORICAL]), y_tr)
    s = lr_cat.predict_proba(cat.transform(test[CATEGORICAL]))[:, 1]
    rows.append(("Product + issue only (logistic regression)", roc_auc_score(y_te, s),
                 average_precision_score(y_te, s)))
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        scores[name] = m.predict_proba(X_te)[:, 1]
        rows.append((f"Text + product + issue ({name})", roc_auc_score(y_te, scores[name]),
                     average_precision_score(y_te, scores[name])))
        print(f"  {rows[-1][0]}: ROC AUC {rows[-1][1]:.3f}, PR AUC {rows[-1][2]:.3f}")

    best = max(models, key=lambda n: average_precision_score(y_te, scores[n]))
    lr = models["Logistic regression"]
    names = feats.names()
    coef = lr.coef_[0]
    is_word = np.arange(len(names)) < len(feats.tfidf.get_feature_names_out())
    up = [names[i] for i in np.argsort(-coef) if is_word[i]][:20]
    down = [names[i] for i in np.argsort(coef) if is_word[i]][:20]

    by_issue = (df.groupby("issue")["relief"].agg(["size", "mean"])
                .query("size >= 150").sort_values("mean", ascending=False))

    lines = [
        "# Relief risk: which complaints end with the customer getting relief?",
        "",
        f"- Data: {len(df):,} individual bank complaints with a final outcome, Jan-Feb 2025. "
        f"Relief rate {df['relief'].mean():.1%}.",
        f"- Train: {len(train):,} received before {TEST_START}; test: {len(test):,} after.",
        "- Company is not a feature, and bank and app names are masked in the text (a first "
        "version picked up nicknames like \"bofa\" and \"citi\"), so the model learns which "
        "problems lead to relief, not which banks pay.",
        "- Relief was more common in the test weeks than in training "
        f"({train['relief'].mean():.1%} vs. {test['relief'].mean():.1%}).",
        "",
        "## Model comparison (test set)",
        f"Random guessing gives ROC AUC 0.5 and PR AUC {y_te.mean():.3f} (the relief rate).",
        "",
        "| Model | ROC AUC | PR AUC |", "|---|---:|---:|",
        *[f"| {n} | {a:.3f} | {p:.3f} |" for n, a, p in rows],
        "",
        f"## Using the score to order the queue ({best})",
        *lift_table(y_te, scores[best]),
        "",
        "## Words that push towards relief (logistic regression)",
        ", ".join(up),
        "",
        "## Words that push away from relief",
        ", ".join(down),
        "",
        "## Relief rate by issue (issues with at least 150 complaints)",
        "| Issue | Complaints | Relief rate |", "|---|---:|---:|",
        *[f"| {i} | {int(r['size']):,} | {r['mean']:.1%} |" for i, r in by_issue.iterrows()],
    ]
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    MODELS.mkdir(exist_ok=True)
    cutoffs = {f"top {s:.0%}": float(np.quantile(scores[best], 1 - s)) for s in (0.1, 0.2, 0.3)}
    joblib.dump({"features": feats, "model": models[best], "name": best, "cutoffs": cutoffs,
                 "base_rate": float(df["relief"].mean()),
                 "issues_by_product": {p: sorted(g["issue"].unique()) for p, g in df.groupby("product")}},
                MODELS / "relief.joblib")
    print("\n".join(lines))


if __name__ == "__main__":
    # Import from the package so the pickled Features class is complaints.relief.Features,
    # not __main__.Features (which the app could not load).
    from complaints.relief import main as package_main
    package_main()
