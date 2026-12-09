"""Text and category features for the relief model.

Kept apart from relief.py so the saved model loads with scikit-learn alone
(no XGBoost or matplotlib), which keeps the web demo small.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

from complaints.topics import STOP_WORDS, company_stop_words

CATEGORICAL = ["product", "issue", "sub_issue"]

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
