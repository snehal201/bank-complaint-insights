import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from complaints.duplicates import count_twins


def test_counts_near_duplicates_only():
    docs = [
        "cash app resolution process is unfair and violates consumer law",
        "cash app resolution process is unfair and violates consumer protection law",
        "cash app resolution process unfair violates consumer law badly",
        "my mortgage escrow payment was applied to the wrong month",
    ]
    X = TfidfVectorizer().fit_transform(docs).astype(np.float32)
    maxsim, twins = count_twins(X, threshold=0.5, chunk=2)
    assert list(twins[:3]) == [2, 2, 2]
    assert twins[3] == 0
    assert maxsim[3] < 0.5
