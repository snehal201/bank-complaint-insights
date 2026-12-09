"""One call that runs a new complaint through all three steps.

1. Template check: is it a near-copy of at least 5 known complaints?
2. Routing: which team, how confident, and whether to auto-route.
3. Topic and relief risk: what it is about and how likely the bank owes a fix.

Used by the Streamlit demo (app/streamlit_app.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from complaints.duplicates import MIN_TWINS, SIM_THRESHOLD
from complaints.features import CATEGORICAL
from complaints.texts import clean_text
from complaints.topic_summary import TOPIC_NAMES

MODELS = Path(__file__).resolve().parents[2] / "models"
AUTO_ROUTE_CONFIDENCE = 0.8

# Default product for each team, used for the relief model when the user picks none.
TEAM_DEFAULT_PRODUCT = {
    "Accounts": "Checking or savings account",
    "Payments & transfers": "Money transfer, virtual currency, or money service",
    "Cards": "Credit card",
    "Mortgages": "Mortgage",
    "Student loans": "Student loan",
    "Consumer lending": "Vehicle loan or lease",
}


@dataclass
class Result:
    text: str
    n_twins: int
    max_similarity: float
    is_template: bool
    team: str
    team_confidence: float
    team_ranking: list[tuple[str, float]]
    auto_route: bool
    topic: str
    topic_weight: float
    product_used: str
    relief_probability: float
    relief_band: str


def relief_band(p: float, cutoffs: dict[str, float]) -> str:
    """Place a score among the test-set cutoffs (cutoffs: 'top 10%' -> score)."""
    for label in ("top 10%", "top 20%", "top 30%"):
        if p >= cutoffs[label]:
            return label
    return "below top 30%"


def is_template(n_twins: int) -> bool:
    return n_twins >= MIN_TWINS


class ComplaintAnalyzer:
    def __init__(self, models_dir: Path = MODELS):
        self.index = joblib.load(models_dir / "template_index.joblib")
        self.routing = joblib.load(models_dir / "routing.joblib")
        self.topics = joblib.load(models_dir / "topics_k16.joblib")
        self.relief = joblib.load(models_dir / "relief.joblib")

    @property
    def issues_by_product(self) -> dict[str, list[str]]:
        return self.relief["issues_by_product"]

    @property
    def relief_base_rate(self) -> float:
        return self.relief["base_rate"]

    def analyze(self, raw_text: str, product: str | None = None,
                issue: str | None = None) -> Result:
        text = clean_text(raw_text)
        if len(text.split()) < 10:
            raise ValueError("Please enter at least 10 words.")

        sims = (self.index["vectorizer"].transform([text]) @ self.index["matrix"].T).toarray()[0]
        n_twins = int((sims > SIM_THRESHOLD).sum())

        proba = self.routing.predict_proba([text])[0]
        order = np.argsort(-proba)
        classes = self.routing.classes_
        team, conf = classes[order[0]], float(proba[order[0]])

        W = self.topics["nmf"].transform(self.topics["vectorizer"].transform([text]))[0]
        topic_id = int(W.argmax())

        product_used = product or TEAM_DEFAULT_PRODUCT[team]
        row = pd.DataFrame([{"text": text, "product": product_used,
                             "issue": issue or "(none)", "sub_issue": "(none)"}])
        row[CATEGORICAL] = row[CATEGORICAL].fillna("(none)")
        p = float(self.relief["model"].predict_proba(self.relief["features"].transform(row))[0, 1])

        return Result(
            text=text, n_twins=n_twins, max_similarity=float(sims.max()),
            is_template=is_template(n_twins), team=team, team_confidence=conf,
            team_ranking=[(classes[i], float(proba[i])) for i in order],
            auto_route=conf >= AUTO_ROUTE_CONFIDENCE,
            topic=TOPIC_NAMES[topic_id], topic_weight=float(W.max()),
            product_used=product_used, relief_probability=p,
            relief_band=relief_band(p, self.relief["cutoffs"]),
        )
