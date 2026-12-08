import numpy as np
import pandas as pd
import pytest

from complaints.routing import coverage_table, to_team


def test_products_map_to_teams():
    teams = to_team(pd.Series(["Credit card", "Prepaid card", "Vehicle loan or lease"]))
    assert list(teams) == ["Cards", "Cards", "Consumer lending"]


def test_unknown_product_fails_loudly():
    with pytest.raises(ValueError):
        to_team(pd.Series(["Debt collection"]))


def test_coverage_table_counts_confident_predictions():
    proba = np.array([[0.95, 0.05], [0.55, 0.45], [0.1, 0.9]])
    rows = coverage_table(proba, np.array(["A", "B"]), pd.Series(["A", "B", "B"]),
                          thresholds=(0.9,))
    # 2 of 3 are confident at 0.9, both correct; 1 goes to a person.
    assert rows[-1] == "| 0.9 | 66.7% | 100.0% | 33.3% |"
