import pytest

from complaints.routing import TEAMS
from complaints.service import MODELS, TEAM_DEFAULT_PRODUCT, is_template, relief_band

CUTOFFS = {"top 10%": 0.7, "top 20%": 0.5, "top 30%": 0.4}


def test_relief_band_edges():
    assert relief_band(0.9, CUTOFFS) == "top 10%"
    assert relief_band(0.5, CUTOFFS) == "top 20%"
    assert relief_band(0.45, CUTOFFS) == "top 30%"
    assert relief_band(0.1, CUTOFFS) == "below top 30%"


def test_template_threshold():
    assert is_template(5) and not is_template(4)


def test_every_team_has_a_default_product_of_that_team():
    for team, product in TEAM_DEFAULT_PRODUCT.items():
        assert TEAMS[product] == team
    assert set(TEAM_DEFAULT_PRODUCT) == set(TEAMS.values())


@pytest.mark.skipif(not (MODELS / "relief.joblib").exists(), reason="models not built")
def test_end_to_end_on_trained_models():
    from complaints.service import ComplaintAnalyzer
    r = ComplaintAnalyzer().analyze(
        "I was charged an overdraft fee of $35 on my checking account even though my "
        "balance was positive when the purchase went through. The bank refused to refund it."
    )
    assert r.team == "Accounts"
    assert 0 <= r.relief_probability <= 1
    assert not r.is_template
    with pytest.raises(ValueError):
        ComplaintAnalyzer().analyze("too short")
