import numpy as np

from complaints.relief import lift_table


def test_lift_table_perfect_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    score = np.array([0.9, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    rows = lift_table(y, score, shares=(0.2,))
    # Top 20% = the 2 relief cases: 100% rate, 5x lift, all relief cases caught.
    assert rows[-1] == "| top 20% | 100.0% | 5.0x | 100.0% |"


def test_mask_brands_removes_bank_and_app_names():
    import pandas as pd
    from complaints.relief import mask_brands
    out = mask_brands(pd.Series(["BofA and Cash App froze my Zelle payment at Wells Fargo"]))[0]
    assert out.split() == ["and", "froze", "my", "payment", "at"]
