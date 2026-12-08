import pandas as pd

from complaints.prepare import COLUMNS, clean_chunk


def raw_row(**overrides):
    row = {col: "" for col in COLUMNS}
    row.update({
        "Date received": "2024-03-01",
        "Product": "Checking or savings account",
        "Issue": "Managing an account",
        "Consumer complaint narrative": "  My account was closed without notice.  ",
        "Company": "Example Bank",
        "Date sent to company": "2024-03-03",
        "Timely response?": "Yes",
        "Complaint ID": "1",
    })
    row.update(overrides)
    return row


def test_keeps_bank_product_and_cleans_fields():
    out = clean_chunk(pd.DataFrame([raw_row()]))
    assert len(out) == 1
    rec = out.iloc[0]
    assert rec["narrative"] == "My account was closed without notice."
    assert rec["has_narrative"]
    assert rec["timely_response"]
    assert rec["days_to_company"] == 2


def test_drops_non_bank_products_and_old_dates():
    rows = [
        raw_row(**{"Product": "Debt collection"}),
        raw_row(**{"Date received": "2019-05-01"}),
        raw_row(),
    ]
    assert len(clean_chunk(pd.DataFrame(rows))) == 1


def test_blank_narrative_becomes_missing():
    out = clean_chunk(pd.DataFrame([raw_row(**{"Consumer complaint narrative": "   "})]))
    assert pd.isna(out.iloc[0]["narrative"])
    assert not out.iloc[0]["has_narrative"]


def test_export_without_narrative_column():
    row = raw_row()
    del row["Consumer complaint narrative"]
    out = clean_chunk(pd.DataFrame([row]))
    assert len(out) == 1
    assert not out.iloc[0]["has_narrative"]
