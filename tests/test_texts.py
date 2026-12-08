from complaints.texts import clean_text


def test_removes_masks_and_amounts():
    raw = "On XX/XX/2025 I sent {$1,250.00} to XXXX XXXX and   it never arrived."
    assert clean_text(raw) == "On I sent amount to and it never arrived."


def test_keeps_normal_words_with_x():
    assert clean_text("Xbox refund was taxed") == "Xbox refund was taxed"
