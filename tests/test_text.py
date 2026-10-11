"""Synthetic tests for addenda.text.clean_report_text (decision C1).

Contract: clean_report_text(text, rule="R2") -> (text_clean, addendum_only_report)
All texts below are invented. No real MIMIC text is used.

Assumptions to check against the C1 decision record (marked ASSUMPTION in the tests):
- the flag is truthy/falsy (bool or 0/1)
- special Unicode whitespace becomes a normal space, words are kept
- "start of a paragraph" means right after a blank line
- the label form used in the label test is covered by the C1 regex
- empty or whitespace-only text returns an empty text and flag False
"""
import pytest

from addenda.text import clean_report_text

# The leak guard blocks the keyword, so it is defined once, here, on a single allowed line.
KW = "ADDENDUM"  # guard:allow synthetic test keyword, no real MIMIC text

BASE = "Synthetic line one.\nSynthetic line two.\nSynthetic line three."
LONG_BASE = " ".join(f"word{i}" for i in range(30))  # 30 words, above the 20-word limit


def clean(text, rule="R2"):
    return clean_report_text(text, rule=rule)


# 1. No keyword: stays the same ---------------------------------------------------------


@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_text_without_keyword_is_unchanged(rule):
    text = "Synthetic findings: stable. Measurement 4.5 mm, no change since prior study."
    cleaned, flag = clean(text, rule)
    assert cleaned == text
    assert not flag


def test_default_rule_is_r2():
    text = LONG_BASE + f"\n\n{KW}: invented attending text"
    assert clean_report_text(text) == clean_report_text(text, rule="R2")


# 2. Unicode whitespace -----------------------------------------------------------------


def test_unicode_whitespace_is_normalized_and_lines_are_kept():
    text = "Synthetic\u00a0line one.\u2003Still line one.\nSynthetic line two."
    cleaned, _ = clean(text)
    assert "\u00a0" not in cleaned
    assert "\u2003" not in cleaned
    assert cleaned.split() == text.replace("\u00a0", " ").replace("\u2003", " ").split()
    assert cleaned.count("\n") == text.count("\n")  # line structure preserved


# 3. Valid headers are truncated ----------------------------------------------------------


def test_plain_header_with_colon_is_truncated():
    text = BASE + f"\n{KW}: invented extra sentence.\nmore invented text"
    cleaned, _ = clean(text)
    assert "invented extra sentence" not in cleaned
    assert "more invented text" not in cleaned
    assert "Synthetic line three." in cleaned


def test_header_with_short_label_and_colon_is_truncated():
    # ASSUMPTION: "<keyword> <short label>:" is covered by the C1 regex.
    text = BASE + f"\n{KW.title()} note: invented extra sentence."
    cleaned, _ = clean(text)
    assert "invented extra sentence" not in cleaned
    assert "Synthetic line three." in cleaned


def test_uppercase_at_paragraph_start_without_colon_is_truncated():
    # ASSUMPTION: a paragraph starts right after a blank line.
    text = BASE + f"\n\n{KW} invented text after the header."
    cleaned, _ = clean(text)
    assert "invented text after the header" not in cleaned
    assert "Synthetic line three." in cleaned


# 4. Hard wrapping false positive -------------------------------------------------------------


def test_keyword_at_line_start_only_because_of_hard_wrapping_is_not_truncated():
    # The line break falls before the word, inside a sentence. This is not a header.
    kw = KW.lower()
    text = (
        "Synthetic findings are stable. Further review is pending, and an\n"
        f"{kw} will be issued when prior images arrive.\n"
        "Synthetic final line."
    )
    cleaned, flag = clean(text)
    assert "Synthetic final line." in cleaned
    assert cleaned == text
    assert not flag


# 5. Attending-review block: R2 removes it, R1 keeps it ----------------------------------------


def test_attending_review_block_is_truncated_in_r2():
    text = BASE + f"\n{KW} AT ATTENDING REVIEW: invented attending text."
    cleaned, _ = clean(text, "R2")
    assert "invented attending text" not in cleaned
    assert "Synthetic line three." in cleaned


def test_attending_review_block_is_kept_in_r1():
    text = BASE + f"\n{KW} AT ATTENDING REVIEW: invented attending text."
    cleaned, _ = clean(text, "R1")
    assert "invented attending text" in cleaned


# 6. References to an existing addendum: the sentence is removed ----------------------------------


@pytest.mark.parametrize(
    "reference",
    [
        f"See {KW.lower()}.",
        f"An {KW.lower()} was issued.",
        f"Refer to the prior {KW.lower()}.",
    ],
)
def test_reference_to_existing_addendum_removes_the_whole_sentence(reference):
    text = f"Synthetic sentence one. {reference} Synthetic sentence two."
    cleaned, _ = clean(text)
    assert KW.lower() not in cleaned.lower()
    assert "Synthetic sentence one." in cleaned
    assert "Synthetic sentence two." in cleaned


# 7. Future and conditional announcements are kept -------------------------------------------------


@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_future_announcement_is_kept(rule):
    sentence = f"An {KW.lower()} will be issued when prior images arrive."
    text = f"Synthetic sentence one. {sentence}"
    cleaned, _ = clean(text, rule)
    assert sentence in cleaned


@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_conditional_announcement_is_kept(rule):
    sentence = f"An {KW.lower()} may follow pending pathology."
    text = f"Synthetic sentence one. {sentence}"
    cleaned, _ = clean(text, rule)
    assert sentence in cleaned


# 8. Several valid headers: cut at the first ----------------------------------------------------------


def test_cuts_at_the_first_valid_header():
    text = BASE + f"\n{KW}: first\nmiddle text\n{KW}: second"
    cleaned, _ = clean(text)
    assert "middle text" not in cleaned
    assert "first" not in cleaned
    assert "Synthetic line three." in cleaned


# 9. Trailing whitespace --------------------------------------------------------------------------


def test_trailing_whitespace_is_removed_only_at_the_end_and_lines_are_kept():
    text = "Synthetic line one.   \nSynthetic line two.  \n\nSynthetic line four.\t"
    cleaned, _ = clean(text)
    assert cleaned == cleaned.rstrip()
    assert cleaned.count("\n") == 3  # line structure preserved
    assert "Synthetic line four." in cleaned

# 10. addendum_only_report -------------------------------------------------------------------------


def test_flag_is_set_when_cleaning_leaves_fewer_than_20_words():
    text = f"Short synthetic intro.\n{KW}: " + " ".join(f"extra{i}" for i in range(40))
    cleaned, flag = clean(text)
    assert len(cleaned.split()) < 20
    assert flag


def test_flag_is_not_set_when_enough_text_remains():
    text = LONG_BASE + f"\n\n{KW}: invented attending text"
    cleaned, flag = clean(text)
    assert len(cleaned.split()) >= 20
    assert not flag


def test_normal_short_report_is_not_confused_with_addendum_only():
    text = "Synthetic short report."
    cleaned, flag = clean(text)
    assert cleaned == text
    assert not flag


# 11. Idempotence -----------------------------------------------------------------------------------


@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_cleaning_twice_gives_the_same_result(rule):
    text = (
        "Synthetic\u00a0line one.   \n"
        f"An {KW.lower()} will be issued later. See {KW.lower()}.\n"
        + LONG_BASE
        + f"\n\n{KW} AT ATTENDING REVIEW: invented text\n{KW}: invented text"
    )
    once, _ = clean(text, rule)
    twice, _ = clean(once, rule)
    assert once == twice


# 12. Empty text -----------------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\n\n", "\u00a0\u2003"])
def test_empty_or_whitespace_only_text_is_deterministic(text):
    # ASSUMPTION: returns an empty text and flag False (nothing was shortened).
    first = clean(text)
    second = clean(text)
    assert first == second
    cleaned, flag = first
    assert cleaned.strip() == ""
    assert not flag