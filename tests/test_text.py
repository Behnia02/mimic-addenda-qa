"""Synthetic tests for addenda.text.clean_report_text (decision C1).

Contract: clean_report_text(text, rule="R1") -> (text_clean, addendum_only_report)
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


def clean(text, rule="R1"):
    return clean_report_text(text, rule=rule)


# 1. No keyword: stays the same ---------------------------------------------------------


@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_text_without_keyword_is_unchanged(rule):
    text = "Synthetic findings: stable. Measurement 4.5 mm, no change since prior study."
    cleaned, flag = clean(text, rule)
    assert cleaned == text
    assert not flag


def test_default_rule_is_r1():
    text = LONG_BASE + f"\n{KW} AT ATTENDING REVIEW: invented attending text."
    assert clean_report_text(text) == clean_report_text(text, rule="R1")
    assert clean_report_text(text) != clean_report_text(text, rule="R2")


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


V2 = "C1 rule v2 (review finding {})"
REJECTED = "rejected after the v2 review: {}"
INTRO = "Impression normal."
SEC = ("COMPARISON", "FINDINGS")  # guard:allow synthetic section labels, no real MIMIC text
TOP = ("EXAMINATION", "INDICATION")  # guard:allow synthetic section labels, no real MIMIC text


@pytest.mark.xfail(strict=True, reason=REJECTED.format("V1 dropped, header-form announcements are cut (finding 1)"))
@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_header_form_announcement_is_kept(rule):
    sentence = f"{KW}: will follow once prior images are available."
    cleaned, _ = clean(f"{INTRO}\n{sentence}", rule)
    assert sentence in cleaned


@pytest.mark.xfail(strict=True, reason=REJECTED.format("V1 dropped, mid-sentence announcement before a colon is cut (finding 2)"))
@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_mid_sentence_colon_does_not_cut(rule):
    sentence = f"An {KW.lower()} will follow regarding the following: liver lesion."
    cleaned, _ = clean(f"{INTRO} {sentence}", rule)
    assert sentence in cleaned


@pytest.mark.xfail(strict=True, reason=REJECTED.format("V1 dropped, upper-case announcement at paragraph start is cut (finding 3)"))
@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_uppercase_announcement_at_paragraph_start_is_kept(rule):
    sentence = f"{KW} TO FOLLOW after comparison with prior."
    cleaned, _ = clean(f"{INTRO}\n\n{sentence}", rule)
    assert sentence in cleaned


@pytest.mark.xfail(strict=True, reason=V2.format(4))
@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_header_with_long_label_is_cut(rule):
    text = f"{INTRO}\n{KW.title()} regarding comparison with the outside study from another hospital: invented later text."
    cleaned, _ = clean(text, rule)
    assert "invented later text" not in cleaned


@pytest.mark.xfail(strict=True, reason=V2.format(6))
@pytest.mark.parametrize("label", ["(ATTENDING REVIEW)", "- ATTENDING REVIEW"])
def test_punctuated_attending_label_is_cut_in_r2(label):
    cleaned, _ = clean(f"{INTRO}\n{KW} {label}: invented attending text.", "R2")
    assert "invented attending text" not in cleaned


@pytest.mark.xfail(strict=True, reason=V2.format(7))
def test_attending_block_in_paragraph_form_is_kept_in_r1():
    cleaned, _ = clean(f"{INTRO}\n\n{KW} AT ATTENDING REVIEW invented attending text.", "R1")
    assert "invented attending text" in cleaned


@pytest.mark.xfail(strict=True, reason=V2.format(10))
def test_decimal_in_reference_sentence_does_not_leave_a_fragment():
    cleaned, _ = clean(f"Nodule measures 4.5 mm, see {KW.lower()} for details. {INTRO}")
    assert "measures 4." not in cleaned
    assert INTRO in cleaned


@pytest.mark.xfail(strict=True, reason=V2.format(11))
def test_abbreviation_in_reference_sentence_does_not_leave_a_fragment():
    cleaned, _ = clean(f"Discussed with Dr. Smith, see {KW.lower()}. {INTRO}")
    assert "Discussed with Dr." not in cleaned
    assert INTRO in cleaned


@pytest.mark.xfail(strict=True, reason=V2.format(12))
def test_section_headers_before_a_reference_are_kept():
    cleaned, _ = clean(f"{SEC[0]}: None\n{SEC[1]}: See {KW.lower()}. {INTRO}")
    assert f"{SEC[0]}: None" in cleaned
    assert f"{SEC[1]}:" in cleaned


@pytest.mark.xfail(strict=True, reason=V2.format(13))
def test_future_word_in_previous_line_does_not_protect_a_reference():
    cleaned, _ = clean(f"Follow-up CT if needed\nSee {KW.lower()}. {INTRO}")
    assert KW.lower() not in cleaned.lower()
    assert "Follow-up CT if needed" in cleaned


@pytest.mark.xfail(strict=True, reason=V2.format(13))
def test_future_word_about_another_topic_does_not_protect_a_reference():
    cleaned, _ = clean(f"See {KW.lower()} regarding the nodule, which may be benign. {INTRO}")
    assert KW.lower() not in cleaned.lower()


@pytest.mark.xfail(strict=True, reason=V2.format(14))
def test_other_reference_wording_is_removed():
    cleaned, _ = clean(f"As described in the {KW.lower()}, the nodule is stable. {INTRO}")
    assert KW.lower() not in cleaned.lower()


@pytest.mark.xfail(strict=True, reason=REJECTED.format("V8 not adopted"))
@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_addendum_on_top_keeps_the_original_report(rule):
    text = f"{KW}: invented later note.\n\n{TOP[0]}: invented exam\n{TOP[1]}: invented indication\n{LONG_BASE}"
    cleaned, flag = clean(text, rule)
    assert "invented later note" not in cleaned
    assert cleaned.startswith(f"{TOP[0]}: invented exam")
    assert LONG_BASE in cleaned
    assert not flag


@pytest.mark.xfail(strict=True, reason=REJECTED.format("V8 not adopted"))
def test_addendum_on_top_and_at_the_end_are_both_removed():
    text = f"{KW}: invented top note.\n{TOP[0]}: invented exam\n{LONG_BASE}\n{KW}: invented bottom note."
    cleaned, _ = clean(text)
    assert "invented top note" not in cleaned
    assert "invented bottom note" not in cleaned
    assert LONG_BASE in cleaned


def test_report_start_header_after_a_late_addendum_is_not_kept():
    text = f"{LONG_BASE}\n{KW}: invented later note.\n{TOP[0]}: invented exam"
    cleaned, _ = clean(text)
    assert "invented exam" not in cleaned
    assert LONG_BASE in cleaned


def test_comparison_label_inside_a_top_addendum_is_not_kept():
    text = f"{KW}:\n{SEC[0]}: invented outside study now available."
    cleaned, flag = clean(text)
    assert "invented outside study" not in cleaned
    assert flag


@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_upper_case_prefix_before_the_keyword_is_removed(rule):
    cleaned, _ = clean(f"{LONG_BASE}\nCARDIAC {KW}: invented later text.", rule)
    assert "invented later text" not in cleaned
    assert "CARDIAC" not in cleaned
    assert cleaned == LONG_BASE


def test_attending_prefix_is_kept_in_r1_and_cut_in_r2():
    text = f"{LONG_BASE}\nATTENDING {KW}: invented attending text."
    assert "invented attending text" in clean(text, "R1")[0]
    assert "invented attending text" not in clean(text, "R2")[0]


@pytest.mark.xfail(strict=True, reason=REJECTED.format("V1 dropped after a leaked addendum in the v2.1 review"))
@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_announcement_sentence_before_a_colon_is_kept(rule):
    text = f"{INTRO} If priors become available an {KW.lower()} will be dictated\nfurther invented text: invented."
    cleaned, _ = clean(text, rule)
    assert cleaned == text


@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_real_header_with_future_wording_in_the_block_is_cut(rule):
    text = f"{LONG_BASE}\n{KW}: the final report will be sent to the referring physician. New nodule."
    cleaned, _ = clean(text, rule)
    assert cleaned == LONG_BASE


@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_paragraph_header_with_future_wording_later_in_the_line_is_cut(rule):
    text = f"{LONG_BASE}\n\n{KW} The report will be sent to the clinician. New nodule."
    cleaned, _ = clean(text, rule)
    assert cleaned == LONG_BASE


def test_real_addendum_with_a_recommendation_is_still_cut():
    text = f"{LONG_BASE}\n{KW}: comparison with prior shows a new nodule; follow-up may be considered."
    cleaned, _ = clean(text)
    assert cleaned == LONG_BASE


def test_parenthetical_reference_removes_only_the_parenthesis():
    cleaned, _ = clean(f"Prior images are not available at this time (see {KW.lower()}). {INTRO}")
    assert cleaned == f"Prior images are not available at this time. {INTRO}"


def test_parenthetical_announcement_is_kept():
    text = f"Comparison is pending (an {KW.lower()} will follow). {INTRO}"
    cleaned, _ = clean(text)
    assert cleaned == text


@pytest.mark.parametrize("rule", ["R1", "R2"])
def test_v2_cleaning_is_idempotent(rule):
    text = (
        f"{KW}: invented top note.\n{TOP[0]}: invented exam\n{LONG_BASE} (see {KW.lower()}).\n"
        f"CARDIAC {KW}: invented later text."
    )
    once, _ = clean(text, rule)
    twice, _ = clean(once, rule)
    assert once == twice