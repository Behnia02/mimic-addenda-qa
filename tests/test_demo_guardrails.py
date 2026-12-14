"""Guardrails and templates: allowed inputs, quote verification, wording checks. Made-up texts."""
import pytest

from addenda.demo import guardrails as R
from addenda.demo import templates as T

REPORT = "The lungs show a small\nleft effusion. Heart size is normal. There is one nodule."
IMPRESSION_SPAN = [(REPORT.index("Heart"), len(REPORT))]


# --- inputs -------------------------------------------------------------------------------------------------

def test_only_report_text_and_exam_reach_a_prompt():
    sentinel = "SENTINEL-VALUE"
    case = {"report_text": "Normal study.", "exam_type": "CT", "selection": {"score": sentinel, "source": sentinel},
            "findings": [sentinel], "blind_verdict": {"what_where": sentinel}, "u1": sentinel,
            "note_ref": sentinel, "rule_flags": [sentinel], "ground_truth": {"addendum": sentinel},
            "context": {"age_group": sentinel, "sex": sentinel}}
    out = R.allowed_inputs(case)
    assert set(out) == set(R.ALLOWED_INPUT_FIELDS)
    assert sentinel not in repr(out)


def test_missing_report_text_refused():
    with pytest.raises(R.InputNotAllowed):
        R.allowed_inputs({"exam_type": "CT", "report_text": " "})


# --- quotes -------------------------------------------------------------------------------------------------

def test_quote_across_a_line_break_is_found_and_mapped_back_exactly():
    c = R.verify_quote(REPORT, "a small left effusion")
    assert c.ok and c.exact == "a small\nleft effusion" and REPORT[c.span[0]:c.span[1]] == c.exact


@pytest.mark.parametrize("quote, reason", [
    ("", "empty"), ("effusion", "too_short"), ("a large left effusion", "not_found"),
    ("A small left effusion", "not_found"),           # case must match
])
def test_quote_rejections(quote, reason):
    assert R.verify_quote(REPORT, quote).reason == reason


def test_quote_in_wrong_section():
    assert R.verify_quote(REPORT, "small left effusion", within=IMPRESSION_SPAN).reason == "wrong_section"
    assert R.verify_quote(REPORT, "one nodule", within=IMPRESSION_SPAN).ok


def test_surrounding_quote_marks_ignored_and_occurrences_counted():
    text = "No change. No change."
    c = R.verify_quote(text, "'No change.'")
    assert c.ok and c.occurrences == 2


# --- wording ------------------------------------------------------------------------------------------------

SRC = ["Simple cyst in the left kidney.", "Simple cyst in the right kidney."]


def test_good_card_wording_accepted():
    text = ("The findings place the simple cyst in the left kidney, the impression in the right kidney. "
            "Is this consistent?")
    assert R.check_wording(text, SRC, max_chars=300, question=True) == []
    assert R.check_side_pairing(text, "left", "right") == []


@pytest.mark.parametrize("text, problem", [
    ("The findings place a renal mass on the left, the impression on the right. Is the side consistent?",
     "new words"),
    ("The findings place the cyst on the left, the impression on the right. Is this an error?", "forbidden"),
    ("The findings place the cyst on the left, the impression on the right.", "question mark"),
    ("The report says 'cyst in the upper pole'. Is the side consistent?", "not verbatim"),
])
def test_bad_card_wording_rejected(text, problem):
    problems = R.check_wording(text, SRC, max_chars=300, question=True, report=" ".join(SRC))
    assert any(problem in p for p in problems), problems


def test_swapped_sides_rejected():
    text = "The findings place the cyst on the right, the impression on the left. Is the side consistent?"
    assert R.check_side_pairing(text, "left", "right")


def test_u1_wording_rejects_numbers_and_causal_words():
    terms = ["outside films requested", "comparison"]
    ok = "The text model reacts most to 'outside films requested' and 'comparison'."
    assert R.check_wording(ok, terms, max_chars=400, forbid_numbers=True, allowed_quotes=terms) == []
    bad = "The text model reacts to 'comparison' because 90 percent of reports have errors."
    problems = R.check_wording(bad, terms, max_chars=400, forbid_numbers=True, allowed_quotes=terms)
    assert any("number" in p for p in problems) and any("because" in p for p in problems)


def test_finding_name_checks():
    passages = ["Simple cyst in the left kidney."]
    assert R.check_finding_name("Simple cyst", passages) == []
    assert R.check_finding_name("simple renal cyst", passages)
    assert R.check_finding_name("left kidney", passages)
    assert R.check_finding_name("", passages)


# --- templates ------------------------------------------------------------------------------------------------

def test_templates_follow_b1_and_collapse_white_space():
    assert T.dictation("one", "There is one\nnodule") == \
        "The report says 'one'. Given 'There is one nodule', could 'none' have been meant?"
    assert T.hedging("Cannot exclude pneumonia.").endswith("Is it clear enough for the clinician to act on?")
    assert T.left_right("simple cyst", "left", "right") == \
        "The findings place simple cyst on the left, the impression on the right. Is the side consistent?"
    with pytest.raises(ValueError):
        T.dictation("no", "no change")


def test_every_question_template_ends_with_a_question_mark():
    q = [T.dictation("none", "x y"), T.impression_missing("x y"), T.impression_unsupported("x y"),
         T.hedging("x y"), T.recommendation("x y"), T.communication("x y"), T.left_right("x", "left", "right"),
         T.left_right_fallback("left", "right", "x y", "z w"), T.left_right_exam_fallback("left", "x y"),
         T.comparison_fallback("x y")]
    assert all(s.endswith("?") for s in q)


def test_templates_pass_their_own_wording_check():
    # a fallback must never be rejected by the checks that replace generated text with it
    lr = T.left_right_fallback("left", "right", SRC[0], SRC[1])
    assert R.check_wording(lr, SRC, max_chars=400, question=True, report=" ".join(SRC)) == []
    assert R.check_side_pairing(lr, "left", "right") == []
    terms = ["outside films requested", "comparison"]
    u1 = T.u1_fallback(terms, True, False)
    assert R.check_wording(u1, terms, max_chars=400, forbid_numbers=True, allowed_quotes=terms) == []
    comp = T.comparison_fallback("Prior films have been requested.")
    assert R.check_wording(comp, ["Prior films have been requested."], max_chars=300, question=True,
                           report="Prior films have been requested.") == []
