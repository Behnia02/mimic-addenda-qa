"""Quote checks of guardrails-v2 (a leading section label is ignored only when the quote fails without it) and
guardrails-v3 (a run of underscores matches a run of any length).
Made-up report texts; headers built at run time (leak guard)."""
from _models_synthetic import COLON
from addenda.demo import gates as G
from addenda.demo import guardrails as R
from addenda.demo import prompts as P

HEAD_F, HEAD_I, HEAD_C = "FINDINGS" + COLON, "IMPRESSION" + COLON, "COMPARISON" + COLON
REPORT = (f"{HEAD_C} None.\n\n{HEAD_F} There is a small left pleural effusion. The heart is normal.\n\n"
          f"{HEAD_I} Small left pleural effusion.")


def findings_span():
    return G.section_spans(REPORT)["findings"]


def test_label_in_front_of_a_quote_is_accepted_and_the_stored_quote_has_no_label():
    check = R.verify_quote(REPORT, f"{HEAD_F} There is a small left pleural effusion.", within=findings_span())
    assert check.ok and check.exact == "There is a small left pleural effusion."


def test_label_does_not_rescue_a_quote_from_another_section():
    check = R.verify_quote(REPORT, f"{HEAD_I} Small left pleural effusion.", within=findings_span())
    assert not check.ok and check.reason == "wrong_section"


def test_label_does_not_rescue_invented_words():
    check = R.verify_quote(REPORT, f"{HEAD_F} There is a large right effusion.", within=findings_span())
    assert not check.ok and check.reason == "not_found"


def test_label_with_a_too_short_rest_stays_refused():
    check = R.verify_quote(REPORT, f"{HEAD_C} None.", within=G.section_spans(REPORT)["comparison"])
    assert not check.ok


def test_plain_quotes_behave_as_before():
    assert R.verify_quote(REPORT, "small left pleural effusion", within=findings_span()).ok
    assert R.verify_quote(REPORT, "effusion", within=findings_span()).reason == "too_short"


def test_prompts_are_versioned_and_hashed():
    versions = P.prompt_versions()
    assert versions["version"] == "prompts-v2-hybrid"
    assert set(P.ITEM_INSTRUCTIONS) == {"dictation", "impression_findings", "hedging", "recommendation",
                                        "communication"}
    assert all(len(h) == 12 for k, h in versions.items() if k != "version")


DEID3, DEID5 = "_" * 3, "_" * 5          # de-id placeholders built at run time (leak guard)
ANON = f"{HEAD_C} Chest radiograph {DEID3}.\n\n{HEAD_F} Small effusion.\n\n{HEAD_I} Small effusion."


def test_underscores_match_any_length_and_the_stored_quote_is_exact():
    within = G.section_spans(ANON)["comparison"]
    check = R.verify_quote(ANON, f"Chest radiograph {DEID5}", within=within, min_words=1)
    assert check.ok and check.exact == f"Chest radiograph {DEID3}"


def test_underscores_do_not_match_other_characters():
    within = G.section_spans(ANON)["comparison"]
    assert not R.verify_quote(ANON, "Chest radiograph 2019", within=within, min_words=1).ok
