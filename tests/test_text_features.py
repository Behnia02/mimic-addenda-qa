"""Synthetic tests for the text features F2 to F5. No MIMIC data or text is used.

Header lines are written through ``h(label, body)`` so that no line of this file looks like report text
to the leak guard.
"""

import random

import pytest

from addenda import text_features as T
from addenda.sections import INPUT_SOURCES


def h(label: str, body: str = "") -> str:
    return f"{label}: {body}".rstrip()


FILL = "synthetic filler sentence without any special wording."
BLANK = "_" * 3          # the de-identification placeholder, built so that this file never contains it


def comparison(body: str) -> str:
    """Category of a report whose comparison section has this body."""
    features, _ = T.analyse_text("\n".join([h("COMPARISON", body), h("FINDINGS", FILL)]))
    return features["comparison_category"]


# --- F3: comparison category ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("Not available at this time.", "pending"),
        ("Prior study unavailable.", "pending"),
        ("Pending retrieval of outside films.", "pending"),
        ("An old exam will be requested.", "pending"),
        ("Not yet available", "pending"),
        ("to follow", "pending"),
        (f"Outside hospital CT dated {BLANK}.", "outside"),
        ("None.", "none"),
        ("No prior studies.", "none"),
        ("No previous imaging.", "none"),
        ("No comparison.", "none"),
        ("No relevant prior.", "none"),
        ("N/A", "none"),
        (f"CT chest dated {BLANK}.", "prior_referenced"),
        (f"Chest radiograph from {BLANK} and {BLANK}.", "prior_referenced"),
        ("", "empty_section"),
        ("   ", "empty_section"),
    ],
)
def test_comparison_categories(body, expected):
    assert comparison(body) == expected


def test_priority_pending_beats_outside_beats_none():
    assert comparison("Outside films not available.") == "pending"
    assert comparison("Outside film, none relevant.") == "outside"


def test_pending_pattern_survives_a_line_break():
    assert comparison("not\navailable") == "pending"


def test_no_comparison_section():
    features, _ = T.analyse_text(h("FINDINGS", FILL))
    assert features["comparison_category"] == "no_section"
    assert T.comparison_category(None) == "no_section"


def test_only_the_first_comparison_section_counts():
    text = "\n".join([h("COMPARISON", f"CT dated {BLANK}."), h("FINDINGS", FILL), h("COMPARISON", "not available")])
    features, _ = T.analyse_text(text)
    assert features["comparison_category"] == "prior_referenced"


def test_comparison_text_is_cut_at_300_characters():
    body = "x" * 310 + " not available"
    assert comparison(body) == "prior_referenced"          # the pending words are after the cut


def test_n_a_is_not_found_inside_a_word():
    assert comparison("Vacant cavity") == "prior_referenced"      # 'na' inside words is not 'N/A'


def test_comparison_categories_are_complete():
    assert set(T.COMPARISON_CATEGORIES) == {
        "pending", "outside", "none", "prior_referenced", "empty_section", "no_section"
    }


# --- F4: language families -----------------------------------------------------------------------

POSITIVE = {
    "recommendation": ["We recommend a follow-up CT.", "Further evaluation is advised.", "follow-up imaging in 3 months"],
    "preliminary_read": ["Preliminary read by the resident.", "wet read given", "A discrepancy was found."],
    "hedging": ["Possible small effusion.", "cannot be excluded", "Probably benign.", "may represent scar",
                "not excluded", "Uncertain significance.", "differential includes"],
    "technical_limitation": ["Limited by motion artifact.", "suboptimal inspiration", "non-diagnostic", "incomplete study",
                             "poor quality images", "poorly visualized"],
    "clinical_correlation": ["Clinical correlation is recommended.", "clinically correlate", "correlation with labs"],
    "communication": [f"Discussed with Dr. {BLANK}.", "The finding was communicated.", "was notified", "paged the team",
                      "by telephone", "spoke with the nurse", "findings relayed"],
}
NEGATIVE = {
    "recommendation": ["Recommended" + "x" * 0 and "No wording here.", "advice only"],
    "preliminary_read": ["The preliminarily noted", "residents"],
    "hedging": ["Impossible", "differentials"],
    "technical_limitation": ["Unlimited access", "the poor man"],
    "clinical_correlation": ["No correlation noted."],
    "communication": ["Impaged", "notifier"],
}


@pytest.mark.parametrize(
    ("family", "text"), [(family, text) for family, texts in POSITIVE.items() for text in texts]
)
def test_family_pattern_finds_its_wording(family, text):
    assert T.language_flags(text)[family] == 1


@pytest.mark.parametrize(
    ("family", "text"), [(family, text) for family, texts in NEGATIVE.items() for text in texts]
)
def test_family_pattern_ignores_similar_words(family, text):
    assert T.language_flags(text)[family] == 0


def test_flags_are_case_insensitive_and_one_per_family():
    flags = T.language_flags("POSSIBLE effusion. CLINICAL CORRELATION advised. ")
    assert flags["hedging"] == 1 and flags["clinical_correlation"] == 1
    assert set(flags) == set(T.LANGUAGE_FAMILIES) and len(T.LANGUAGE_FAMILIES) == 6


def test_count_of_families_is_the_sum_of_the_flags():
    features, _ = T.analyse_text(f"Possible nodule; recommend follow-up CT. Discussed with Dr. {BLANK}.")
    assert features["n_language_families"] == 3
    assert features["n_language_families"] == sum(features[f"lang_{name}"] for name in T.LANGUAGE_FAMILIES)


def test_no_negation_handling_by_design():
    assert T.language_flags("No evidence of possible fracture.")["hedging"] == 1


def test_phrase_split_by_a_line_break_is_missed_by_the_feature_and_measured_by_the_diagnostic():
    text = "The result was discussed\nwith the clinical team."
    features, diagnostics = T.analyse_text(text)
    assert features["lang_communication"] == 0
    assert diagnostics["normalised_extra_communication"] == 1
    assert sum(diagnostics[f"normalised_extra_{name}"] for name in T.LANGUAGE_FAMILIES) == 1


def test_follow_up_written_as_two_words_is_missed_by_the_pattern_and_measured_by_the_diagnostic():
    features, diagnostics = T.analyse_text("Please arrange follow up imaging.")
    assert features["lang_recommendation"] == 0
    assert diagnostics["normalised_extra_recommendation"] == 1


def test_diagnostic_is_zero_when_the_phrase_is_found_anyway():
    _, diagnostics = T.analyse_text("It was discussed with the team.")
    assert diagnostics["normalised_extra_communication"] == 0


def test_patterns_use_ascii_word_boundaries_like_the_eda_engine():
    assert T.language_flags("épossible")["hedging"] == 1     # a non-ASCII letter is not a word character


# --- F5: planned markers ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "An addendum will be issued when prior images arrive.",
        "The addendum may follow after pathology results.",
        "Once available, an addendum can be made.",
        "If needed, an addendum could be issued.",
        "We will await the result and issue an addendum.",
        "An addendum is pending.",
        "A comparison addendum would be issued.",
        "Reconstructions to follow as an addendum.",
        "Further images are needed. An addendum\nwill be dictated when the priors arrive.",     # wrapped sentence
        "Addenda will follow.",
    ],
)
def test_announcement_is_found(text):
    assert T.addendum_announced(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "No special wording at all.",
        "An addendum was issued.",                    # no future / conditional word
        "The addendum is attached.",
        "An addendum. It will be fine.",              # future wording is in another sentence
        "Findings will follow in the clinic. See addendum.",
    ],
)
def test_announcement_is_not_found(text):
    assert not T.addendum_announced(text)


def test_stem_is_a_word_prefix_not_a_substring():
    assert not T.addendum_announced("The prefixaddendum will be fine.")


@pytest.mark.parametrize(
    "text",
    [
        h("ADDENDUM AT ATTENDING REVIEW", "The nodule may represent scar."),
        h("addendum at attending review", "If symptoms persist, consider MRI."),
        "Findings unchanged.\n\n" + h("ADDENDUM AT ATTENDING\nREVIEW", "Could be benign."),
        h("ADDENDUM AT ATTENDING REVIEW", "Agree.") + " The lesion will be followed.",
    ],
)
def test_attending_review_header_is_not_an_announcement(text):
    assert not T.addendum_announced(text)


@pytest.mark.parametrize(
    "text",
    [
        h("ADDENDUM AT ATTENDING REVIEW", "Agree.") + " An addendum will follow when the priors arrive.",
        "An addendum will be issued when prior images arrive.\n\n" + h("ADDENDUM AT ATTENDING REVIEW", "Agree."),
        "The attending will issue an addendum.",
    ],
)
def test_real_announcement_next_to_an_attending_header_is_found(text):
    assert T.addendum_announced(text)


def test_attending_header_is_blanked_with_the_same_rule_as_the_cleaning():
    from addenda.text import find_addendum_cut_position

    text = h("ADDENDUM AT ATTENDING REVIEW", "May represent scar.")
    assert find_addendum_cut_position(text, rule="R1") is None
    assert find_addendum_cut_position(text, rule="R2") == 0
    assert not T.addendum_announced(text)


@pytest.mark.parametrize(
    "text",
    ["BI-RADS 0", "BIRADS: incomplete", "BI-RADS category 0.", "bi-rads assessment incomplete", "BI-RADS 0: need imaging"],
)
def test_birads0_found(text):
    assert T.birads0_or_incomplete(text)


@pytest.mark.parametrize(
    "text",
    ["BI-RADS 4", "BI-RADS 10", "BI-RADS 2 benign", "BI-RADS:\n0", "no relevant scoring", "BI-RADS" + " " * 30 + "0"],
)
def test_birads0_not_found(text):
    assert not T.birads0_or_incomplete(text)


@pytest.mark.parametrize(
    "text",
    [
        "We will attempt to obtain the prior films for comparison.",
        "We will request outside films for comparison.",
        "to retrieve the old study",
        "The department will attempt to find them.",
        "will request the outside films",
    ],
)
def test_prior_retrieval_found(text):
    assert T.prior_film_retrieval(text)


@pytest.mark.parametrize(
    "text",
    ["Prior films were obtained.", "Compared with the prior study.", "will be obtained today, no other statement"],
)
def test_prior_retrieval_not_found(text):
    assert not T.prior_film_retrieval(text)


def test_marker_flags_and_union():
    text = "\n".join([h("COMPARISON", "not available"), h("FINDINGS", FILL)])
    features, _ = T.analyse_text(text)
    assert features["marker_comparison_pending"] == 1 and features["marker_any"] == 1
    assert features["marker_announced"] == features["marker_birads0"] == features["marker_prior_retrieval"] == 0
    clean, _ = T.analyse_text(h("FINDINGS", FILL))
    assert clean["marker_any"] == 0


def test_marker_any_is_the_union_of_the_four_markers():
    rng = random.Random(3)
    parts = [
        "An addendum will be issued.",
        "BI-RADS 0.",
        "We will attempt to obtain the prior films.",
        "\n".join([h("COMPARISON", "pending"), h("FINDINGS", FILL)]),
    ]
    for _ in range(200):
        chosen = [p for p in parts if rng.random() < 0.3]
        features, _ = T.analyse_text("\n\n".join(chosen) if chosen else FILL)
        four = [features[k] for k in ("marker_announced", "marker_comparison_pending", "marker_birads0", "marker_prior_retrieval")]
        assert features["marker_any"] == int(any(four))


# --- the row of one report ---------------------------------------------------------------------------


def test_keys_match_the_declared_columns():
    features, diagnostics = T.analyse_text(FILL)
    assert list(features) == list(T.FEATURE_COLUMNS)
    assert list(diagnostics) == list(T.DIAGNOSTIC_COLUMNS)


def test_values_are_small_integers_or_closed_vocabularies_never_text():
    rng = random.Random(5)
    for _ in range(200):
        text = "\n".join(rng.choice([h("IMPRESSION", FILL), h("COMPARISON", "none"), FILL, "Possible nodule."])
                         for _ in range(rng.randint(0, 5)))
        features, diagnostics = T.analyse_text(text)
        for name, kind in T.FEATURE_COLUMNS.items():
            value = features[name]
            if kind == "int8":
                assert isinstance(value, int) and 0 <= value <= 6
            elif name == "section_input_source":
                assert value in INPUT_SOURCES
            else:
                assert value in T.COMPARISON_CATEGORIES
        assert all(v in (0, 1) for v in diagnostics.values())


def test_text_without_anything_gives_the_empty_row():
    features, diagnostics = T.analyse_text("")
    assert features["n_core_sections"] == 0 and features["weak_struct"] == 1
    assert features["impression_missing"] == 1 and features["section_input_source"] == "full"
    assert features["comparison_category"] == "no_section" and features["marker_any"] == 0
    assert not any(diagnostics.values())


def test_structure_features_follow_the_sections():
    text = "\n".join([h("INDICATION", FILL), h("TECHNIQUE", FILL), h("FINDINGS", FILL), h("IMPRESSION", FILL)])
    features, diagnostics = T.analyse_text(text)
    assert features["n_core_sections"] == 4 and features["weak_struct"] == 0
    assert features["impression_missing"] == 0 and features["section_input_source"] == "impression"
    assert diagnostics["has_any_header"] == 1


def test_provisional_flag_and_versions_are_set():
    assert T.PROVISIONAL is False
    assert T.TEXT_FEATURES_VERSION == "F2-F5-v2" and T.SECTIONS_VERSION