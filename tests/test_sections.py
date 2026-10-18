"""Synthetic tests for the section extraction (decision C3). No MIMIC data or text is used.

Header labels are written through the helper ``h(label, body)`` so that no line of this file looks like
report text to the leak guard.
"""

import random
import re

import pytest

from addenda import sections as S


def h(label: str, body: str = "") -> str:
    """A header line: the label, a colon and the body."""
    return f"{label}: {body}".rstrip()


FILL = "synthetic filler sentence without any label."


# --- header detection ---------------------------------------------------------------------------


def test_header_needs_upper_case_label_at_line_start_with_colon():
    text = "\n".join([h("FINDINGS", FILL), h("Impression", FILL), "the impression: " + FILL, "MILD " + FILL])
    assert [x.label for x in S.find_headers(text)] == ["FINDINGS"]


def test_hard_wrapped_ordinary_word_at_line_start_is_not_a_header():
    # a sentence wrapped so that a lower-case word with a colon starts a line
    text = "The study shows a small finding in the right lung, see the\nfollowing: " + FILL
    assert S.find_headers(text) == []


def test_leading_blanks_are_allowed_and_part_of_the_header_line():
    text = "preamble\n  \t" + h("TECHNIQUE", FILL)
    (header,) = S.find_headers(text)
    assert header.label == "TECHNIQUE"
    assert text[header.start:header.end] == "  \t" + header.label + ":"
    assert header.start == len("preamble\n")


def test_label_may_contain_spaces_slash_ampersand_parentheses_hyphen():
    for label in ["CLINICAL HISTORY", "HISTORY/INDICATION", "A & B", "RECOMMENDATION(S)", "BI-RADS"]:
        assert [x.label for x in S.find_headers(h(label, FILL))] == [label]


def test_label_longer_than_41_characters_is_not_a_header():
    ok = "A" + "B" * 40
    too_long = "A" + "B" * 41
    assert [x.label for x in S.find_headers(h(ok, FILL))] == [ok]
    assert S.find_headers(h(too_long, FILL)) == []


def test_single_character_label_and_digits_are_not_headers():
    assert S.find_headers(h("A", FILL)) == []
    assert S.find_headers(h("CT2", FILL)) == []
    assert S.find_headers(h("2D", FILL)) == []


def test_blanks_before_the_colon_are_allowed():
    assert [x.label for x in S.find_headers("FINDINGS \t: " + FILL)] == ["FINDINGS"]


def test_internal_white_space_of_a_label_is_normalised():
    text = h("CLINICAL    HISTORY", FILL)
    (header,) = S.find_headers(text)
    assert header.label == "CLINICAL HISTORY" and header.section == "indication_history"


def test_header_is_not_found_in_the_middle_of_a_line():
    assert S.find_headers("see " + h("FINDINGS", FILL)) == []


def test_non_string_input_is_rejected():
    for bad in [None, 3, b"bytes"]:
        with pytest.raises(TypeError):
            S.find_headers(bad)


# --- the label list -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("section", "label"),
    [(section, label) for section, labels in S.CANONICAL_SECTIONS.items() for label in labels],
)
def test_every_listed_label_maps_to_its_section(section, label):
    (header,) = S.find_headers(h(label, FILL))
    assert header.section == section
    assert S.canonical_section(label) == section


def test_unlisted_labels_have_no_section():
    for label in ["PROCEDURE", "DOSE", "FINAL IMPRESSION", "IMPRESSION OF", "LUNGS", "COMPARISON STUDY"]:
        (header,) = S.find_headers(h(label, FILL))
        assert header.section is None


def test_decision_c3_table_is_complete():
    assert set(S.CANONICAL_SECTIONS) == {
        "impression", "findings", "indication_history", "comparison",
        "technique", "examination", "notification", "recommendation",
    }
    assert set(S.CORE_SECTIONS) == {"impression", "findings", "indication_history", "comparison", "technique"}
    assert set(S.CORE_SECTIONS) <= set(S.CANONICAL_SECTIONS)


def test_labels_are_unique_across_sections():
    labels = [label for labels in S.CANONICAL_SECTIONS.values() for label in labels]
    assert len(labels) == len(set(labels))


# --- sections, spans and coverage ---------------------------------------------------------------


def test_section_runs_to_the_next_header_mapped_or_not():
    text = "\n".join([h("INDICATION", "cough"), h("LUNGS", "clear"), h("IMPRESSION", "normal")])
    got = S.extract_sections(text)
    assert got == {"indication_history": "cough", "impression": "normal"}   # LUNGS is a boundary, not a section


def test_last_section_runs_to_the_end_of_the_text():
    text = h("FINDINGS", "a") + "\n\nmore text\n"
    assert S.extract_sections(text) == {"findings": "a\n\nmore text"}


def test_preamble_belongs_to_no_section():
    text = "preamble words\n" + h("FINDINGS", "a")
    assert S.extract_sections(text) == {"findings": "a"}


def test_text_without_headers_has_no_sections():
    assert S.extract_sections(FILL) == {} and S.sections_present(FILL) == set()


def test_headers_and_bodies_cover_the_text_without_overlap():
    rng = random.Random(7)
    labels = ["FINDINGS", "IMPRESSION", "COMPARISON", "LUNGS", "TECHNIQUE", "DOSE", "HISTORY"]
    for _ in range(300):
        pieces = []
        for _ in range(rng.randint(0, 8)):
            kind = rng.random()
            if kind < 0.5:
                pieces.append(" " * rng.randint(0, 2) + h(rng.choice(labels), FILL * rng.randint(0, 2)))
            elif kind < 0.7:
                pieces.append(FILL)
            elif kind < 0.85:
                pieces.append("")
            else:
                pieces.append(rng.choice(labels).lower() + ": " + FILL)
        text = "\n".join(pieces) + rng.choice(["", "\n", "\n\n"])
        sections = S.split_sections(text)
        position = sections[0].header.start if sections else len(text)   # everything before = preamble
        rebuilt = text[:position]
        for index, section in enumerate(sections):
            assert section.header.start == position
            rebuilt += text[section.header.start:section.header.end] + section.body
            position = section.header.end + len(section.body)
            if index + 1 < len(sections):
                assert position == sections[index + 1].header.start
        assert rebuilt == text and position == len(text)


def test_several_headers_of_one_section_are_joined_in_reading_order():
    text = "\n".join([h("IMPRESSION", "first"), h("DOSE", "x"), h("IMPRESSION", "second")])
    assert S.extract_sections(text)["impression"] == "first\nsecond"


def test_empty_section_is_present_but_has_no_text():
    text = "\n".join([h("IMPRESSION"), h("DOSE", "x")])
    assert S.extract_sections(text) == {"impression": ""}
    assert S.sections_present(text) == {"impression"}


def test_empty_header_followed_by_filled_header_of_the_same_section_keeps_the_text():
    text = "\n".join([h("FINDINGS"), h("DOSE", "x"), h("FINDINGS", "later")])
    assert S.extract_sections(text)["findings"] == "later"


# --- F2: core sections and weak structure ---------------------------------------------------------


def test_core_section_count_counts_distinct_core_sections_once():
    text = "\n".join([h("IMPRESSION", "a"), h("IMPRESSIONS", "b"), h("FINDINGS", "c"), h("EXAM", "d"), h("NOTIFICATION", "e")])
    assert S.count_core_sections(text) == 2          # impression + findings; exam / notification are not core


@pytest.mark.parametrize("n_core", range(0, 6))
def test_core_count_from_zero_to_five(n_core):
    labels = ["IMPRESSION", "FINDINGS", "INDICATION", "COMPARISON", "TECHNIQUE"][:n_core]
    text = "\n".join(h(label, FILL) for label in labels) or FILL
    assert S.count_core_sections(text) == n_core
    assert S.is_weakly_structured(n_core) == (n_core <= 1)


def test_empty_core_section_still_counts_as_present():
    assert S.count_core_sections("\n".join([h("IMPRESSION"), h("FINDINGS", "x")])) == 2


def test_old_single_header_template_is_weakly_structured():
    text = h("REASON FOR EXAMINATION", FILL) + "\n\n" + FILL.upper()
    assert S.count_core_sections(text) == 1 and S.is_weakly_structured(1)


# --- F3: comparison section text ------------------------------------------------------------------


def test_comparison_text_is_the_first_section_cut_at_300_characters_and_stripped():
    long_body = "x" * 400
    text = "\n".join([h("COMPARISON", "  " + long_body + "  "), h("COMPARISON", "second")])
    # after the colon: 1 blank from the helper + 2 blanks of the body = 3 blanks, then 400 characters;
    # the first 300 characters are 3 blanks and 297 'x', and strip() removes the blanks
    assert S.comparison_section_text(text) == "x" * 297


def test_comparison_text_none_without_header_and_empty_string_when_empty():
    assert S.comparison_section_text(h("FINDINGS", FILL)) is None
    assert S.comparison_section_text("\n".join([h("COMPARISONS"), h("FINDINGS", "x")])) == ""


def test_comparison_section_stops_at_any_header():
    text = "\n".join([h("COMPARISON", "prior study"), h("LUNGS", "ignored")])
    assert S.comparison_section_text(text) == "prior study"


# --- text input with fallback ---------------------------------------------------------------------


def test_input_prefers_impression_then_findings_then_full_text():
    both = "\n".join([h("FINDINGS", "f"), h("IMPRESSION", "i")])
    assert S.section_input(both) == ("i", "impression")
    only_findings = "\n".join([h("INDICATION", "n"), h("FINDINGS", "f")])
    assert S.section_input(only_findings) == ("f", "findings")
    neither = "\n".join([h("INDICATION", "n"), FILL])
    assert S.section_input(neither) == (neither, "full")


def test_empty_impression_falls_back_to_findings():
    text = "\n".join([h("FINDINGS", "f"), h("IMPRESSION"), h("DOSE", "x")])
    assert S.section_input(text) == ("f", "findings")


def test_full_text_fallback_returns_the_text_unchanged():
    text = "  " + FILL + "  \n"
    assert S.section_input(text) == (text, "full")


# --- the profile used by the script is consistent with the single functions ------------------------


def random_report(rng: random.Random) -> str:
    labels = ["FINDINGS", "IMPRESSION", "COMPARISON", "LUNGS", "TECHNIQUE", "DOSE", "HISTORY", "NOTIFICATION"]
    pieces = []
    for _ in range(rng.randint(0, 9)):
        roll = rng.random()
        if roll < 0.55:
            pieces.append(h(rng.choice(labels), rng.choice(["", FILL, FILL * 3])))
        elif roll < 0.8:
            pieces.append(rng.choice(["", FILL, FILL * 2]))
        else:
            pieces.append(rng.choice(labels).title() + ": " + FILL)
    return "\n".join(pieces)


def test_profile_agrees_with_the_individual_functions():
    rng = random.Random(11)
    for _ in range(500):
        text = random_report(rng)
        profile = S.profile_sections(text)
        n_core = S.count_core_sections(text)
        assert profile.n_headers == len(S.find_headers(text))
        assert profile.present == frozenset(S.sections_present(text))
        assert profile.n_core_sections == n_core
        assert profile.weak_struct == S.is_weakly_structured(n_core)
        assert profile.impression_missing == ("impression" not in S.sections_present(text))
        assert profile.input_source == S.section_input(text)[1]
        assert profile.comparison_text == S.comparison_section_text(text)


def test_profile_diagnostics():
    empty_impression = "\n".join([h("IMPRESSION"), h("DOSE", "x")])
    assert S.profile_sections(empty_impression).impression_empty
    cut_by_subheading = "\n".join([h("IMPRESSION", "part one"), h("LUNGS", "part two")])
    assert S.profile_sections(cut_by_subheading).impression_stops_at_other_header
    ends_at_known_header = "\n".join([h("IMPRESSION", "x"), h("RECOMMENDATION", "y")])
    assert not S.profile_sections(ends_at_known_header).impression_stops_at_other_header
    repeated = "\n".join([h("FINDINGS", "a"), h("DOSE", "x"), h("FINDINGS", "b")])
    assert S.profile_sections(repeated).repeated_sections == 1
    assert S.profile_sections(FILL).n_headers == 0


# --- equivalence with the EDA implementation (independent re-implementation of 6.4b and 6.5) --------

EDA_SECTIONS = {
    "impression": r"IMPRESSIONS?|CONCLUSION",
    "findings": r"FINDINGS?",
    "indication_history": r"INDICATION|CLINICAL INDICATION|HISTORY|CLINICAL HISTORY|CLINICAL INFORMATION|REASON FOR EXAM(?:INATION)?",
    "comparison": r"COMPARISONS?",
    "technique": r"TECHNIQUE",
    "examination": r"EXAMINATION|EXAM|STUDY",
    "notification": r"NOTIFICATION",
    "recommendation": r"RECOMMENDATIONS?|RECOMMENDATION\(S\)",
}
EDA_HDR_RE = re.compile(r"(?m)^[ \t]*([A-Z][A-Z /&()\-]{1,40}?)[ \t]*:")
EDA_COMP_HDR_RE = re.compile(r"(?m)^[ \t]*COMPARISONS?[ \t]*:")


def eda_presence(text):
    return {
        name for name, labels in EDA_SECTIONS.items()
        if re.search(r"(?m)^[ \t]*(?:" + labels + r")[ \t]*:", text)
    }


def eda_comparison_text(text):
    found = EDA_COMP_HDR_RE.search(text)
    if not found:
        return None
    following = EDA_HDR_RE.search(text, found.end())
    return text[found.end(): following.start() if following else len(text)][:300].strip()


def test_presence_and_comparison_text_equal_the_eda_implementation_on_random_reports():
    rng = random.Random(2026)
    for _ in range(3000):
        text = random_report(rng)
        assert S.sections_present(text) == eda_presence(text)
        assert S.comparison_section_text(text) == eda_comparison_text(text)


def test_only_difference_to_the_eda_is_white_space_normalisation_of_labels():
    text = h("CLINICAL  HISTORY", FILL)             # two blanks inside the label
    assert S.sections_present(text) == {"indication_history"}
    assert eda_presence(text) == set()
