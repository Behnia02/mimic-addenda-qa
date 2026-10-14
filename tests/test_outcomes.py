"""Synthetic tests for addenda.outcomes (decision record C7, type-A rule).

All texts are invented. No real MIMIC text is used.
"""

import pandas as pd
import pytest

from addenda.outcomes import pathology_correlation, unplanned_addendum


def flag(text):
    return int(pathology_correlation(pd.Series([text])).iloc[0])


@pytest.mark.parametrize(
    "text",
    [
        "Synthetic note: imaging and the result are concordant.",
        "Synthetic note: disconcordant with the imaging.",
        "Synthetic note: Concordance confirmed.",
        "Synthetic note: pathology shows a benign lesion.",
        "Synthetic note: Pathology: malignant.",
        "Synthetic note: the pathology of the sampled area was a carcinoma.",
        "Synthetic note: pathologic findings, biopsy result available.",
    ],
)
def test_type_a_texts_are_flagged(text):
    assert flag(text) == 1


@pytest.mark.parametrize(
    "text",
    [
        "Synthetic note: corrected laterality in the impression.",
        "Synthetic note: biopsy performed without complication.",
        "Synthetic note: result communicated to the ordering clinician.",
        "Synthetic note: comparison with outside images was made.",
        "Synthetic note: additional measurements were added.",
        "",
    ],
)
def test_other_texts_are_not_flagged(text):
    assert flag(text) == 0


def test_frozen_pattern_does_not_match_discordant_or_discordance():
    """Known limitation of the frozen C7 pattern (finding for the team, not changed here).

    ``(?:dis)?concordan`` matches "concordant" and "disconcordant" but not "discordant" /
    "discordance". The C7 record describes the rule as covering discordance, so the written
    description and the regex disagree. Changing the pattern would change the frozen
    check number (3,695 on train) and needs a team decision (rule revision).
    """
    assert flag("Synthetic note: discordant with the imaging.") == 0
    assert flag("Synthetic note: discordance noted.") == 0


def test_missing_text_gives_zero():
    out = pathology_correlation(pd.Series([None, pd.NA, float("nan")], dtype="object"))
    assert out.tolist() == [0, 0, 0]


def test_ten_word_window_boundary():
    inside = "pathology " + " ".join(["w"] * 10) + " result"
    outside = "pathology " + " ".join(["w"] * 11) + " result"
    assert flag(inside) == 1
    assert flag(outside) == 0


def test_output_is_int8_and_keeps_index():
    values = pd.Series(["concordant", "other"], index=[7, 9])
    out = pathology_correlation(values)
    assert out.dtype == "int8"
    assert out.index.equals(values.index)


def test_input_text_is_not_modified():
    values = pd.Series(["Synthetic concordant note"])
    before = values.copy()
    pathology_correlation(values)
    assert values.equals(before)


def test_unplanned_addendum_definition():
    has_addendum = pd.Series([0, 1, 1, 0], dtype="int8")
    type_a = pd.Series([0, 0, 1, 1], dtype="int8")
    out = unplanned_addendum(has_addendum, type_a)
    assert out.tolist() == [0, 1, 0, 0]
    assert out.dtype == "int8"
    assert (out <= has_addendum).all()