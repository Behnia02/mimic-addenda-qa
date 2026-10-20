"""Candidate outcome classifications for the radiology addenda thesis (decision record C7).

Implements the fixed type-A rule of C7 section 5.1:

- ``addendum_pathology_correlation`` = 1 if the linked addendum text matches the frozen
  pattern ("concordant" / "concordance" / "disconcordant", but NOT "discordant" / "discordance",
  see C7 record 5.1; or "patholog..." followed within 10 words by a result term).
- ``has_unplanned_addendum`` (c1) = 1 if the report has a linked addendum and that
  addendum is not flagged as type A.
- ``has_unannounced_unplanned_addendum`` (c3) = 1 if c1 = 1 and the original report has no
  planned marker (``marker_any`` of the text features F5: announcement, comparison pending,
  BI-RADS 0, prior-film retrieval; C7 section 5.1). Computed by ``scripts/10_c3_outcome.py``.

Status of these columns
-----------------------
Per the EDA change log (2026-10-11) ``has_addendum`` stays the reference outcome. The type-A
flag and c1 are *candidate classifications produced by a fixed rule*: they are not validated
until the manual audit, and a flagged pathology correlation is not shown to be irrelevant for
quality review.

Methodological constraints
--------------------------
- The rule is fixed (no data-dependent threshold), chosen on the training split and applied
  unchanged to train, validation and test.
- The addendum text is used only to derive the flag. It must never be stored, printed, logged
  or used as a model input; callers keep only the returned integer flags.
- Pure functions: no file access, no split assignment.

See:
    docs/decision_records/decision_record_C7_outcome_definition.md (section 5.1)
    docs/00_eda_change_log_post_handover.md (K1, K3)
"""

from __future__ import annotations

import re

import pandas as pd

OUTCOMES_VERSION = "C7-v1"
C3_OUTCOME_VERSION = "C7-c3-v1"

# Frozen pattern, C7 section 5.1 (case-insensitive).
PATHOLOGY_CORRELATION_PATTERN = (
    r"\b(?:dis)?concordan"
    r"|\bpatholog\w*\W+(?:\w+\W+){0,10}?(?:benign|malignan|carcinoma|result|biops)"
)
PATHOLOGY_CORRELATION_RE = re.compile(PATHOLOGY_CORRELATION_PATTERN, re.IGNORECASE)


def pathology_correlation(addendum_text: pd.Series) -> pd.Series:
    """Type-A flag (int8) for each linked addendum text; missing or empty text gives 0.

    The input text is not modified and not returned.
    """
    flags = [
        1 if isinstance(text, str) and PATHOLOGY_CORRELATION_RE.search(text) else 0
        for text in addendum_text
    ]
    return pd.Series(flags, index=addendum_text.index, dtype="int8")


def unplanned_addendum(has_addendum: pd.Series, type_a: pd.Series) -> pd.Series:
    """c1: 1 if the report has an addendum and that addendum is not type A, else 0."""
    result = has_addendum.astype("int8").eq(1) & type_a.astype("int8").eq(0)
    return result.astype("int8")


def unannounced_unplanned_addendum(has_unplanned_addendum: pd.Series, marker_any: pd.Series) -> pd.Series:
    result = has_unplanned_addendum.astype("int8").eq(1) & marker_any.astype("int8").eq(0)
    return result.astype("int8")