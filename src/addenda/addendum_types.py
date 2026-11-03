"""WP0 of the improvement plan v2: rule-based types of the linked addenda, and which types the review queue misses.

Draft scheme (to be agreed in the team and checked on a read sample before any number is used):

- ``pathology``     radiology-pathology correlation (the frozen type-A rule of C7 section 5.1)
- ``laterality``    left / right correction
- ``dictation``     typing, dictation or transcription error
- ``correction``    other correction of the signed report
- ``prior_study``   comparison with a prior or outside study that became available after signing
- ``clinical_info`` clinical or laboratory information that arrived after signing
- ``added_finding`` a finding added on re-review or not mentioned before
- ``recommendation`` a recommendation or follow-up added
- ``communication`` the result was communicated to a clinician
- ``other``         none of the above

Every addendum gets one flag per type (several can be 1) and one primary type, the first matching type in
``PRIORITY``. The types in ``AFTER_SIGNING`` are triggered by information that did not exist when the report was
signed; their share of the positives bounds the recall of any report-based model (chapter 3 of the plan).

The addendum text is used only to derive the integer flags here; callers never store, print or log it.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from addenda.outcomes import PATHOLOGY_CORRELATION_RE

TYPES_VERSION = "WP0-types-v0.1"

SIDE = r"\b(?:left|right|lt|rt)\b"
CORRECTION_WORD = (r"\b(?:should\s+(?:have\s+)?(?:read|state|say|be)|correct(?:ion|ed|ly)?|incorrect(?:ly)?|"
                   r"erroneous(?:ly)?|in\s+error|error|mistaken(?:ly)?|inadvertent(?:ly)?|misstated|"
                   r"misdictated|replace[sd]?|instead\s+of|rather\s+than|disregard|retract\w*|amend\w*)\b")

RULES = {
    "pathology": PATHOLOGY_CORRELATION_RE,
    "laterality": re.compile(
        rf"(?:{CORRECTION_WORD}[^.\n]{{0,80}}{SIDE}|{SIDE}[^.\n]{{0,80}}{CORRECTION_WORD}|"
        r"\bwrong\s+side\b|\blaterality\b)", re.IGNORECASE),
    "dictation": re.compile(
        r"\b(?:typo\w*|typographical|dictation(?:al)?|transcription(?:al)?|transcribed|voice\s+recognition|"
        r"speech\s+recognition|misspell\w*|spelling|grammatical|misdictat\w*)\b", re.IGNORECASE),
    "correction": re.compile(CORRECTION_WORD, re.IGNORECASE),
    "prior_study": re.compile(
        r"\b(?:prior|previous|old|outside|comparison|earlier)\s+(?:\w+\s+){0,3}?"
        r"(?:stud(?:y|ies)|exam(?:ination)?s?|films?|images?|imaging|ct|mri?|radiographs?|ultrasound)\b"
        r"[^.\n]{0,80}\b(?:now\s+)?(?:available|obtained|received|retrieved|reviewed|uploaded|provided|compared)\b"
        r"|\b(?:compar\w+|in\s+comparison)\s+(?:with|to)\s+(?:the\s+)?(?:outside|prior|previous|recent)\b"
        r"|\bupon\s+(?:review|comparison)\s+(?:of|with)\s+(?:the\s+)?(?:outside|prior|previous)\b", re.IGNORECASE),
    "clinical_info": re.compile(
        r"\b(?:additional|further|new|subsequent(?:ly)?|updated)\s+(?:clinical\s+)?(?:history|information|"
        r"clinical\s+information)\b|\b(?:clinical\s+)?(?:history|information)\s+(?:was\s+|has\s+been\s+)?"
        r"(?:provided|obtained|received|clarified)\b|\blab(?:oratory)?\s+(?:results?|values?)\b"
        r"|\bper\s+(?:the\s+)?(?:referring|ordering|clinical)\s+(?:team|physician|provider|clinician)\b",
        re.IGNORECASE),
    "added_finding": re.compile(
        r"\b(?:additionally|in\s+addition|also\s+(?:noted|seen|present|demonstrated|identified)|"
        r"not\s+(?:previously\s+)?(?:mentioned|described|reported|commented|included)|omitted|"
        r"on\s+(?:further|second|re-?)\s*review|upon\s+(?:further\s+)?re-?review|re-?review(?:ed|ing)?|"
        r"in\s+retrospect|retrospectively|incidental(?:ly)?)\b", re.IGNORECASE),
    "recommendation": re.compile(
        r"\b(?:recommend\w*|follow[\s-]?up|suggest\w*|advis\w*|could\s+be\s+(?:obtained|performed)|"
        r"consider(?:ation)?)\b", re.IGNORECASE),
    "communication": re.compile(
        r"\b(?:discussed|communicated|telephoned|phoned|paged|notified|informed|conveyed|called|relayed|"
        r"spoke|spoken|d/w|reviewed\s+with)\b|\bby\s+(?:tele)?phone\b|\bvia\s+(?:tele)?phone\b", re.IGNORECASE),
}

PRIORITY = ("pathology", "laterality", "dictation", "correction", "prior_study", "clinical_info",
            "added_finding", "recommendation", "communication")
TYPES = PRIORITY + ("other",)
AFTER_SIGNING = ("pathology", "prior_study", "clinical_info")


def flags_of(text) -> dict:
    """One 0/1 flag per type of ``PRIORITY`` for one addendum text (or several texts joined)."""
    text = text if isinstance(text, str) else ""
    return {t: int(bool(RULES[t].search(text))) for t in PRIORITY}


def primary_of(flags: dict) -> str:
    for t in PRIORITY:
        if flags[t]:
            return t
    return "other"


def type_frame(texts: pd.Series) -> pd.DataFrame:
    """Flags (int8) and the primary type for every text of ``texts`` (index kept); the text is not returned."""
    rows = [flags_of(t) for t in texts]
    out = pd.DataFrame(rows, index=texts.index, columns=list(PRIORITY)).astype("int8")
    out["primary_type"] = [primary_of(r) for r in rows]
    return out


def queue_weights(score, folds, capacity: float, seed: int) -> np.ndarray:
    """Share of each report inside the review queue at ``capacity`` (0, 1 or the fraction of the last report).

    Same definition as ``addenda.models.metrics``: per fold, ranked by score with ties broken by a key drawn with
    seed + fold, queue length capacity x reports of the fold.
    """
    from addenda.models.metrics import rank_order

    score, folds = np.asarray(score, dtype=np.float64), np.asarray(folds)
    weights = np.zeros(len(score))
    for f in np.unique(folds):
        idx = np.flatnonzero(folds == f)
        order = rank_order(score[idx], seed + int(f))
        k = capacity * len(idx)
        position = np.empty(len(idx))
        position[order] = np.arange(len(idx))
        weights[idx] = np.clip(k - position, 0.0, 1.0)
    return weights
