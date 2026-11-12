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

Every addendum gets one flag per rule (several can be 1) and one primary type (``primary_of``). Version v0.2
follows the rule check on a read sample of 148 addenda (2026-11-05): narrower rules for laterality, dictation,
correction and recommendation; comparisons count as ``prior_study``; documentation addenda are ``other``; an addendum
with content but no marker is ``added_finding``. Version v0.3 (same day, last change before the rules are frozen):
"compared" counts as a comparison only with a study named nearby, "interval change" only together with a prior study. The types in ``AFTER_SIGNING`` are triggered by information that did not exist when the report was
signed; their share of the positives bounds the recall of any report-based model (chapter 3 of the plan).

The addendum text is used only to derive the integer flags here; callers never store, print or log it.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from addenda.outcomes import PATHOLOGY_CORRELATION_RE

TYPES_VERSION = "WP0-types-v0.3"

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
WORD = re.compile(r"[A-Za-z]{2,}")


def _compile(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


SIDE_SWAP = _compile(r"\b(?:should|correct\w*|error|incorrect\w*|not|rather|instead|wrong|mistaken\w*)\b")
SIDE_EXPLICIT = _compile(r"\bwrong\s+side\b|\blaterality\b|\bside\s+(?:was|is)\s+(?:incorrect|wrong|reversed)\b")
DICTATION = _compile(
    r"\b(?:typo(?:graphical)?(?:\s+errors?)?|typos|(?:dictation|transcription|voice[\s-]recognition|"
    r"speech[\s-]recognition)(?:al)?\s+(?:errors?|mistakes?)|misdictat\w*|mis-?transcri\w*|misspell\w*|"
    r"(?:transcribed|dictated)\s+(?:incorrectly|in\s+error))\b")
CORRECTION = _compile(
    r"\b(?:should\s+(?:have\s+)?(?:read|state|say)|correction|corrected|incorrect(?:ly)?|erroneous(?:ly)?|"
    r"in\s+error|error\s+in|was\s+an\s+error|mistaken(?:ly)?|inadvertent(?:ly)?|misstated|retract\w*|"
    r"disregard|chang(?:e|ed|es)\s+(?:to\s+)?(?:the\s+)?impression|revised\s+impression|"
    r"amended?\s+(?:to|impression|report)|not\s+as\s+(?:previously\s+)?(?:stated|reported|described))\b")
PRIOR_REFERENCE = _compile(
    r"\b(?:prior|previous|outside|old|earlier|recent)\s+(?:\w+\s+){0,3}?(?:stud(?:y|ies)|exam(?:ination)?s?|"
    r"films?|images?|imaging|scans?|ct|cta|mri?|mra|radiographs?|x-?rays?|ultrasounds?|pet(?:-ct)?|"
    r"mammograms?)\b")
STUDY_WORD = (r"(?:prior|previous|outside|old|earlier|recent|stud(?:y|ies)|exam(?:ination)?s?|films?|images?|"
              r"imaging|scans?|ct|cta|mri?|mra|radiographs?|x-?rays?|ultrasounds?|pet(?:-ct)?|mammograms?)")
COMPARISON = _compile(
    r"\bcomparison\b"
    rf"|\bcompar(?:e|ed|ing)\s+(?:\w+\s+){{0,3}}?(?:to|with)\s+(?:\w+\s+){{0,3}}?{STUDY_WORD}\b"
    r"|\bsince\s+(?:the\s+)?(?:prior|previous|last|outside)\b")
STILL_PENDING = _compile(
    r"\bnot\s+(?:yet\s+)?(?:available|received|obtained)\b|\battempt\w*\s+(?:is\s+being\s+made\s+)?to\s+obtain\b|"
    r"\b(?:being|will\s+be)\s+(?:obtained|requested|retrieved)\b|\bpending\b")
CLINICAL_INFO = _compile(
    r"\b(?:additional|further|new|subsequent(?:ly)?|updated)\s+(?:clinical\s+)?(?:history|information|"
    r"clinical\s+information)\b|\b(?:clinical\s+)?(?:history|information)\s+(?:was\s+|has\s+been\s+)?"
    r"(?:provided|obtained|received|clarified)\b|\blab(?:oratory)?\s+(?:results?|values?)\b"
    r"|\bper\s+(?:the\s+)?(?:referring|ordering|clinical)\s+(?:team|physician|provider|clinician)\b")
ADDED_MARKER = _compile(
    r"\b(?:additionally|in\s+addition|also\s+(?:noted|seen|present|demonstrated|identified)|"
    r"not\s+(?:previously\s+)?(?:mentioned|described|reported|commented|included)|omitted|"
    r"on\s+(?:further|second|re-?)\s*review|upon\s+(?:further\s+)?re-?review|re-?review(?:ed|ing)?|"
    r"in\s+retrospect|retrospectively|incidental(?:ly)?)\b")
COMMUNICATION = _compile(
    r"\b(?:discussed|communicated|telephoned|phoned|paged|notified|informed|conveyed|relayed|spoke|spoken|"
    r"d/w|contacted|e-?mailed|faxed)\b|\bcalled\s+(?:to|the|dr|doctor)\b|\breviewed\s+with\b|"
    r"\b(?:by|via)\s+(?:tele)?phone\b|\bleft\s+(?:a\s+)?(?:voice\s*)?(?:mail|message)\b|"
    r"\bletter\s+(?:was\s+|will\s+be\s+)?(?:sent|mailed)\b|\bmade\s+aware\b")
RECOMMENDATION = _compile(
    r"\b(?:recommend\w*|follow[\s-]?up|suggest\w*|advis\w*|could\s+be\s+(?:obtained|performed)|"
    r"consider(?:ation)?|may\s+be\s+helpful)\b")
DOCUMENTATION = _compile(
    r"\bpersonally\s+(?:supervised|reviewed|performed)\b|\bi\s+(?:have\s+)?reviewed\s+(?:the\s+)?"
    r"(?:images|study|findings|report)\b|\bagree\s+with\s+(?:the\s+)?(?:above|findings|report|interpretation|"
    r"resident|fellow)\b|\battending\s+(?:review|addendum|physician|radiologist)\b|\bsedation\b|"
    r"\bradiopharmaceutical\b|\bdose\s+(?:was\s+)?(?:administered|received|given)\b|"
    r"\bprocedure\s+(?:was\s+)?performed\s+by\b|\btechnique\s*:|\bdashboard\b|\btracking\s+system\b|"
    r"\bsee\s+(?:the\s+)?careweb\b|\bcareweb\s+notes\b|\bno\s+(?:significant\s+)?change\b|"
    r"\btable\s+(?:has\s+been\s+|was\s+)?updated\b|\bbilling\b")


def sentences(text: str) -> list:
    return [s for s in SENTENCE_SPLIT.split(text) if s.strip()]


def laterality(text: str) -> bool:
    if SIDE_EXPLICIT.search(text):
        return True
    for s in sentences(text):
        low = s.lower()
        if re.search(r"\bleft\b", low) and re.search(r"\bright\b", low) and SIDE_SWAP.search(s):
            return True
    return False


def prior_study(text: str) -> bool:
    if COMPARISON.search(text):
        return True
    return bool(PRIOR_REFERENCE.search(text)) and not STILL_PENDING.search(text)


def documentation(text: str) -> bool:
    if DOCUMENTATION.search(text):
        return True
    return bool(PRIOR_REFERENCE.search(text)) and bool(STILL_PENDING.search(text)) and not COMPARISON.search(text)


def recommendation_leads(text: str) -> bool:
    parts = sentences(text)
    return bool(parts) and bool(RECOMMENDATION.search(parts[0]))


RULES = {
    "pathology": PATHOLOGY_CORRELATION_RE.search,
    "laterality": laterality,
    "dictation": DICTATION.search,
    "clinical_info": CLINICAL_INFO.search,
    "correction": CORRECTION.search,
    "prior_study": prior_study,
    "added_finding": ADDED_MARKER.search,
    "communication": COMMUNICATION.search,
    "recommendation": RECOMMENDATION.search,
    "documentation": documentation,
}

PRIORITY = tuple(RULES)
TYPES = ("pathology", "laterality", "dictation", "clinical_info", "correction", "prior_study", "added_finding",
         "communication", "recommendation", "other")
AFTER_SIGNING = ("pathology", "prior_study", "clinical_info")
MIN_WORDS_FOR_CONTENT = 4


def flags_of(text) -> dict:
    """One 0/1 flag per rule of ``PRIORITY`` for one addendum text (or several texts joined)."""
    text = text if isinstance(text, str) else ""
    return {t: int(bool(RULES[t](text))) for t in PRIORITY}


def primary_of(flags: dict, text=None) -> str:
    """Primary type: the first matching rule in ``PRIORITY``; a recommendation only if it leads the addendum;
    documentation (attending agreement, procedure, technique, tracking, no change) is ``other``; an addendum with
    content but no marker is ``added_finding`` (reading guideline, clarifications of 2026-11-04)."""
    text = text if isinstance(text, str) else ""
    for t in PRIORITY:
        if not flags[t]:
            continue
        if t == "recommendation" and not recommendation_leads(text):
            continue
        return "other" if t == "documentation" else t
    return "added_finding" if len(WORD.findall(text)) >= MIN_WORDS_FOR_CONTENT else "other"


def type_frame(texts: pd.Series) -> pd.DataFrame:
    """Flags (int8) and the primary type for every text of ``texts`` (index kept); the text is not returned."""
    values = [t if isinstance(t, str) else "" for t in texts]
    rows = [flags_of(t) for t in values]
    out = pd.DataFrame(rows, index=texts.index, columns=list(PRIORITY)).astype("int8")
    out["primary_type"] = [primary_of(r, t) for r, t in zip(rows, values)]
    return out


def rules_fingerprint() -> str:
    import hashlib
    from pathlib import Path

    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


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
