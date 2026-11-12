"""Laterality conflicts between the exam and the report text (data check for work package WP8; nothing is a model input).

Why: laterality (left / right) errors are a known, frequent correction type in radiology reports (Vosshenrich et al.
2020; Digumarthy et al. 2018). A bag of n-grams (B3) sees the words "left" and "right" but cannot see that they
contradict the exam or another section; a conflict flag is information the text models do not have.

Fixed rules (no learning, no outcome; decided before the check is run):
- Exam side from the main exam name: ``left`` if it contains the word LEFT and not RIGHT, ``right`` vice versa,
  ``bilateral`` if it contains BILAT..., BILATERAL or both words, else ``none``. Abbreviations (L, LT) are not used:
  they collide with names such as L-SPINE.
- Side mentions in a text: the words left / right, case-insensitive, whole words.
- Tiers (one report can be in several):
    X1  unilateral exam; the impression mentions the opposite side and not the exam side   (strong conflict)
    X2  unilateral exam; the impression mentions the opposite side                         (weak conflict)
    S1  the findings mention exactly one side, the impression exactly the other side        (section conflict)
  Impression and findings come from the frozen section parser C3-v1 (``addenda.sections``).
- Known limit: a mention of the opposite side can be legitimate (a comparison with the other side, a finding that
  extends across the midline). The check therefore compares rates against the exam-standardised expectation; it does
  not claim that a flagged report contains an error.
"""

from __future__ import annotations

import re

from addenda.sections import extract_sections

LATERALITY_VERSION = "LAT-v1"
TIERS = ("X1", "X2", "S1")

_LEFT_EXAM = re.compile(r"\bLEFT\b")
_RIGHT_EXAM = re.compile(r"\bRIGHT\b")
_BILAT_EXAM = re.compile(r"\bBILAT\w*|\bBOTH\b")
_LEFT = re.compile(r"\bleft\b", re.IGNORECASE)
_RIGHT = re.compile(r"\bright\b", re.IGNORECASE)
OPPOSITE = {"left": "right", "right": "left"}


def exam_side(name) -> str:
    """left / right / bilateral / none from the main exam name."""
    name = name.upper() if isinstance(name, str) else ""
    left, right = bool(_LEFT_EXAM.search(name)), bool(_RIGHT_EXAM.search(name))
    if _BILAT_EXAM.search(name) or (left and right):
        return "bilateral"
    return "left" if left else "right" if right else "none"


def sides(text) -> set:
    """Sides mentioned in a text: a subset of {"left", "right"}."""
    text = text if isinstance(text, str) else ""
    return ({"left"} if _LEFT.search(text) else set()) | ({"right"} if _RIGHT.search(text) else set())


def conflict_flags(exam_name, text) -> dict:
    """The three tiers for one report (booleans)."""
    side = exam_side(exam_name)
    sections = extract_sections(text if isinstance(text, str) else "")
    impression, findings = sides(sections.get("impression", "")), sides(sections.get("findings", ""))
    unilateral = side in OPPOSITE
    x2 = unilateral and OPPOSITE[side] in impression
    return {
        "X1": bool(x2 and side not in impression),
        "X2": bool(x2),
        "S1": bool(len(findings) == 1 and len(impression) == 1 and findings != impression),
        "unilateral_exam": unilateral,
    }


def byar_interval(observed: float, expected: float, z: float = 1.96) -> tuple[float, float]:
    """Approximate 95 % interval of an observed / expected ratio with a Poisson count (Byar's method)."""
    if expected <= 0:
        return float("nan"), float("nan")
    o = float(observed)
    low = 0.0 if o == 0 else o * (1 - 1 / (9 * o) - z / (3 * o ** 0.5)) ** 3
    high = (o + 1) * (1 - 1 / (9 * (o + 1)) + z / (3 * (o + 1) ** 0.5)) ** 3
    return low / expected, high / expected
