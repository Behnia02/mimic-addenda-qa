"""Question templates of the second-look checklist and the U1 fallback sentence.

The questions are the "Question template" rows of the checklist definitions (B1, section 3). The LLM never writes a
judgment item's question: it returns verbatim quotes and short slots, and code fills the template, so the same
situation always gets the same wording and no diagnosis or blame word can appear.

For the rule and flag cards (left/right, comparison) and the U1 sentences, the LLM may word the text, with checks;
the functions ending in ``_fallback`` give the template used when a check fails.

Quotes are shown with runs of white space collapsed (line breaks of hard-wrapped reports); the highlight in the
report uses the exact span, which is stored separately.
"""
from __future__ import annotations

import re

TEMPLATES_VERSION = "templates-v1"

_WS = re.compile(r"\s+")
OTHER_WORD = {"one": "none", "none": "one"}
OPPOSITE = {"left": "right", "right": "left"}


def show(quote: str) -> str:
    """A quote as displayed inside a question: white space collapsed, ends stripped."""
    return _WS.sub(" ", quote).strip()


# --- judgment items (B1 section 3) -----------------------------------------------------------------------

def dictation(word: str, quote: str) -> str:
    w = word.lower()
    if w not in OTHER_WORD:
        raise ValueError(f"dictation word must be one or none, got {repr(word)}")
    return f"The report says '{w}'. Given '{show(quote)}', could '{OTHER_WORD[w]}' have been meant?"


def impression_missing(quote_findings: str) -> str:
    return f"The findings mention '{show(quote_findings)}', the impression does not. Should it be in the impression?"


def impression_unsupported(quote_impression: str) -> str:
    return f"The impression says '{show(quote_impression)}'. Do the findings support it?"


def hedging(quote: str) -> str:
    return f"The impression says '{show(quote)}'. Is it clear enough for the clinician to act on?"


def recommendation(quote: str) -> str:
    return f"The report recommends '{show(quote)}'. Is it clear what should be done and when?"


def communication(quote: str) -> str:
    return (f"The report describes '{show(quote)}'. Is a communication to the referring physician documented, "
            "or is one needed?")


# --- rule and flag cards -----------------------------------------------------------------------------------

def left_right(finding: str, findings_side: str, impression_side: str) -> str:
    """B1 template with the finding named (the name is a verbatim phrase checked by the caller)."""
    return (f"The findings place {show(finding)} on the {findings_side}, the impression on the {impression_side}. "
            "Is the side consistent?")


def left_right_fallback(findings_side: str, impression_side: str, quote_findings: str, quote_impression: str) -> str:
    return (f"The findings mention the {findings_side} side ('{show(quote_findings)}'), the impression the "
            f"{impression_side} ('{show(quote_impression)}'). Is the side consistent?")


def left_right_exam_fallback(exam_side: str, quote_impression: str) -> str:
    """Tier X1: the exam is unilateral and the impression mentions only the opposite side."""
    return (f"The exam is on the {exam_side} side, the impression mentions the {OPPOSITE[exam_side]} "
            f"('{show(quote_impression)}'). Is the side consistent?")


def comparison_fallback(passage: str) -> str:
    return f"The report says '{show(passage)}'. Does the report need a supplement once the images arrive?"


# --- U1 ---------------------------------------------------------------------------------------------------------

U1_LIMIT = ("This explains the text model only. The encoder is not explained. "
            "The words describe patterns in earlier reports, not an error in this report.")


def u1_fallback(terms: list[str], exam_contributed: bool, text_weighs_more: bool) -> str:
    if not terms:
        raise ValueError("U1 needs at least one term")
    quoted = [f"'{t}'" for t in terms[:3]]
    listed = quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " and " + quoted[-1]
    parts = [f"The text model reacts most to {listed}.",
             "In earlier reports, these words often came with a later supplement."]
    if exam_contributed:
        parts.append("The exam type also contributed.")
    parts.append(f"The text weighs {'more' if text_weighs_more else 'less'} than the context.")
    return " ".join(parts)
