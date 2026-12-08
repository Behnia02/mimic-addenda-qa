"""Guardrails around every LLM call: allowed inputs, quote verification and checks on generated wording.

1. Inputs. Only the report text (cleaned text in MIMIC mode) and the exam name may reach a prompt: no score, rank,
   queue or random route, label, addendum, review verdict or finding (information available at signing only).
2. Quotes. Every quote is checked against the report before it is shown. A quote must occur in the report with the
   same characters; only runs of white space may differ (LLMs often rewrite line breaks, and dropping such quotes
   would inflate the number of discarded points). The stored quote is the exact substring of the report, so the
   highlight and the case check stay exact. A quote must also lie in the expected section and have at least two
   words, because a one-word quote such as "left" cannot be placed reliably. A quote that fails only because the
   model put a section label and its colon in front of it is checked again without that label (guardrails-v2,
   WP6 round 1: such quotes were dropped although the words themselves were verbatim in the right passage).
   A run of underscores (an anonymized date or name) matches a run of any length (guardrails-v3, WP6 round 2:
   models copy the words but not the number of underscores). The stored quote is still the exact report text.
3. Generated wording (rule and flag cards, U1). The content is fixed before the LLM writes, so the checks make sure
   the text says nothing beyond its input: length, forbidden words, no number (U1), every word of four letters or
   more taken from the input or from a short list of wording words, and quoted strings verbatim. Any failure
   replaces the text by the template.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

GUARDRAILS_VERSION = "guardrails-v3"

ALLOWED_INPUT_FIELDS = ("report_text", "exam_type")

FORBIDDEN_WORDS = ("error", "errors", "wrong", "mistake", "mistakes", "missed", "suspicious", "should have",
                   "caused", "because", "misdiagnos")
WORDING_WORDS = frozenset("""
    findings finding impression report reports exam side sides left right consistent consistency place places placed
    mention mentions mentioned does should would could text model reacts react most these those words word earlier
    often came with later supplement supplements also type contributed weighs more less than context images image
    arrive arrives arrived arrival once need needs needed comparison prior priors available pending requested
    request retrieval outside before after there this that which what when where whether still same other
    describes describe says state states stated please check confirm associated patterns pattern
    """.split())
_WORD = re.compile(r"[A-Za-z][A-Za-z\-]*")
_QUOTED = re.compile(r"'([^']{2,})'|\"([^\"]{2,})\"|“([^”]{2,})”|‘([^’]{2,})’")
_DIGIT = re.compile(r"\d")
_QUOTE_CHARS = "'\"“”‘’`"
_LEADING_LABEL = re.compile(r"^\s*[A-Za-z][A-Za-z /&]{1,40}:\s*")     # a section label at the start of a quote


class InputNotAllowed(ValueError):
    """A prompt was about to receive a field that is not allowed."""


def allowed_inputs(case: dict) -> dict:
    """The only case fields a prompt may use. Raises if the report text is missing."""
    text = case.get("report_text")
    if not isinstance(text, str) or not text.strip():
        raise InputNotAllowed("report_text is missing or empty")
    return {"report_text": text, "exam_type": case.get("exam_type") or ""}


# --- quotes -------------------------------------------------------------------------------------------------

def _pattern(quote: str) -> re.Pattern | None:
    tokens = quote.split()
    if not tokens:
        return None
    return re.compile(r"\s+".join(re.sub(r"_+", "_+", re.escape(t)) for t in tokens))


def find_spans(report: str, quote: str) -> list[tuple[int, int]]:
    """Every span of ``report`` equal to ``quote`` up to runs of white space (case and characters must match)."""
    quote = (quote or "").strip().strip(_QUOTE_CHARS).strip()
    pat = _pattern(quote)
    return [] if pat is None else [m.span() for m in pat.finditer(report)]


@dataclass(frozen=True)
class QuoteCheck:
    ok: bool
    reason: str | None                 # None, "empty", "too_short", "not_found", "wrong_section"
    span: tuple[int, int] | None       # first allowed occurrence
    exact: str | None                  # report[span[0]:span[1]]
    occurrences: int                   # allowed occurrences


def verify_quote(report: str, quote: str, within: list[tuple[int, int]] | None = None,
                 min_words: int = 2) -> QuoteCheck:
    """Check one quote. ``within``: allowed spans (for example the impression); None = anywhere.
    A quote that fails as found or placed is checked once more without a leading section label; the stricter
    result is kept unless that second check passes."""
    first = _verify(report, quote, within, min_words)
    if first.ok or first.reason not in ("not_found", "wrong_section") or not _LEADING_LABEL.match(quote or ""):
        return first
    second = _verify(report, _LEADING_LABEL.sub("", quote, count=1), within, min_words)
    return second if second.ok else first


def _verify(report: str, quote: str, within: list[tuple[int, int]] | None, min_words: int) -> QuoteCheck:
    words = (quote or "").split()
    if not words:
        return QuoteCheck(False, "empty", None, None, 0)
    if len(words) < min_words:
        return QuoteCheck(False, "too_short", None, None, 0)
    spans = find_spans(report, quote)
    if not spans:
        return QuoteCheck(False, "not_found", None, None, 0)
    if within is not None:
        spans = [s for s in spans if any(a <= s[0] and s[1] <= b for a, b in within)]
        if not spans:
            return QuoteCheck(False, "wrong_section", None, None, 0)
    first = spans[0]
    return QuoteCheck(True, None, first, report[first[0]:first[1]], len(spans))


# --- generated wording --------------------------------------------------------------------------------------

def _words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text)}


def check_wording(text: str, sources: list[str], *, max_chars: int, question: bool = False,
                  forbid_numbers: bool = False, allowed_quotes: list[str] | None = None,
                  report: str | None = None, required: list[str] = ()) -> list[str]:
    """Problems of a generated text (empty list = accepted).

    ``sources``: the texts the LLM was given (passages, terms, exam name). Every word of four letters or more must
    come from them or from ``WORDING_WORDS``. Quoted strings must be one of ``allowed_quotes`` or occur verbatim in
    ``report``. ``required``: words or phrases that must appear (for example both sides of a left/right card).
    """
    problems = []
    if not isinstance(text, str) or not text.strip():
        return ["empty"]
    t = text.strip()
    if len(t) > max_chars:
        problems.append(f"longer than {max_chars} characters")
    low = " " + re.sub(r"\s+", " ", t.lower()) + " "
    for w in FORBIDDEN_WORDS:
        if re.search(r"\b" + re.escape(w), low):
            problems.append(f"forbidden word '{w}'")
    if forbid_numbers and _DIGIT.search(t):
        problems.append("contains a number")
    if question and not t.endswith("?"):
        problems.append("does not end with a question mark")
    known = set(WORDING_WORDS)
    for s in sources:
        known |= _words(s)
    new = sorted(w for w in _words(t) if len(w) >= 4 and w not in known)
    if new:
        problems.append("new words: " + ", ".join(new[:8]))
    for groups in _QUOTED.findall(t):
        q = next(g for g in groups if g)
        in_allowed = allowed_quotes is not None and q.strip() in {a.strip() for a in allowed_quotes}
        in_report = report is not None and bool(find_spans(report, q))
        if not (in_allowed or in_report):
            problems.append(f"quote not verbatim: '{q[:40]}'")
    for r in required:
        if r.lower() not in low:
            problems.append(f"missing '{r}'")
    return problems


def check_side_pairing(text: str, findings_side: str, impression_side: str) -> list[str]:
    """Left/right card: the findings side must be named with "findings", the impression side with "impression",
    in that pairing (the sides come from the rule and must not be swapped or changed)."""
    low = text.lower()
    i_f, i_i = low.find("finding"), low.find("impression")
    if i_f < 0 or i_i < 0:
        return ["names neither findings nor impression"]
    first, second = (findings_side, impression_side) if i_f < i_i else (impression_side, findings_side)
    cut = max(i_f, i_i)
    head, tail = low[:cut], low[cut:]
    problems = []
    if not re.search(r"\b" + first + r"\b", head):
        problems.append("first side missing or changed")
    if not re.search(r"\b" + second + r"\b", tail):
        problems.append("second side missing or changed")
    return problems


def check_finding_name(name: str, findings_passages: list[str]) -> list[str]:
    """Left/right card: the finding named by the LLM must be a verbatim phrase (1 to 6 words, no side word) of a
    findings passage."""
    words = (name or "").split()
    if not 1 <= len(words) <= 6:
        return ["finding name must have 1 to 6 words"]
    if any(w.lower().strip(".,;:") in ("left", "right") for w in words):
        return ["finding name contains a side"]
    if not any(find_spans(p, name) for p in findings_passages):
        return ["finding name not verbatim in the findings passage"]
    return []
