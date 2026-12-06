"""Gates of the second-look checklist: fixed rules that decide whether an item is asked and on which passages.

Design (rules locate, the LLM judges, templates word)
-----------------------------------------------------
Every checklist item fires only where a fixed rule finds a trigger in the report. The rules are the repository's
existing, versioned ones (sections C3-v1, left/right LAT-v1, language families F4 and planned markers F5 of
F2-F5-v2, critical-finding terms N5 of WP8), so a point on screen can always be traced to a rule with a version.
An item without a trigger is ``not_applicable``, which is kept apart from "no concern" (the LLM looked and found
nothing).

Why gates: each item fires only where the definition of the item can apply; LLM error detection in reports has low
precision, so asking only where a trigger exists lowers the number of empty alarms; and fewer calls are needed.
The cost is that a gate can miss what an LLM might have found without it (for example a dictation confusion other
than one/none). That is the same scope as the checklist definitions, and it is reported as such.

Items and gates
---------------
left_right           LAT-v1 tier S1 (findings one side, impression the other) or X1 (unilateral exam, impression only
                     the opposite side). Tier X2 is not used: it fires on legitimate mentions of the other side.
                     Rule card: no LLM judgment.
comparison           Planned markers: comparison pending (F3 category of the comparison section), prior retrieval,
                     BI-RADS 0 / incomplete. Flag card: no LLM judgment.
dictation            The words "one" or "none" occur (the only confusion pair with a source besides left/right).
impression_findings  Impression and findings sections both have text.
hedging              F4 family "hedging" in the impression (hedging in the findings only does not count).
recommendation       F4 family "recommendation" anywhere, or a recommendation section with text.
communication        N5 (critical-finding term, not negated, no communication phrase, no notification section) or
                     F4 family "communication" (a communication note that may lack who or when).

Pure functions on the cleaned report text and the exam name. No file access, no outcome, no score.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from addenda import laterality as lat
from addenda import text_features as tf
from addenda import wp8_candidates as wp8
from addenda.sections import SECTIONS_VERSION, comparison_section_text, extract_sections, split_sections

GATES_VERSION = "gates-v1"
RULE_VERSIONS = {"gates": GATES_VERSION, "sections": SECTIONS_VERSION, "laterality": lat.LATERALITY_VERSION,
                 "text_features": tf.TEXT_FEATURES_VERSION, "wp8": wp8.CANDIDATES_VERSION}

ITEMS = ("left_right", "dictation", "impression_findings", "hedging", "comparison", "recommendation",
         "communication")
RULE_ITEMS = ("left_right", "comparison")          # found by a rule or flag, worded only
LLM_ITEMS = ("dictation", "impression_findings", "hedging", "recommendation", "communication")

_FAMILY_RE = {name: re.compile(pattern, re.IGNORECASE | re.ASCII)
              for name, pattern in tf.LANGUAGE_FAMILY_PATTERNS.items()}
_DICTATION_RE = re.compile(r"\b(?:one|none)\b", re.IGNORECASE)
_SIDE_RE = {"left": lat._LEFT, "right": lat._RIGHT}
# The F5 marker patterns, used only to locate the sentence of a marker that the public function found.
_MARKER_RE = {"prior_retrieval": tf._PRIOR_RETRIEVAL_RE, "birads_0": tf._BIRADS0_RE}
_BOUNDARY_RE = re.compile(r"(?<=[.?\x21])\s+|\n[ \t]*\n")      # \x21 is the exclamation mark


@dataclass(frozen=True)
class Passage:
    """A span of the report text. ``text`` is the exact substring ``report[start:end]``."""

    start: int
    end: int
    text: str
    section: str | None


@dataclass(frozen=True)
class Gate:
    item: str
    fires: bool
    passages: tuple[Passage, ...] = ()
    triggers: tuple[str, ...] = ()        # which rule fired, e.g. ("S1",) or ("hedging",)
    meta: dict = field(default_factory=dict)

    @property
    def status(self) -> str:
        return "fires" if self.fires else "not_applicable"


# --- spans ---------------------------------------------------------------------------------------------

def section_spans(text: str) -> dict[str, list[tuple[int, int]]]:
    """Character spans of the canonical sections (body after the header, surrounding white space removed).
    Empty bodies are left out."""
    out: dict[str, list[tuple[int, int]]] = {}
    for sec in split_sections(text):
        name = sec.header.section
        if name is None:
            continue
        start, body = sec.header.end, sec.body
        stripped = body.strip()
        if not stripped:
            continue
        s = start + body.index(stripped)
        out.setdefault(name, []).append((s, s + len(stripped)))
    return out


def sentence_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Sentences inside ``text[start:end]``: split after a full stop, question mark or exclamation mark followed by
    white space, and at blank lines. Hard-wrapped lines stay in one sentence. Spans are trimmed of white space."""
    end = len(text) if end is None else end
    chunk = text[start:end]
    spans, pos = [], 0
    for m in _BOUNDARY_RE.finditer(chunk):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(chunk)))
    out = []
    for s, e in spans:
        piece = chunk[s:e]
        if piece.strip():
            lead = len(piece) - len(piece.lstrip())
            out.append((start + s + lead, start + s + lead + len(piece.strip())))
    return out


def body_ranges(text: str) -> list[tuple[int, int]]:
    """The text without its header labels: the preamble and the body of every header (mapped or not).
    Sentences are taken inside these ranges, so a header label never becomes part of a passage."""
    secs = split_sections(text)
    if not secs:
        return [(0, len(text))]
    out = [(0, secs[0].header.start)] if secs[0].header.start > 0 else []
    out += [(sec.header.end, sec.header.end + len(sec.body)) for sec in secs]
    return out


def _section_at(spans: dict[str, list[tuple[int, int]]], pos: int) -> str | None:
    for name, ranges in spans.items():
        if any(s <= pos < e for s, e in ranges):
            return name
    return None


def _passage(text: str, span: tuple[int, int], sec_spans: dict) -> Passage:
    return Passage(span[0], span[1], text[span[0]:span[1]], _section_at(sec_spans, span[0]))


def _sentences_with(text: str, regex: re.Pattern, sec_spans: dict, ranges: list[tuple[int, int]] | None = None
                    ) -> list[Passage]:
    """Sentences (within ``ranges``, default the whole text) that contain a match of ``regex``."""
    ranges = ranges if ranges is not None else body_ranges(text)
    found, seen = [], set()
    for rs, re_ in ranges:
        for s, e in sentence_spans(text, rs, re_):
            if (s, e) not in seen and regex.search(text, s, e):
                seen.add((s, e))
                found.append(_passage(text, (s, e), sec_spans))
    return found


def _sentence_containing(text: str, pos: int, sec_spans: dict) -> Passage | None:
    for rs, re_ in body_ranges(text):
        for s, e in sentence_spans(text, rs, re_):
            if s <= pos < e:
                return _passage(text, (s, e), sec_spans)
    return None


def _dedupe(passages: list[Passage]) -> tuple[Passage, ...]:
    seen, out = set(), []
    for p in sorted(passages, key=lambda p: (p.start, p.end)):
        if (p.start, p.end) not in seen:
            seen.add((p.start, p.end))
            out.append(p)
    return tuple(out)


# --- gates -------------------------------------------------------------------------------------------------

def gate_left_right(text: str, exam_name: str, sec_spans: dict) -> Gate:
    flags = lat.conflict_flags(exam_name, text)
    sections = extract_sections(text)
    passages, triggers, meta = [], [], {}
    if flags["S1"]:
        f_side = next(iter(lat.sides(sections.get("findings", ""))))
        i_side = next(iter(lat.sides(sections.get("impression", ""))))
        triggers.append("S1")
        meta["S1"] = {"findings_side": f_side, "impression_side": i_side}
        passages += _sentences_with(text, _SIDE_RE[f_side], sec_spans, sec_spans.get("findings", []))
        passages += _sentences_with(text, _SIDE_RE[i_side], sec_spans, sec_spans.get("impression", []))
    if flags["X1"]:
        e_side = lat.exam_side(exam_name)
        other = lat.OPPOSITE[e_side]
        triggers.append("X1")
        meta["X1"] = {"exam_side": e_side, "impression_side": other}
        passages += _sentences_with(text, _SIDE_RE[other], sec_spans, sec_spans.get("impression", []))
    return Gate("left_right", bool(triggers), _dedupe(passages), tuple(triggers), meta)


def gate_comparison(text: str, sec_spans: dict) -> Gate:
    passages, triggers = [], []
    comp = comparison_section_text(text)
    if comp is not None and tf.comparison_category(comp) == "pending":
        triggers.append("comparison_pending")
        found = [p for p in _sentences_with(text, re.compile(r"\S"), sec_spans, sec_spans.get("comparison", []))
                 if tf.comparison_category(p.text) == "pending"]
        passages += found or [_passage(text, r, sec_spans) for r in sec_spans.get("comparison", [])[:1]]
    for name, public in (("prior_retrieval", tf.prior_film_retrieval), ("birads_0", tf.birads0_or_incomplete)):
        if public(text):
            triggers.append(name)
            m = _MARKER_RE[name].search(text)
            p = _sentence_containing(text, m.start(), sec_spans) if m else None
            if p is not None:
                passages.append(p)
    return Gate("comparison", bool(triggers), _dedupe(passages), tuple(triggers))


def gate_dictation(text: str, sec_spans: dict) -> Gate:
    passages = _sentences_with(text, _DICTATION_RE, sec_spans)
    return Gate("dictation", bool(passages), _dedupe(passages), ("one_none",) if passages else ())


def gate_impression_findings(text: str, sec_spans: dict) -> Gate:
    imp, fin = sec_spans.get("impression", []), sec_spans.get("findings", [])
    if not (imp and fin):
        return Gate("impression_findings", False)
    passages = [_passage(text, r, sec_spans) for r in fin + imp]
    return Gate("impression_findings", True, _dedupe(passages), ("both_sections",))


def gate_hedging(text: str, sec_spans: dict) -> Gate:
    passages = _sentences_with(text, _FAMILY_RE["hedging"], sec_spans, sec_spans.get("impression", []))
    return Gate("hedging", bool(passages), _dedupe(passages), ("hedging",) if passages else ())


def gate_recommendation(text: str, sec_spans: dict) -> Gate:
    passages = _sentences_with(text, _FAMILY_RE["recommendation"], sec_spans)
    triggers = ["recommendation"] if passages else []
    rec = sec_spans.get("recommendation", [])
    if rec:
        triggers.append("recommendation_section")
        passages += _sentences_with(text, re.compile(r"\S"), sec_spans, rec)
    return Gate("recommendation", bool(triggers), _dedupe(passages), tuple(triggers))


def _unnegated_critical(text: str) -> list[int]:
    """Start positions of critical-finding terms that are not negated (the N5 rule of WP8)."""
    out = []
    for match in wp8.CRITICAL.finditer(text):
        before = text[max(0, match.start() - 80):match.start()]
        window = " ".join(re.findall(r"\S+", before)[-wp8.NEGATION_WINDOW_WORDS:])
        if not wp8.NEGATION.search(window):
            out.append(match.start())
    return out


def gate_communication(text: str, sec_spans: dict) -> Gate:
    passages, triggers = [], []
    if wp8.critical_unreported(text, extract_sections(text)):
        triggers.append("N5")
        for pos in _unnegated_critical(text):
            p = _sentence_containing(text, pos, sec_spans)
            if p is not None:
                passages.append(p)
    comm = _sentences_with(text, _FAMILY_RE["communication"], sec_spans)
    if comm:
        triggers.append("communication")
        passages += comm
    return Gate("communication", bool(triggers), _dedupe(passages), tuple(triggers))


def all_gates(text: str, exam_name: str) -> dict[str, Gate]:
    """The gate of every checklist item for one report, keyed by item."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("report text is empty")
    sec_spans = section_spans(text)
    return {
        "left_right": gate_left_right(text, exam_name or "", sec_spans),
        "dictation": gate_dictation(text, sec_spans),
        "impression_findings": gate_impression_findings(text, sec_spans),
        "hedging": gate_hedging(text, sec_spans),
        "comparison": gate_comparison(text, sec_spans),
        "recommendation": gate_recommendation(text, sec_spans),
        "communication": gate_communication(text, sec_spans),
    }
