"""Section extraction for cleaned radiology report text (decision C3).

What this module does
---------------------
It finds the section headers of a cleaned report (``text_clean``, after C1), maps header variants to a
fixed list of canonical sections and returns the text of each section. From the headers it also derives
the structure features of task F2 (number of core sections, weak structure) and the text input for the
section-based text model (IMPRESSION, then FINDINGS, then the full text).

Rules (decision C3, option b; the clarifications of ``SECTIONS_VERSION`` are marked below)
-------------------------------------------------------------------------------------------
- A header is an upper-case label (letters, spaces and ``/ & ( ) -``, 2 to 41 characters) at the start of
  a line, followed by a colon. Case matters on purpose: hard-wrapped sentences move ordinary words to the
  start of a line, but not upper-case labels followed by a colon (data-quality log G18, EDA 6.4).
- A section runs from the end of its header to the start of the next header (any header, mapped or not)
  or to the end of the text. Text before the first header (preamble) belongs to no section.
- Labels are compared after collapsing runs of white space to one space.
- Several headers can map to the same canonical section (reports with more than one exam). Their texts
  are joined in reading order. [clarification C3-v1]
- A header followed directly by another header has an empty section. It counts as *present* for the
  structure features (as in the EDA, which counts header presence) but it is *not usable* as text input,
  so the text input falls back to the next source. [clarification C3-v1]
- Nothing is learned from data: the pattern and the label list are fixed here and nowhere else.

Methodological constraints
--------------------------
- Pure functions: no file access, no outcome, no split, no addendum text.
- The report text is never printed or stored here; callers keep only the returned flags or numbers.
- Applied to ``text_clean`` of all splits alike (handover ground rules 1 to 4).

See:
    docs/decision_records/decision_record_C3_section_extraction.md
    docs/data_preparation_handover.md  (section 2b, F2 and F3)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SECTIONS_VERSION = "C3-v1"

# Header pattern of decision C3, section 4.1 (multiline: ^ matches after every newline).
HEADER_RE = re.compile(r"^[ \t]*([A-Z][A-Z /&()\-]{1,40}?)[ \t]*:", re.MULTILINE)

# Canonical section -> header labels (decision C3, section 4.2). The order of the sections is the
# order used in tables; the labels are compared after white-space normalisation.
CANONICAL_SECTIONS: dict[str, tuple[str, ...]] = {
    "impression": ("IMPRESSION", "IMPRESSIONS", "CONCLUSION"),
    "findings": ("FINDING", "FINDINGS"),
    "indication_history": (
        "INDICATION",
        "CLINICAL INDICATION",
        "HISTORY",
        "CLINICAL HISTORY",
        "CLINICAL INFORMATION",
        "REASON FOR EXAM",
        "REASON FOR EXAMINATION",
    ),
    "comparison": ("COMPARISON", "COMPARISONS"),
    "technique": ("TECHNIQUE",),
    "examination": ("EXAMINATION", "EXAM", "STUDY"),
    "notification": ("NOTIFICATION",),
    "recommendation": ("RECOMMENDATION", "RECOMMENDATIONS", "RECOMMENDATION(S)"),
}

# The five sections that count for the structure features (task F2).
CORE_SECTIONS: tuple[str, ...] = (
    "impression",
    "findings",
    "indication_history",
    "comparison",
    "technique",
)

# weak_struct = at most this many core sections (EDA 6.4c, task F2).
WEAK_STRUCT_MAX_CORE_SECTIONS = 1

# Sources of the section-based text input, in order of preference.
INPUT_SOURCES: tuple[str, ...] = ("impression", "findings", "full")

_LABEL_TO_SECTION = {
    label: section for section, labels in CANONICAL_SECTIONS.items() for label in labels
}
assert len(_LABEL_TO_SECTION) == sum(len(v) for v in CANONICAL_SECTIONS.values()), "duplicate label"

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class Header:
    """One header found in a text.

    ``start`` is the first character of the header line (before the leading blanks), ``end`` the
    position just after the colon. ``section`` is the canonical section or None for other labels.
    """

    label: str
    section: str | None
    start: int
    end: int


@dataclass(frozen=True)
class Section:
    """A header with the text up to the next header (``body`` is not stripped)."""

    header: Header
    body: str


def normalize_label(label: str) -> str:
    """Collapse runs of white space and strip the ends."""
    return _WHITESPACE_RE.sub(" ", label).strip()


def canonical_section(label: str) -> str | None:
    """Canonical section of a header label, or None if the label is not in the fixed list."""
    return _LABEL_TO_SECTION.get(normalize_label(label))


def _require_text(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")


def find_headers(text: str) -> list[Header]:
    """All header candidates of a text, in reading order (mapped and not mapped)."""
    _require_text(text)
    headers = []
    for match in HEADER_RE.finditer(text):
        label = normalize_label(match.group(1))
        headers.append(Header(label, _LABEL_TO_SECTION.get(label), match.start(), match.end()))
    return headers


def split_sections(text: str) -> list[Section]:
    """Every header with the text that follows it, without overlap.

    The preamble (text before the first header) is not returned. Together with it, the headers and
    the bodies cover the whole text: ``text[:first.start] + sum(text[h.start:h.end] + body)``.
    """
    headers = find_headers(text)
    sections = []
    for index, header in enumerate(headers):
        stop = headers[index + 1].start if index + 1 < len(headers) else len(text)
        sections.append(Section(header, text[header.end:stop]))
    return sections


def extract_sections(text: str) -> dict[str, str]:
    """Stripped text of every canonical section that has at least one header.

    A section with several headers has its non-empty texts joined by a line break in reading order;
    a section whose headers are all empty maps to an empty string (it is present but unusable).
    """
    texts: dict[str, list[str]] = {}
    for section in split_sections(text):
        name = section.header.section
        if name is None:
            continue
        body = section.body.strip()
        parts = texts.setdefault(name, [])
        if body:
            parts.append(body)
    return {name: "\n".join(parts) for name, parts in texts.items()}


def sections_present(text: str) -> set[str]:
    """Canonical sections that have at least one header (empty or not)."""
    return {header.section for header in find_headers(text) if header.section is not None}


def count_core_sections(text: str) -> int:
    """F2: number of the five core sections with a header (0 to 5)."""
    return len(sections_present(text).intersection(CORE_SECTIONS))


def is_weakly_structured(n_core_sections: int) -> bool:
    """F2: weak_struct = at most one core section (EDA 6.4c)."""
    return n_core_sections <= WEAK_STRUCT_MAX_CORE_SECTIONS


def comparison_section_text(text: str, max_chars: int = 300) -> str | None:
    """Text of the FIRST comparison section (header to next header), cut at ``max_chars`` and stripped.

    None if the text has no comparison header. The first header only is used (EDA 6.5, task F3), even
    when a report has several.
    """
    for section in split_sections(text):
        if section.header.section == "comparison":
            return section.body[:max_chars].strip()
    return None


def section_input(text: str) -> tuple[str, str]:
    """Text input for the section-based text model (decision C3, section 4.3).

    Returns ``(input_text, source)``. The source is ``impression`` if the impression section has
    text, else ``findings`` if the findings section has text, else ``full`` (the whole text,
    unchanged).
    """
    sections = extract_sections(text)
    for source in ("impression", "findings"):
        if sections.get(source):
            return sections[source], source
    return text, "full"


@dataclass(frozen=True)
class SectionProfile:
    """Everything the preparation script needs from one pass over the headers of a text."""

    n_headers: int
    present: frozenset[str]
    n_core_sections: int
    weak_struct: bool
    impression_missing: bool
    input_source: str
    comparison_text: str | None
    impression_empty: bool
    impression_stops_at_other_header: bool
    repeated_sections: int


def profile_sections(text: str, comparison_max_chars: int = 300) -> SectionProfile:
    """One pass: headers, presence, F2 values, input source and the diagnostics of the QA.

    ``impression_empty``: an impression header exists but no impression text.
    ``impression_stops_at_other_header``: some impression text ends at a header that is not mapped
    to a canonical section (possible truncation by a sub-heading; measured, not corrected).
    ``repeated_sections``: number of canonical sections with more than one header.
    """
    sections = split_sections(text)
    present: set[str] = set()
    counts: dict[str, int] = {}
    texts: dict[str, list[str]] = {}
    comparison_text: str | None = None
    stops_at_other = False
    for index, section in enumerate(sections):
        name = section.header.section
        if name is None:
            continue
        present.add(name)
        counts[name] = counts.get(name, 0) + 1
        body = section.body.strip()
        if body:
            texts.setdefault(name, []).append(body)
        if name == "comparison" and comparison_text is None:
            comparison_text = section.body[:comparison_max_chars].strip()
        if name == "impression" and body and index + 1 < len(sections):
            if sections[index + 1].header.section is None:
                stops_at_other = True
    n_core = len(present.intersection(CORE_SECTIONS))
    if texts.get("impression"):
        source = "impression"
    elif texts.get("findings"):
        source = "findings"
    else:
        source = "full"
    return SectionProfile(
        n_headers=len(sections),
        present=frozenset(present),
        n_core_sections=n_core,
        weak_struct=is_weakly_structured(n_core),
        impression_missing="impression" not in present,
        input_source=source,
        comparison_text=comparison_text,
        impression_empty="impression" in present and not texts.get("impression"),
        impression_stops_at_other_header=stops_at_other,
        repeated_sections=sum(1 for n in counts.values() if n > 1),
    )
