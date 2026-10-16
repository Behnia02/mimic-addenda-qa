"""Text cleaning for MIMIC-IV radiology reports.

Implements Decision C1: inline addenda in original report text.

Rules
-----
R1 is the provisional rule (used in the EDA); R2 is the alternative to test.
The choice is pending (see eda-change-log-post-handover.md, K2).

Both rules:
- normalise Unicode whitespace;
- remove post-signing inline addendum content using the wrapping-safe C1 patterns;
- remove references to an already-existing addendum;
- preserve future / conditional addendum announcements.

R1 retains "ADDENDUM AT ATTENDING REVIEW" blocks; R2 truncates them.

Methodological constraints
--------------------------
- Cleaning rules were selected using the training split only.
- The same fixed rules are applied unchanged to train, validation, and test.
- The cleaning function never uses the outcome or split assignment.
- Raw report text is never modified in place.
- Report text must never be written to committed outputs.

See:
    docs/decision_record_C1_inline_addenda.md
    docs/data_preparation_handover.md
    docs/analysis_specification.md
"""

from __future__ import annotations

import re

RULES_VERSION = "C1-v2"

VALID_RULES = {"R1", "R2"}
# Unicode whitespace normalisation from Decision C1.
# These characters are converted to a regular ASCII space.
UNICODE_SPACE_RE = re.compile(
    "[\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]"
)

# These Unicode line-separator characters are converted to "\n".
UNICODE_NEWLINE_RE = re.compile(
    "[\u0085\u2028\u2029]"
)

# Decision C1: addendum header followed by a colon.
#
# Matches:
#   ADDENDUM:  # guard:allow - synthetic parser pattern, not MIMIC report text
#   Addendum:
#   ADDENDUM AT ATTENDING REVIEW:
#
# The optional label may span one physical line wrap.
ADDENDUM_COLON_HEADER_RE = re.compile(
    r"\baddendum\b"
    r"((?:[A-Za-z \t]|\r?\n(?![ \t]*\r?\n)){0,40}):",
    flags=re.IGNORECASE,
)


# Decision C1: upper-case ADDENDUM header without a colon,
# only when it occurs at the start of a paragraph.
ADDENDUM_PARAGRAPH_HEADER_RE = re.compile(
    r"(?:\A|\n[ \t]*\n)[ \t]*(ADDENDUM\b)"
)

# Decision C1: references to an addendum that already exists.
EXISTING_ADDENDUM_REFERENCE_RE = re.compile(
    r"\b(?:see|per|refer\s+to)\s+"
    r"(?:the\s+)?"
    r"(?:above\s+|below\s+|attached\s+|separate\s+|prior\s+)?"
    r"addend"
    r"|"
    r"\baddend\w*\s+"
    r"(?:has\s+been|was|is)\s+"
    r"(?:added|issued|dictated|appended|made)",
    flags=re.IGNORECASE,
)

# Decision C1: future / conditional language means the sentence is
# an announcement available at report signing and must be preserved.
FUTURE_CONDITIONAL_RE = re.compile(
    r"\b(?:will|would|shall|can|could|may|might|"
    r"to\s+follow|forthcoming|once|upon|pending|when|if|until|await\w*)\b",
    flags=re.IGNORECASE,
)

ANNOUNCEMENT_RE = re.compile(
    r"\b(?:will|shall)\s+(?:be\s+)?"
    r"(?:follow|issued|dictated|provided|sent|added|appended|forthcoming|rendered)\b"
    r"|\bto\s+follow\b"
    r"|\bforthcoming\b",
    flags=re.IGNORECASE,
)

HEADER_PREFIX_RE = re.compile(r"[ \t]*(?:[A-Z][A-Z/&-]*[ \t]+){1,2}")

REPORT_START_HEADER_RE = re.compile(
    r"^[ \t]*(?:EXAMINATION|EXAM|INDICATION|CLINICAL[ \t]+HISTORY|HISTORY"  # guard:allow
    r"|REASON[ \t]+FOR[ \t]+(?:EXAMINATION|EXAM|STUDY))[ \t]*:",  # guard:allow
    flags=re.MULTILINE,
)

ANNOUNCEMENT_WINDOW = 200
TOP_BLOCK_MAX_WORDS = 20
MAX_REMOVAL_PASSES = 10


def normalize_unicode_whitespace(text: str) -> str:
    """Normalise non-ASCII whitespace while preserving line structure.

    Decision C1 requires Unicode space characters to become regular spaces
    and Unicode line separators to become newline characters.

    Parameters
    ----------
    text:
        Original report text.

    Returns
    -------
    str
        Text with Unicode whitespace normalised.
    """
    text = UNICODE_SPACE_RE.sub(" ", text)
    text = UNICODE_NEWLINE_RE.sub("\n", text)
    return text


def first_sentence_after(text: str, start: int) -> str:
    window = text[start:start + ANNOUNCEMENT_WINDOW]
    paragraph_end = window.find("\n\n")
    if paragraph_end != -1:
        window = window[:paragraph_end]
    dot = window.find(".")
    return window if dot == -1 else window[:dot + 1]


def is_announcement(label: str, text: str, body_start: int) -> bool:
    return bool(ANNOUNCEMENT_RE.search(label + " " + first_sentence_after(text, body_start)))


def header_line_start(text: str, position: int) -> tuple[int, str]:
    line_start = text.rfind("\n", 0, position) + 1
    prefix = text[line_start:position]
    if prefix and HEADER_PREFIX_RE.fullmatch(prefix):
        return line_start, prefix
    return position, ""


def find_addendum_cut_position(
    text: str,
    rule: str = "R2",
) -> int | None:
    """Return the earliest valid inline-addendum header position.

    Parameters
    ----------
    text:
        Report text after Unicode whitespace normalisation.
    rule:
        "R2" removes all valid addendum headers, including
        attending-review blocks.
        "R1" keeps attending-review blocks.

    Returns
    -------
    int | None
        Character offset at which the report should be truncated,
        or None when no valid header is found.
    """
    if rule not in VALID_RULES:
        raise ValueError(
            f"Unknown cleaning rule {rule!r}. "
            f"Expected one of {sorted(VALID_RULES)}."
        )

    candidates: list[int] = []

    # Record every colon-style addendum header, even when R1 later
    # decides not to cut it. This prevents the paragraph-header rule
    # from reclassifying the same header as a no-colon header.
    colon_header_positions: set[int] = set()

    for match in ADDENDUM_COLON_HEADER_RE.finditer(text):
        position = match.start()
        colon_header_positions.add(position)

        label = match.group(1) or ""
        position, prefix = header_line_start(text, position)

        if rule == "R1" and "ATTENDING" in (prefix + label).upper():
            continue

        if is_announcement(label, text, match.end()):
            continue

        candidates.append(position)

    for match in ADDENDUM_PARAGRAPH_HEADER_RE.finditer(text):
        position = match.start(1)

        # Decision C1: the uppercase paragraph rule applies only when
        # no colon-style header starts at the same position.
        if position in colon_header_positions:
            continue

        if is_announcement("", text, match.end(1)):
            continue

        candidates.append(position)

    if not candidates:
        return None

    return min(candidates)


def find_addendum_removal_span(
    text: str,
    rule: str = "R2",
) -> tuple[int, int] | None:
    start = find_addendum_cut_position(text, rule=rule)
    if start is None:
        return None
    if len(text[:start].split()) < TOP_BLOCK_MAX_WORDS:
        line_end = text.find("\n", start)
        if line_end != -1:
            header = REPORT_START_HEADER_RE.search(text, line_end + 1)
            if header is not None:
                return start, header.start()
    return start, len(text)


def remove_existing_addendum_references(text: str) -> str:
    """Remove sentences that refer to an already-existing addendum.

    Future or conditional announcements are preserved because they
    represent information available at report signing.
    """
    matches = list(EXISTING_ADDENDUM_REFERENCE_RE.finditer(text))

    if not matches:
        return text

    spans_to_remove: list[tuple[int, int]] = []

    for match in matches:
        open_paren = text.rfind("(", 0, match.start())
        close_before = text.rfind(")", 0, match.start())
        close_paren = text.find(")", match.end())
        if (
            open_paren != -1
            and open_paren > close_before
            and close_paren != -1
            and close_paren - open_paren <= 120
            and "\n\n" not in text[open_paren:close_paren]
        ):
            if FUTURE_CONDITIONAL_RE.search(text[open_paren:close_paren + 1]):
                continue
            start = open_paren
            while start > 0 and text[start - 1] in " \t":
                start -= 1
            spans_to_remove.append((start, close_paren + 1))
            continue

        # Sentence boundary: previous "." to next ".".
        sentence_start = text.rfind(".", 0, match.start())
        sentence_start = 0 if sentence_start == -1 else sentence_start + 1

        sentence_end = text.find(".", match.end())
        sentence_end = len(text) if sentence_end == -1 else sentence_end + 1

        sentence = text[sentence_start:sentence_end]

        # Preserve announcements about a future / conditional addendum.
        if FUTURE_CONDITIONAL_RE.search(sentence):
            continue

        spans_to_remove.append((sentence_start, sentence_end))

    if not spans_to_remove:
        return text

    # Merge overlapping spans before removing them.
    spans_to_remove.sort()

    merged: list[tuple[int, int]] = []

    for start, end in spans_to_remove:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))

    parts: list[str] = []
    cursor = 0

    for start, end in merged:
        parts.append(text[cursor:start])
        cursor = end

    parts.append(text[cursor:])

    return "".join(parts)


def clean_report_text(
    text: str,
    rule: str = "R2",
) -> tuple[str, bool]:
    """Clean one radiology report according to Decision C1.

    Parameters
    ----------
    text:
        Original radiology report text.
    rule:
        Cleaning rule: "R1" (provisional) or "R2" (alternative to test).
        The default "R2" is kept for backwards compatibility only.

    Returns
    -------
    tuple[str, bool]
        text_clean:
            Cleaned report text.
        addendum_only_report:
            True when cleaning removes addendum-related content and fewer
            than 20 words remain.

    Notes
    -----
    The cleaned text transformation is deterministic and idempotent.
    The addendum_only_report flag describes whether the current cleaning
    operation removed content and left fewer than 20 words, so the flag
    is defined relative to the original input. The function is independent
    of the outcome and split assignment.
    """
    if rule not in VALID_RULES:
        raise ValueError(
            f"Unknown cleaning rule {rule!r}. "
            f"Expected one of {sorted(VALID_RULES)}."
        )

    text_clean = normalize_unicode_whitespace(text)

    content_was_removed = False

    for _ in range(MAX_REMOVAL_PASSES):
        span = find_addendum_removal_span(text_clean, rule=rule)
        if span is None:
            break
        start, end = span
        text_clean = text_clean[:start] + text_clean[end:]
        content_was_removed = True

    text_before_reference_removal = text_clean

    text_clean = remove_existing_addendum_references(text_clean)

    if text_clean != text_before_reference_removal:
        content_was_removed = True

    text_clean = text_clean.rstrip()

    addendum_only_report = (
        content_was_removed
        and len(text_clean.split()) < 20
    )

    return text_clean, addendum_only_report