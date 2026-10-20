"""Text-derived features F2 to F5 from the cleaned report text (handover section 2b).

Implemented here (all fixed rules: nothing is learned from data, so nothing can leak in from
validation or test)
------------------------------------------------------------------------------------------
F2  number of core sections and ``weak_struct``                  (headers: ``addenda.sections``)
F3  comparison category from the COMPARISON(S) section            (EDA 6.5)
F4  six language-family flags and their count                     (EDA 7.1)
F5  planned-marker flags: announcement, comparison pending,
    BI-RADS 0 / incomplete, prior-film retrieval                  (EDA 5.3d, 6.5, 7.3b; C7 sections 2.8, 2.9, 5.1)

F1 (relative length) needs a train-only lookup and lives in ``addenda.relative_length``.

Status of the features
----------------------
They are computed from ``text_clean`` (rule C1-v2.3, R1 main, R2 for the sensitivity analysis). The cleaning
rule C1-v2.3 and decision C3 are final, so the features are final (``provisional`` = 0). Every output
carries ``text_rule``, ``rules_version`` and the ``provisional`` flag.

Roles of the F5 flags
-----------------------------------
They are descriptive and sensitivity variables. They may be predictors under the reference outcome
``has_addendum`` and under the exploratory outcome c1, always with an ablation; under the exploratory
outcome c3 they partly define the label and must never be used as predictors.

Pattern engine
--------------
The EDA applied the patterns with Arrow (RE2), which treats ``\\b``, ``\\w``, ``\\d`` and ``\\s`` as
ASCII. Python's ``re.ASCII`` flag gives the same behaviour, so the counts can be compared with the EDA.

Known limitations of the family patterns (fixed by the EDA; changing them is a new pattern version):
multi-word phrases are written with literal spaces, and report text is hard-wrapped at about 80 characters,
so a phrase that is split by a line break is not found; the recommendation pattern accepts "follow-up" and
"followup" but not "follow up" written as two words. ``normalised_flags`` measures how many reports these two
limits affect (QA only, not a feature).

Constraints: pure functions, no file access, no outcome, no split; the text is never printed or stored.

See:
    docs/data_preparation_handover.md  (section 2b)
    docs/decision_records/decision_record_C3_section_extraction.md
    docs/decision_records/decision_record_C7_outcome_definition.md  (sections 2.8, 2.9, 5.1)
"""

from __future__ import annotations

import re

from addenda.sections import SECTIONS_VERSION, profile_sections
from addenda.text import ADDENDUM_COLON_HEADER_RE, FUTURE_CONDITIONAL_RE

TEXT_FEATURES_VERSION = "F2-F5-v2"

# Set to False after the team accepted the final cleaning rule (C1-v2.3) and decision C3 (2026-10-19).
PROVISIONAL = False

# F4 and F5 patterns were run by the EDA with the Arrow (RE2) engine, where \b, \w, \d and \s are ASCII only;
# re.ASCII gives the same meaning. The F3 patterns were run with Python's own engine (Unicode semantics), so
# they are compiled without re.ASCII. Both only differ on text with non-ASCII letters next to a matched word.
_FLAGS = re.IGNORECASE | re.ASCII
_FLAGS_PYTHON = re.IGNORECASE

# --- F3: comparison category -----------------------------------------------------------------------

COMPARISON_CATEGORIES: tuple[str, ...] = (
    "pending",
    "outside",
    "none",
    "prior_referenced",
    "empty_section",
    "no_section",
)

# Priority order of the EDA (6.5): pending, outside, none, otherwise prior referenced.
_PENDING_RE = re.compile(
    r"not\s+available|unavailable|pending|will\s+be|to\s+follow|requested|not\s+yet", _FLAGS_PYTHON)
_OUTSIDE_RE = re.compile(r"\boutside\b", _FLAGS_PYTHON)
_NONE_RE = re.compile(r"\bnone\b|\bno\s+(?:prior|previous|comparison|relevant)|\bN/?A\b", _FLAGS_PYTHON)


def comparison_category(comparison_text: str | None) -> str:
    """F3: category of the comparison section text (None = the report has no comparison section).

    ``pending`` means the comparison was not possible at signing (not available, pending, to follow ...);
    ``none`` means no prior study exists; ``prior_referenced`` is any other non-empty content.
    """
    if comparison_text is None:
        return "no_section"
    if not comparison_text:
        return "empty_section"
    if _PENDING_RE.search(comparison_text):
        return "pending"
    if _OUTSIDE_RE.search(comparison_text):
        return "outside"
    if _NONE_RE.search(comparison_text):
        return "none"
    return "prior_referenced"


# --- F4: language families -------------------------------------------------------------------------

# Patterns of EDA 7.1 (fixed, a priori; no negation handling, so "no evidence of ..." still counts).
LANGUAGE_FAMILY_PATTERNS: dict[str, str] = {
    "recommendation": (
        r"\brecommend\w*|\bis advised\b|\bfurther evaluation\b"
        r"|\bfollow-?up (?:imaging|ct|mri?|ultrasound|exam\w*|stud\w*)"
    ),
    "preliminary_read": r"\bpreliminary\b|\bwet read\b|\bresident\b|\bdiscrepan\w*",
    "hedging": (
        r"\b(?:possibl\w*|probabl\w*|may represent|cannot (?:be )?exclud\w*|can ?not be excluded"
        r"|not excluded|questionabl\w*|equivocal|indeterminate|uncertain\w*|differential)\b"
    ),
    "technical_limitation": (
        r"\blimited\b|\bsuboptimal\w*|\bmotion artifact\w*|\bdegraded\b|\bnon-?diagnostic\b"
        r"|\bincomplete\w*|\bpoor(?:ly)? (?:visuali\w*|quality)"
    ),
    "clinical_correlation": r"\bclinical(?:ly)? correlat\w*|\bcorrelation with\b",
    "communication": (
        r"\bdiscussed with\b|\bcommunicated\b|\bnotified\b|\bpaged\b|\btelephon\w*|\bspoke with\b|\brelayed\b"
    ),
}

LANGUAGE_FAMILIES: tuple[str, ...] = tuple(LANGUAGE_FAMILY_PATTERNS)

_LANGUAGE_RES = {name: re.compile(pattern, _FLAGS) for name, pattern in LANGUAGE_FAMILY_PATTERNS.items()}

_WRAP_RE = re.compile(r"[ \t]*\n[ \t]*")
_FOLLOW_UP_RE = re.compile(r"\bfollow up\b", _FLAGS)


def language_flags(text: str) -> dict[str, int]:
    """F4: 1 if the family pattern occurs anywhere in the text, else 0 (one flag per family)."""
    return {name: int(regex.search(text) is not None) for name, regex in _LANGUAGE_RES.items()}


def normalised_flags(text: str) -> dict[str, int]:
    """QA only: the F4 flags after joining hard-wrapped lines and writing "follow up" as "follow-up".

    The difference to ``language_flags`` measures reports where a phrase is split by a line break or where
    "follow up" is written as two words. It is a diagnostic of the fixed patterns, not a feature.
    """
    return language_flags(_FOLLOW_UP_RE.sub("follow-up", _WRAP_RE.sub(" ", text)))


# --- F5: planned markers ---------------------------------------------------------------------------

_ADDENDUM_STEM_RE = re.compile(r"\baddend", _FLAGS)  # guard:allow lowercase stem, pattern only
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n[ \t]*\n")

# BI-RADS followed within 20 characters (same line) by 0 or "incomplete" (EDA 7.3b, C7 section 2.9).
_BIRADS0_RE = re.compile(r"bi-?rads[^\n]{0,20}?(?:\b0\b|incomplete)", _FLAGS)

# A statement that prior or outside films will be requested or retrieved (EDA 7.3b, C7 section 2.9).
_PRIOR_RETRIEVAL_RE = re.compile(
    r"\b(?:will|to)\s+(?:attempt\s+to\s+)?(?:obtain|retriev\w*|request)\w*[^.]{0,60}\b(?:prior|outside|previous|old)\b"
    r"|department will attempt",
    _FLAGS,
)


def paragraphs(text: str) -> list[str]:
    """Hard-wrapped lines joined into paragraphs (blocks separated by blank lines), as in EDA 5.3b."""
    text = text.replace("\r\n", "\n")
    return [
        " ".join(line.strip() for line in block.splitlines()).strip()
        for block in _PARAGRAPH_SPLIT_RE.split(text)
        if block.strip()
    ]


def _blank_attending_header(match: re.Match) -> str:
    if "ATTENDING" in (match.group(1) or "").upper():
        return " " * len(match.group(0))
    return match.group(0)


def addendum_announced(text: str) -> bool:
    """F5: a sentence that mentions an addendum and uses future or conditional wording (C7 section 5.1).

    Hard-wrapped lines are joined first, so a sentence split by a line break is still one sentence.
    The future / conditional pattern is the one of decision C1 (``addenda.text.FUTURE_CONDITIONAL_RE``).
    Sentences that refer to an addendum that already exists were removed by the cleaning rule, so what
    is left here was written at signing (an announcement), not added later.
    The header of an attending-review block that rule R1 keeps ("addendum" + a label with "attending" +
    colon, the exception of ``addenda.text``) names the block and announces nothing, so it is blanked first.
    """
    if "addend" not in text.lower():     # fast path: the stem is a necessary condition
        return False
    text = ADDENDUM_COLON_HEADER_RE.sub(_blank_attending_header, text)
    if "addend" not in text.lower():
        return False
    for paragraph in paragraphs(text):
        for sentence in _SENTENCE_SPLIT_RE.split(paragraph):
            if _ADDENDUM_STEM_RE.search(sentence) and FUTURE_CONDITIONAL_RE.search(sentence):
                return True
    return False


def birads0_or_incomplete(text: str) -> bool:
    """F5: BI-RADS 0 / incomplete."""
    return _BIRADS0_RE.search(text) is not None


def prior_film_retrieval(text: str) -> bool:
    """F5: the report says that prior or outside images will be obtained, retrieved or requested."""
    return _PRIOR_RETRIEVAL_RE.search(text) is not None


# --- everything for one report ---------------------------------------------------------------------

# Feature columns written by the preparation script, in this order, with the kind of value.
FEATURE_COLUMNS: dict[str, str] = {
    "n_core_sections": "int8",
    "weak_struct": "int8",
    "impression_missing": "int8",
    "section_input_source": "string",
    "comparison_category": "string",
    **{f"lang_{name}": "int8" for name in LANGUAGE_FAMILIES},
    "n_language_families": "int8",
    "marker_announced": "int8",
    "marker_comparison_pending": "int8",
    "marker_birads0": "int8",
    "marker_prior_retrieval": "int8",
    "marker_any": "int8",
}

# Counts that only appear in the QA summary (never per-report outputs).
DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    "has_any_header",
    "impression_empty",
    "impression_stops_at_other_header",
    "has_repeated_section",
    *(f"normalised_extra_{name}" for name in LANGUAGE_FAMILIES),
)


def analyse_text(text: str) -> tuple[dict, dict]:
    """All F2 to F5 values and the QA diagnostics of one cleaned report text.

    Returns ``(features, diagnostics)``. ``features`` has exactly the keys of ``FEATURE_COLUMNS`` and
    ``diagnostics`` the keys of ``DIAGNOSTIC_COLUMNS``. Nothing of the text is returned.
    """
    profile = profile_sections(text)
    category = comparison_category(profile.comparison_text)
    language = language_flags(text)
    announced = int(addendum_announced(text))
    pending = int(category == "pending")
    birads0 = int(birads0_or_incomplete(text))
    retrieval = int(prior_film_retrieval(text))
    features = {
        "n_core_sections": profile.n_core_sections,
        "weak_struct": int(profile.weak_struct),
        "impression_missing": int(profile.impression_missing),
        "section_input_source": profile.input_source,
        "comparison_category": category,
        **{f"lang_{name}": value for name, value in language.items()},
        "n_language_families": sum(language.values()),
        "marker_announced": announced,
        "marker_comparison_pending": pending,
        "marker_birads0": birads0,
        "marker_prior_retrieval": retrieval,
        "marker_any": int(bool(announced or pending or birads0 or retrieval)),
    }
    normalised = normalised_flags(text)
    diagnostics = {
        "has_any_header": int(profile.n_headers > 0),
        "impression_empty": int(profile.impression_empty),
        "impression_stops_at_other_header": int(profile.impression_stops_at_other_header),
        "has_repeated_section": int(profile.repeated_sections > 0),
        **{f"normalised_extra_{name}": int(normalised[name] == 1 and language[name] == 0) for name in LANGUAGE_FAMILIES},
    }
    return features, diagnostics


def analyse_many(texts) -> tuple[dict, dict]:
    """``analyse_text`` for a sequence of texts; the result is one list per column, in the order of the texts.

    A plain module-level function, so that worker processes can import and run it.
    """
    features: dict = {name: [] for name in FEATURE_COLUMNS}
    diagnostics: dict = {name: [] for name in DIAGNOSTIC_COLUMNS}
    for text in texts:
        row, diag = analyse_text(text)
        for name in features:
            features[name].append(row[name])
        for name in diagnostics:
            diagnostics[name].append(diag[name])
    return features, diagnostics


__all__ = [
    "COMPARISON_CATEGORIES",
    "DIAGNOSTIC_COLUMNS",
    "FEATURE_COLUMNS",
    "LANGUAGE_FAMILIES",
    "LANGUAGE_FAMILY_PATTERNS",
    "PROVISIONAL",
    "SECTIONS_VERSION",
    "TEXT_FEATURES_VERSION",
    "addendum_announced",
    "analyse_many",
    "analyse_text",
    "birads0_or_incomplete",
    "comparison_category",
    "language_flags",
    "normalised_flags",
    "paragraphs",
    "prior_film_retrieval",
]