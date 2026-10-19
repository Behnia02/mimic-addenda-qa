#!/usr/bin/env python3
"""Build the canonical local dataset for the MIMIC-IV radiology addenda thesis.

Version 1.1.7-B-reviewed — BCR-10 (small-cell rule): no small cell, shown or derivable, in the link
statistics of the build summary. The reasons why candidate links are excluded are pooled
(`pool_small_cells`). `orphan_addenda` and `requested_link_note_ids_found` stay out of the summary,
and `addenda_without_valid_parent` (all addenda minus valid pairs) replaces the orphan count.
No data column and no row changes.

Version 1.1.6-B-reviewed — BCR-6: `approx_exam_year` uses the midpoint of the 3-year anchor
window instead of its start year (≈ 1 year too early before; data-quality log G11).
BCR-3 (decision record C7): adds the outcome columns
`addendum_pathology_correlation` (type A, frozen rule on the addendum text) and
`has_unplanned_addendum` (c1). The addendum text is only read to derive these two integer
flags; it is never stored, printed or logged. `has_addendum` remains the reference outcome.

Version 1.1.5-B-reviewed — BCR-1/BCR-2 corrections:
- Recode unknown admission language ('?') separately from non-English.
- Remove obsolete inline-addendum indicators from the build schema.
- Preserve raw report text; C1 cleaning remains a separate preparation step.

Version 1.1 — extends v1.0 with the decisions from the Data Understanding
notebook (notebooks/exploration/00_data_understanding.ipynb) and the analysis
specification (docs/analysis_specification.md). Section references such as
"(DU 7.4)" point to the notebook chapter that motivates a decision.

The script:
1. Reconstructs parent-report/addendum links from radiology_detail and reshapes
   the exam lines (main exam = first *regular* exam line, line classification,
   draft modality grouping).
2. Validates structural RR -> AR links using radiology (incl. reference
   breakdown of invalid links, orphan addenda and the note_seq agreement).
3. Loads patient and admission context (incl. fairness attributes and the
   timestamps needed for exam-time care-setting features).
4. Writes one local Parquet row per original RR report with
   - the raw report text, preserved without inline-addendum detection or cleaning,
   - the structurally linked primary outcome,
   - derived features known at report time.
5. Writes an aggregate-only JSON build summary including the column roles
   (feature / sensitivity / fairness / excluded).

Paths come from the team config (config.yaml via addenda.config.load_config);
data therefore always stays outside the repository.

This script does not create train/validation/test partitions; that is done in
02_audit_and_split.py (the patient-level hash split does not depend on this file's
columns, so re-building does not change the split).

Privacy:
- dataset.parquet contains restricted text and identifiers and must remain local.
- modality_map_draft.json contains exam catalogue names and suppressed counts only
  (review template for config/modality_map.json).
- build_summary.json contains aggregate counts only.

Usage from the repository root (environment activated):
    python scripts/01_build_dataset.py

Optional smoke test (first N chunks of radiology only; checks are relaxed):
    set BUILD_DEBUG_MAX_CHUNKS=3        (Windows)
    export BUILD_DEBUG_MAX_CHUNKS=3     (macOS)
"""

from __future__ import annotations

import csv
import json
import os
import platform
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from addenda.config import load_config
from addenda.outcomes import OUTCOMES_VERSION, pathology_correlation, unplanned_addendum


SCRIPT_VERSION = "1.1.7-B-reviewed"

# ---------------------------------------------------------------------------
# Paths (team config) and runtime options
# ---------------------------------------------------------------------------

CFG = load_config()
REPO_ROOT = Path(__file__).resolve().parents[1]

CHUNK_SIZE = int(os.environ.get("BUILD_CHUNK_SIZE", "200000"))
DEBUG_MAX_CHUNKS = int(os.environ.get("BUILD_DEBUG_MAX_CHUNKS", "0"))


def resolve_source(base: Path, subfolder: str, stem: str) -> Path:
    """Find a source file under the configured folder.

    Accepts both config styles (base = mimic-data/ or base = mimic-data/<subfolder>/)
    and both extracted (.csv, team guide) and compressed (.csv.gz) files.
    """
    candidates = [
        base / subfolder / f"{stem}.csv",
        base / subfolder / f"{stem}.csv.gz",
        base / f"{stem}.csv",
        base / f"{stem}.csv.gz",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit(
        f"ERROR: {stem}.csv(.gz) not found under {base} "
        f"(checked with and without '{subfolder}/')."
    )


RADIOLOGY = resolve_source(CFG.mimic_note, "note", "radiology")
DETAIL = resolve_source(CFG.mimic_note, "note", "radiology_detail")
PATIENTS = resolve_source(CFG.mimic_iv, "hosp", "patients")
ADMISSIONS = resolve_source(CFG.mimic_iv, "hosp", "admissions")

OUT_DIR = Path(CFG.processed)
OUT_DATASET = OUT_DIR / "dataset.parquet"
OUT_SUMMARY = OUT_DIR / "build_summary.json"
OUT_MODALITY_DRAFT = OUT_DIR / "modality_map_draft.json"

# Reviewed mapping (exam_name -> modality_group). Lives in the repo as JSON (CSV files are
# blocked by .gitignore / leak guard); contains only catalogue names, no patient data.
# If absent, the rule-based draft below is used.
MODALITY_MAP = REPO_ROOT / "config" / "modality_map.json"
MODALITY_GROUPS = ["xray", "ct", "mr", "ultrasound", "mammography", "fluoroscopy",
                   "nuclear_medicine", "intervention", "other", "unknown"]

# ---------------------------------------------------------------------------
# Frozen analysis decisions
# ---------------------------------------------------------------------------

PATIENT_COLUMNS = ["gender", "anchor_age", "anchor_year", "anchor_year_group"]
ADMISSION_COLUMNS = [
    "admittime", "dischtime", "edregtime", "edouttime",
    "admission_type", "admission_location",
    "insurance", "language", "marital_status", "race",
]
ADMISSION_TIME_COLUMNS = ["admittime", "dischtime", "edregtime", "edouttime"]
EXAM_JOIN_SEPARATOR = " | "
AGE_CAP = 91                  # MIMIC de-identification cap (DU 5.2, 5.3)
SHORT_REPORT_WORDS = 20       # DU 7.1
MIN_CELL = 10                 # suppression threshold for shared counts

# Exam line classification (DU 3.3d)
DEIDENTIFIED_RE = r"^_+$"
MODIFIER_RE = r"^\s*-\s*\w"
SEDATION_PATTERN = "SEDATION"

# admission_type grouping (DU 6.2)
ADMISSION_TYPE_GROUPS = {
    "EW EMER.": "emergency",
    "DIRECT EMER.": "emergency",
    "URGENT": "urgent",
    "ELECTIVE": "elective_surgical",
    "SURGICAL SAME DAY ADMISSION": "elective_surgical",
    "EU OBSERVATION": "observation",
    "OBSERVATION ADMIT": "observation",
    "DIRECT OBSERVATION": "observation",
    "AMBULATORY OBSERVATION": "observation",
}

# Column roles — what may enter a model (analysis specification §3; DU 8.3)
COLUMN_ROLES = {
    "key": ["note_id", "subject_id", "hadm_id"],
    "outcome": ["has_addendum"],
    "outcome_sensitivity": ["has_unplanned_addendum"],   # c1: exploratory until the manual audit (C7, K1)
    "feature": [
        # text: only a cleaned text from the later preparation step may be used
        "main_exam_name", "modality_group", "n_regular_exam_lines",
        "combined_exam", "interventional", "main_exam_unknown",
        "age_at_report",
        "exam_hour",
    ],
    "sensitivity_only": [
        "has_hadm_id", "exam_during_stay", "exam_in_ed",
        "has_ed_timestamps", "exam_before_admission",
        "exam_within_24h_before_admission",
        "admission_type_group", "admission_location",
    ],
    "fairness_only": [
        "gender", "race_group", "insurance", "language_group", "marital_status",
    ],
    "descriptive_only": [
        "anchor_year_group", "years_from_anchor", "approx_exam_year",
        "text_n_chars", "text_n_words", "short_report",  # raw-text values; recalculate after cleaning
    ],
    "excluded": [
        "text",                      # raw text contains inline addenda (leakage) → clean first
        "charttime",                 # date-shifted; only derived fields are used
        "exam_weekday",              # date shifting does not preserve the real weekday
        "n_addenda",                 # outcome
        "addendum_pathology_correlation",  # type A: derived from the addendum text; descriptive / audit only, never a model input
        "exam_name_line1", "exam_names_all", "exam_code_line1", "exam_codes_all",
        "main_exam_code",            # catalogue code of the main exam; main_exam_name is the feature
        "n_exam_lines", "n_exam_codes_unique",
        "has_billing_modifier", "has_sedation_line",
        "cpt_code_primary", "cpt_codes_all", "n_cpt_code_rows", "has_cpt",
        "admission_type",            # ungrouped; grouped version is sensitivity-only
        "race", "language",          # raw versions of grouped fairness attributes
        "has_exam_name",
    ],
}


def log(message: str) -> None:
    print(message, flush=True)


def set_large_csv_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def read_header(path: Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0).columns)


def clean_str(series: pd.Series) -> pd.Series:
    """Trim strings and convert blank strings to pandas missing values."""
    return series.astype("string").str.strip().replace("", pd.NA)


def recode_language_group(language: pd.Series) -> pd.Series:
    """Group recorded language without treating '?' as non-English."""
    language = clean_str(language).str.upper()

    return pd.Series(
        np.select(
            [
                language.isna().to_numpy(dtype=bool),
                language.eq("?").fillna(False).to_numpy(dtype=bool),
                language.eq("ENGLISH").fillna(False).to_numpy(dtype=bool),
            ],
            ["missing", "unknown", "english"],
            default="non_english",
        ),
        index=language.index,
        dtype="string",
    )


def unique_in_order(values: Iterable[object]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if pd.isna(value):
            continue
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


def join_unique(values: Iterable[object]) -> object:
    result = unique_in_order(values)
    return EXAM_JOIN_SEPARATOR.join(result) if result else pd.NA


def suppress(n: int) -> str:
    return str(n) if n >= MIN_CELL else f"<{MIN_CELL}"


LANGUAGE_GROUPS = ("english", "non_english", "unknown", "missing", "no_admission")


def suppress_category_counts(counts: dict) -> dict:
    """Suppress counts < MIN_CELL, plus the next-smallest cell if only one was hidden.

    The categories partition all eligible rows and that total is published, so a
    single hidden cell could be recovered by subtraction. Hiding the two smallest
    cells (when any cell is small) removes that route.
    """
    values = {str(k): int(v) for k, v in counts.items()}
    hidden = {k for k, v in values.items() if 0 < v < MIN_CELL}
    if len(hidden) == 1:
        rest = [k for k, v in values.items() if k not in hidden and v > 0]
        if rest:
            hidden.add(min(rest, key=lambda k: values[k]))
    return {k: (f"<{MIN_CELL}" if k in hidden else str(v)) for k, v in sorted(values.items())}


POOLED_LABEL = "pooled_small_cells"


def pool_small_cells(counts: dict) -> tuple[dict, list]:
    """Counts for a breakdown whose total is published, without derivable small cells.

    Cells < MIN_CELL are pooled into one category together with the two smallest remaining
    cells. The pooled sum then contains at least two unknown values >= MIN_CELL, so neither
    the pooled sum nor the published total lets anyone recover a small cell or narrow it
    down. Returns the published counts and the names of the pooled categories.
    """
    values = {str(k): int(v) for k, v in counts.items() if int(v) > 0}
    small = [k for k, v in values.items() if v < MIN_CELL]
    if not small:
        return {k: str(v) for k, v in sorted(values.items())}, []
    rest = sorted((k for k in values if k not in small), key=lambda k: values[k])
    pooled = small + rest[:2]
    published = {k: str(v) for k, v in values.items() if k not in pooled}
    pooled_sum = sum(values[k] for k in pooled)
    published[POOLED_LABEL] = str(pooled_sum) if pooled_sum >= MIN_CELL else f"<{MIN_CELL}"
    return dict(sorted(published.items())), sorted(pooled)


# Link statistics that are computed but never written to the build summary (BCR-10). Each one,
# combined with numbers that are published, would reveal a count below MIN_CELL:
#   addenda in radiology - valid pairs - orphan_addenda  = addenda whose parent is missing;
#   (requested - found note IDs) together with the number of excluded links gives the sum of
#   the two smallest exclusion reasons.
PRIVATE_LINK_STATS = ("orphan_addenda", "requested_link_note_ids_found")


def publish_link_stats(link_stats: dict) -> dict:
    """Link statistics for the build summary, without the private ones (BCR-10)."""
    return {key: value for key, value in link_stats.items() if key not in PRIVATE_LINK_STATS}


def publish_excluded_reasons(reasons: dict) -> dict:
    """Why candidate links were excluded, for the build summary, without derivable small cells (BCR-10).

    The summary also publishes the number of candidate links and of valid pairs, so anyone can
    compute the total number of excluded links. Reasons with cases are therefore pooled with
    `pool_small_cells`, and reasons without a single case are listed by name. The pooled cell
    equals that total, so it adds nothing; the other link statistics that would narrow it down
    are kept out of the summary by `publish_link_stats`.
    """
    counts, pooled = pool_small_cells(reasons)
    return {
        "excluded_reason_counts": counts,
        "excluded_reason_pooled_categories": pooled,
        "excluded_reason_zero_categories": sorted(k for k, v in reasons.items() if int(v) == 0),
    }


# ---------------------------------------------------------------------------
# Step 1: radiology_detail -> links and exam metadata
# ---------------------------------------------------------------------------


def classify_lines(name: pd.Series) -> pd.Series:
    """Line kind of an exam line (DU 3.3d): exam / billing_modifier / sedation / deidentified."""
    name = name.fillna("")
    kind = np.select(
        [
            name.str.fullmatch(DEIDENTIFIED_RE).fillna(False).to_numpy(dtype=bool),
            name.str.match(MODIFIER_RE).fillna(False).to_numpy(dtype=bool),
            name.str.upper().str.contains(SEDATION_PATTERN, regex=False).fillna(False).to_numpy(dtype=bool),
        ],
        ["deidentified", "billing_modifier", "sedation"],
        default="exam",
    )
    return pd.Series(kind, index=name.index, dtype="string")


INTERVENTION_KEYS = [
    "BX", "BIOPSY", "BIOSPY", "DRAIN", "CATH", "PICC", "TUNNELED", "PLCT",
    "PLACEMENT", "PLACMENT", "GUID", "ASPIRAT", "EMBOLI", "EMBO", "ANGIO",
    "A-GRAM", "FISTULOGRAM", "PARACENTESIS", "THORACENTESIS", "NEPHROSTOMY",
    "STENT", "NJX", "INJECTION", "EXCH", "EXCHANGE", "REPLACE", "REPOSITION",
    "CHG ", "INSERT", "REMOVE", "PTA ", "PUNC", "PUNCTURE", "FISTULA",
    "IVC FILTER", "INTERUP IVC", "TIPS", "ENDOVAS", "PLEURAL ASP", "THROMB",
    "FNA ", "AMNIOCENTESIS", "EPIDURAL", "INJ ", "CONVERT G",
]

MAMMOGRAPHY_RE = re.compile(
    r"MAMMO|MAMMOG|DIG(?:ITAL)?\s+(?:SCREEN|DIAGNOSTIC)|"
    r"H DIGITAL|TOMO|CAD MAMMOGRAM"
)
ULTRASOUND_RE = re.compile(
    r"\bUS\b|U\.S\.|ULTRASOUND|DUPLEX|DOPPLER|\bVEN DUP\b|"
    r"(?:LOWER|UPPER) EXT VEINS|VENOUS DUP|CAROTID SERIES|"
    r"\bART DUP\b|FULL FETAL|FETAL BPP|\bOB F/U\b|"
    r"CARDIAC STRUCTURE/MORPH|AORTA AND BRANCHES|"
    r"SONOHYSTEROGRAM|GROIN, SOFT TISSUE"
)
FLUOROSCOPY_RE = re.compile(
    r"FLUORO|SWALLOW|ESOPHAG|BARIUM|\bUGI\b|ENEMA|"
    r"ERCP|POUCHOGRAM|TUBE CHECK|HYSTEROSALPINGOGRAM|DEFOGRAM|"
    r"CYSTOGRAM|GASTROGRAF"
)
NUCLEAR_MEDICINE_RE = re.compile(
    r"\bNM\b|NUCLEAR|\bPET\b|SPECT(?!ROSCOPY)|BONE SCAN|"
    r"RADIONUCL|GALLIUM|THALLIUM|\bV/Q\b"
)
XRAY_RE = re.compile(
    r"\bCXR\b|\bX-?RAY\b|\bRADIOGRAPH|\bVIEWS?\b|\bFILMS?\b|"
    r"CHEST|ABDOMEN|\bABD\b|PELVIS|SPINE|C-SPINE|L-SPINE|T-SPINE|"
    r"KNEE|HIP|HAND|FOOT|FEET|ANKLE|WRIST|SHOULDER|ELBOW|SKULL|"
    r"RIB|FEMUR|TIB|FINGER|TOE|HUMERUS|FOREARM|CLAVICLE|PATELLA|"
    r"HEEL|MANDIBLE|ORBIT|SCOLIOSIS|NECK SOFT TISSUES|"
    r"SKELETAL SURVEY|BONE DENS|SACRUM|COCCYX|SACRO-|PANOREX|"
    r"DENTAL|NASAL BONE|STERNUM|\bKUB\b"
)


def draft_modality(name: object) -> str:
    """Return a conservative draft modality from a controlled exam catalogue name.

    The result is only a review aid. A reviewed config/modality_map.json remains
    the authoritative mapping. Rule order matters: clear procedures take priority
    over the imaging modality used for guidance, while portable is treated as an
    acquisition context rather than an intervention.
    """
    if pd.isna(name) or re.fullmatch(DEIDENTIFIED_RE, str(name)):
        return "unknown"
    n = " ".join(str(name).upper().split())

    # These are diagnostic portable radiographs even though their names can
    # contain words such as LINE PLACEMENT or the abbreviation PORT.
    if n.startswith("CHEST") or "PORT CHEST" in n or re.search(r"\bCXR\b", n):
        return "xray"

    # Strong procedural signals precede CT/MR/US because those modalities may
    # merely provide guidance for an intervention (e.g. CT-guided biopsy).
    if any(key in n for key in INTERVENTION_KEYS):
        return "intervention"

    # Cross-sectional modalities. MRCP is MR; CTU is CT. Do not classify a
    # generic PRE-MRI screening radiograph as MR merely because it mentions MRI.
    if n.startswith(("MR ", "MRA ", "MRI ", "MRV ", "MRCP", "XMR ")):
        return "mr"
    if n.startswith(("CT ", "CTA ", "CTA,", "CTU ", "CTU(", "CTC ")) \
            or re.search(r"\b(?:CT|CTA|CTU)\b", n):
        return "ct"

    if MAMMOGRAPHY_RE.search(n):
        return "mammography"
    if ULTRASOUND_RE.search(n):
        return "ultrasound"
    if FLUOROSCOPY_RE.search(n):
        return "fluoroscopy"
    if NUCLEAR_MEDICINE_RE.search(n):
        return "nuclear_medicine"
    if XRAY_RE.search(n):
        return "xray"
    return "other"


MODALITY_RULE_SANITY_CASES = {
    "CHEST (PORTABLE AP)": "xray",
    "TRAUMA #3 (PORT CHEST ONLY)": "xray",
    "PELVIS (AP ONLY) PORT": "xray",
    "PORTABLE HEAD CT W/O CONTRAST": "ct",
    "CT HEAD W/O CONTRAST": "ct",
    "CT GUIDED NEEDLE PLACEMENT": "intervention",
    "MRCP (MR ABD W&W/OC)": "mr",
    "MRI BREAST BIL W &W/O C": "mr",
    "DIG SCREENING BILAT": "mammography",
    "LIVER OR GALLBLADDER US (SINGLE ORGAN) PORT": "ultrasound",
    "BILAT LOWER EXT VEINS": "ultrasound",
    "VEN DUP EXTEXT BIL (MAP/DVT)": "ultrasound",
    "PICC W/O PORT": "intervention",
}


def validate_draft_modality_rules() -> None:
    failures = {
        name: {"expected": expected, "observed": draft_modality(name)}
        for name, expected in MODALITY_RULE_SANITY_CASES.items()
        if draft_modality(name) != expected
    }
    if failures:
        raise RuntimeError(f"Draft modality rule sanity checks failed: {failures}")


def load_modality_map(main_names: pd.Series) -> tuple[dict, str]:
    """Return exam_name -> modality_group; prefer the reviewed map in the repo."""
    if MODALITY_MAP.is_file():
        content = json.loads(MODALITY_MAP.read_text(encoding="utf-8"))
        mapping = content["mapping"]
        invalid = sorted({group for group in mapping.values() if group not in MODALITY_GROUPS})
        if invalid:
            raise SystemExit(f"ERROR: {MODALITY_MAP.name} uses unknown groups: {invalid}. "
                             f"Allowed: {MODALITY_GROUPS}")
        unmapped = sorted(set(main_names.dropna().unique()) - set(mapping) - {"unknown"})
        if unmapped:
            log(f"  WARNING: {len(unmapped)} exam names are not in {MODALITY_MAP.name}; "
                "they get modality_group 'other'. Re-generate the draft and extend the map.")
            mapping = {**mapping, **{name: "other" for name in unmapped}}
        return mapping, "reviewed"
    names = main_names.dropna().unique()
    return {name: draft_modality(name) for name in names}, "draft_rule_based"


def read_detail() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    log("Step 1/4: reading radiology_detail, reconstructing links and exam lines ...")
    detail = pd.read_csv(
        DETAIL,
        usecols=["note_id", "field_name", "field_value", "field_ordinal"],
        dtype={"note_id": "string", "field_name": "string",
               "field_value": "string", "field_ordinal": "Int64"},
    )
    for column in ["note_id", "field_name", "field_value"]:
        detail[column] = clean_str(detail[column])
    detail = detail.sort_values(["note_id", "field_ordinal"], kind="stable", na_position="last")

    # --- links (unchanged from v1.0): each link is stored on both sides (DU 4.1)
    add_rows = detail.loc[detail["field_name"].eq("addendum_note_id"), ["note_id", "field_value"]] \
        .rename(columns={"note_id": "parent_id", "field_value": "addendum_id"})
    parent_rows = detail.loc[detail["field_name"].eq("parent_note_id"), ["note_id", "field_value"]] \
        .rename(columns={"note_id": "addendum_id", "field_value": "parent_id"})
    candidate_rows = pd.concat([add_rows, parent_rows], ignore_index=True)
    candidate_rows["parent_id"] = clean_str(candidate_rows["parent_id"])
    candidate_rows["addendum_id"] = clean_str(candidate_rows["addendum_id"])
    pairs = (candidate_rows.dropna(subset=["parent_id", "addendum_id"])
             .drop_duplicates(["parent_id", "addendum_id"]).reset_index(drop=True))

    # --- exam lines in wide format: one row per (note, line) (DU 3.3a)
    lines = (detail.loc[detail["field_name"].isin(["exam_name", "exam_code"]),
                        ["note_id", "field_ordinal", "field_name", "field_value"]]
             .drop_duplicates(["note_id", "field_ordinal", "field_name"])
             .set_index(["note_id", "field_ordinal", "field_name"])["field_value"]
             .unstack("field_name")
             .reset_index())
    lines.columns.name = None
    for column in ["exam_name", "exam_code"]:
        if column not in lines:
            lines[column] = pd.NA
    lines = lines.sort_values(["note_id", "field_ordinal"], kind="stable")
    lines["line_kind"] = classify_lines(lines["exam_name"])

    g = lines.groupby("note_id", sort=False)
    first_line = lines.drop_duplicates("note_id", keep="first").set_index("note_id")
    exam = pd.DataFrame({
        # Select both values from the same first metadata row. GroupBy.first()
        # would skip missing values independently and could create a false pair.
        "exam_name_line1": first_line["exam_name"],
        "exam_code_line1": first_line["exam_code"],
        "exam_names_all": g["exam_name"].agg(join_unique),
        "exam_codes_all": g["exam_code"].agg(join_unique),
        "n_exam_lines": g.size(),
        "n_exam_codes_unique": g["exam_code"].nunique(),
    })
    kinds = pd.crosstab(lines["note_id"], lines["line_kind"])
    for kind in ["exam", "billing_modifier", "sedation", "deidentified"]:
        if kind not in kinds:
            kinds[kind] = 0
    exam["n_regular_exam_lines"] = kinds["exam"]
    exam["has_billing_modifier"] = (kinds["billing_modifier"] > 0).astype("int8")
    exam["has_sedation_line"] = (kinds["sedation"] > 0).astype("int8")

    # main exam = first regular exam line; none -> "unknown" (DU 3.3d, 3.3e)
    first_regular = (lines.loc[lines["line_kind"].eq("exam")]
                     .drop_duplicates("note_id", keep="first")
                     .set_index("note_id"))
    exam["main_exam_name"] = first_regular["exam_name"]
    exam["main_exam_code"] = first_regular["exam_code"]
    exam = exam.reset_index().rename(columns={"index": "note_id"})
    exam["main_exam_unknown"] = exam["main_exam_name"].isna().astype("int8")
    exam["main_exam_name"] = exam["main_exam_name"].fillna("unknown")
    exam["combined_exam"] = (exam["n_regular_exam_lines"] >= 2).astype("int8")
    exam["has_exam_name"] = 1

    # CPT (kept for documentation, excluded as feature: timing unknown, DU 3.4)
    cpt = detail.loc[detail["field_name"].eq("cpt_code") & detail["field_value"].notna(),
                     ["note_id", "field_value"]]
    cg = cpt.groupby("note_id", sort=False)["field_value"]
    cpt_agg = pd.DataFrame({
        "cpt_code_primary": cg.first(),
        "cpt_codes_all": cg.agg(join_unique),
        "n_cpt_code_rows": cg.size(),
    }).reset_index()
    exam = exam.merge(cpt_agg, on="note_id", how="outer", validate="one_to_one")
    exam["has_cpt"] = exam["n_cpt_code_rows"].notna().astype("int8")
    for column in ["n_exam_lines", "n_regular_exam_lines", "n_exam_codes_unique", "n_cpt_code_rows"]:
        exam[column] = exam[column].fillna(0).astype("int32")
    for column in ["has_billing_modifier", "has_sedation_line", "has_exam_name",
                   "combined_exam", "main_exam_unknown"]:
        exam[column] = exam[column].fillna(0).astype("int8")

    # modality grouping: reviewed map if present, else rule-based draft (DU 3.3)
    mapping, modality_source = load_modality_map(exam["main_exam_name"])
    exam["modality_group"] = exam["main_exam_name"].map(mapping).fillna("unknown").astype("string")
    exam.loc[exam["main_exam_unknown"].eq(1), "modality_group"] = "unknown"
    exam["interventional"] = exam["modality_group"].eq("intervention").astype("int8")

    if not exam["note_id"].is_unique:
        raise RuntimeError("Exam metadata reshape did not produce one row per note_id.")

    field_counts = detail["field_name"].fillna("<missing>").value_counts()
    stats = {
        "detail_rows": int(len(detail)),
        "detail_field_counts": {str(k): int(v) for k, v in field_counts.items()},
        "raw_link_rows": int(len(candidate_rows)),
        "candidate_links_unique": int(len(pairs)),
        "exam_lines": int(len(lines)),
        "exam_line_kinds": {str(k): int(v) for k, v in lines["line_kind"].value_counts().items()},
        "notes_with_exam_lines": int(lines["note_id"].nunique()),
        "notes_line1_not_regular_exam": int(
            (exam["exam_name_line1"].notna()
             & exam["exam_name_line1"].ne(exam["main_exam_name"])).sum()),
        "notes_without_regular_exam": int(exam["main_exam_unknown"].sum()),
        "notes_with_cpt": int(exam["has_cpt"].sum()),
        "modality_source": modality_source,
    }
    log(f"  {stats['candidate_links_unique']:,} unique candidate links; "
        f"{stats['notes_with_exam_lines']:,} notes with exam lines; modality map: {modality_source}.")
    return pairs, exam, stats


# ---------------------------------------------------------------------------
# Step 2: link validation (+ reference breakdown, DU 4.1–4.4)
# ---------------------------------------------------------------------------

def validate_links(pairs: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    log("Step 2/4: validating links against radiology (without text) ...")
    needed = set(pairs["parent_id"].dropna()) | set(pairs["addendum_id"].dropna())
    meta_parts: list[pd.DataFrame] = []
    ar_ids: set[str] = set()
    type_counts: Counter = Counter()
    total_rows = 0

    reader = pd.read_csv(RADIOLOGY, usecols=["note_id", "subject_id", "note_type", "note_seq"],
                         dtype="string", chunksize=CHUNK_SIZE)
    for chunk_number, chunk in enumerate(reader, start=1):
        if DEBUG_MAX_CHUNKS and chunk_number > DEBUG_MAX_CHUNKS:
            break
        total_rows += len(chunk)
        for column in ["note_id", "subject_id", "note_type", "note_seq"]:
            chunk[column] = clean_str(chunk[column])
        type_counts.update(chunk["note_type"].fillna("<missing>").tolist())
        ar_ids.update(chunk.loc[chunk["note_type"].eq("AR"), "note_id"].dropna().tolist())
        hit = chunk.loc[chunk["note_id"].isin(needed)]
        if not hit.empty:
            meta_parts.append(hit)
        if chunk_number % 5 == 0:
            log(f"  {total_rows:,} rows read ...")

    meta = (pd.concat(meta_parts, ignore_index=True) if meta_parts
            else pd.DataFrame(columns=["note_id", "subject_id", "note_type", "note_seq"]))
    duplicate_rows = int(meta["note_id"].duplicated(keep=False).sum())
    if duplicate_rows:
        raise RuntimeError("Duplicate radiology rows among linked note IDs; investigate first.")

    def side(prefix: str, key: str) -> pd.DataFrame:
        return meta.rename(columns={"note_id": key, "subject_id": f"{prefix}_subject_id",
                                    "note_type": f"{prefix}_note_type", "note_seq": f"{prefix}_note_seq"})

    checked = (pairs.merge(side("parent", "parent_id"), on="parent_id", how="left", validate="many_to_one")
                    .merge(side("addendum", "addendum_id"), on="addendum_id", how="left", validate="many_to_one"))

    parent_found = checked["parent_note_type"].notna()
    addendum_found = checked["addendum_note_type"].notna()
    both_found = parent_found & addendum_found
    same_subject = both_found & checked["parent_subject_id"].eq(checked["addendum_subject_id"])

    reason_masks = {
        "self_link": checked["parent_id"].eq(checked["addendum_id"]),
        "both_missing_in_radiology": ~parent_found & ~addendum_found,
        "only_parent_missing": ~parent_found & addendum_found,
        "only_addendum_missing": parent_found & ~addendum_found,
        "parent_not_RR": both_found & checked["parent_note_type"].ne("RR"),
        "addendum_not_AR": both_found & checked["addendum_note_type"].ne("AR"),
        "subject_mismatch": both_found & ~same_subject,
    }
    reasons = {name: int(mask.fillna(False).sum()) for name, mask in reason_masks.items()}

    valid_mask = (both_found & same_subject
                  & checked["parent_note_type"].eq("RR") & checked["addendum_note_type"].eq("AR")
                  & checked["parent_id"].ne(checked["addendum_id"]))
    valid_checked = checked.loc[valid_mask].drop_duplicates(["parent_id", "addendum_id"])
    valid = valid_checked[["parent_id", "addendum_id"]]

    parents_with_multiple = int((valid.groupby("parent_id").size() > 1).sum())
    addenda_with_multiple = int((valid.groupby("addendum_id").size() > 1).sum())
    if not DEBUG_MAX_CHUNKS and (parents_with_multiple or addenda_with_multiple):
        raise RuntimeError("Link structure is not one-to-one; the specification expects one-to-one.")

    linked_ids = set(pairs["parent_id"]) | set(pairs["addendum_id"])
    stats = {
        "radiology_rows_read": int(total_rows),
        "note_type_counts": {str(k): int(v) for k, v in type_counts.items()},
        "requested_link_note_ids": int(len(needed)),
        "requested_link_note_ids_found": int(len(meta)),
        "valid_pairs": int(len(valid)),
        "unique_valid_parents": int(valid["parent_id"].nunique()),
        "unique_valid_addenda": int(valid["addendum_id"].nunique()),
        "duplicate_rows_among_linked_note_ids": duplicate_rows,
        "parents_with_multiple_addenda": parents_with_multiple,
        "addenda_with_multiple_parents": addenda_with_multiple,
        # DU 4.3: addenda in radiology that no link refers to
        "orphan_addenda": int(len(ar_ids - linked_ids)),   # private, see PRIVATE_LINK_STATS
        # BCR-10: all addenda that cannot be linked to a valid original report (orphans and
        # addenda whose parent is missing); published instead of the split between the two
        "addenda_without_valid_parent": int(len(ar_ids - set(valid["addendum_id"]))),
        # DU 4.4: an addendum inherits its parent's note_seq
        "valid_pairs_with_same_note_seq": int(
            valid_checked["parent_note_seq"].eq(valid_checked["addendum_note_seq"]).sum()),
    }
    log(f"  {len(valid):,} valid RR -> AR same-subject pairs; "
        f"{stats['addenda_without_valid_parent']:,} addenda without a valid original report.")
    return valid, stats, reasons


def read_addendum_outcome_flags(valid: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Type-A flag (decision record C7, section 5.1) per validated addendum, keyed by parent note_id.

    The addendum text is read chunk by chunk ONLY to derive an integer flag. It is not kept,
    printed or logged, and the returned table has no text column.
    """
    log("Step 2b/4: deriving the type-A flag from the validated addenda (text is not kept) ...")
    wanted = set(valid["addendum_id"])
    parts: list[pd.DataFrame] = []
    blank_text = 0

    reader = pd.read_csv(RADIOLOGY, usecols=["note_id", "note_type", "text"],
                         dtype="string", chunksize=CHUNK_SIZE)
    for chunk_number, chunk in enumerate(reader, start=1):
        if DEBUG_MAX_CHUNKS and chunk_number > DEBUG_MAX_CHUNKS:
            break
        chunk["note_id"] = clean_str(chunk["note_id"])
        chunk["note_type"] = clean_str(chunk["note_type"])
        chunk = chunk.loc[chunk["note_type"].eq("AR") & chunk["note_id"].isin(wanted)]
        if chunk.empty:
            continue
        blank_text += int(chunk["text"].fillna("").str.strip().eq("").sum())
        parts.append(pd.DataFrame({
            "addendum_id": chunk["note_id"].to_numpy(),
            "addendum_pathology_correlation": pathology_correlation(chunk["text"]).to_numpy(),
        }))  # the text column is dropped here
        if chunk_number % 5 == 0:
            log(f"  {chunk_number * CHUNK_SIZE:,} rows read ...")

    flags = (pd.concat(parts, ignore_index=True) if parts
             else pd.DataFrame({"addendum_id": pd.Series(dtype="string"),
                                "addendum_pathology_correlation": pd.Series(dtype="int8")}))
    if not flags["addendum_id"].is_unique:
        raise RuntimeError("Duplicate addendum rows among validated links; investigate first.")
    by_parent = (valid.merge(flags, on="addendum_id", how="inner", validate="one_to_one")
                 .rename(columns={"parent_id": "note_id"})[["note_id", "addendum_pathology_correlation"]])
    stats = {
        "addendum_text_found": int(len(flags)),
        "addendum_text_blank": int(blank_text),
        "type_a_flagged": int(flags["addendum_pathology_correlation"].sum()),
    }
    log(f"  {stats['addendum_text_found']:,} of {len(valid):,} validated addenda read; "
        f"{stats['type_a_flagged']:,} flagged as type A.")
    return by_parent, stats


# ---------------------------------------------------------------------------
# Step 3: patient and admission context
# ---------------------------------------------------------------------------

def load_context() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    patients = pd.read_csv(PATIENTS, usecols=["subject_id"] + PATIENT_COLUMNS,
                           dtype={"subject_id": "string", "gender": "string",
                                  "anchor_year_group": "string"})
    patients["subject_id"] = clean_str(patients["subject_id"])
    for column in ["anchor_age", "anchor_year"]:
        patients[column] = pd.to_numeric(patients[column], errors="coerce").astype("Int64")
    if not patients["subject_id"].is_unique:
        raise RuntimeError("patients is not unique by subject_id.")

    admissions = pd.read_csv(ADMISSIONS, usecols=["hadm_id"] + ADMISSION_COLUMNS,
                             dtype="string")
    admissions["hadm_id"] = clean_str(admissions["hadm_id"]).str.replace(r"\.0$", "", regex=True)
    for column in ADMISSION_TIME_COLUMNS:
        admissions[column] = pd.to_datetime(admissions[column], errors="coerce")
    if not admissions["hadm_id"].is_unique:
        raise RuntimeError("admissions is not unique by hadm_id.")

    # recodes (DU 6.2): explicit groups / "unknown" instead of hidden missing values
    admissions["admission_type_group"] = (admissions["admission_type"].map(ADMISSION_TYPE_GROUPS)
                                          .fillna("other").astype("string"))
    admissions["admission_location"] = (admissions["admission_location"]
                                        .replace({"INFORMATION NOT AVAILABLE": "unknown"})
                                        .fillna("unknown"))
    admissions["language"] = clean_str(admissions["language"])
    admissions["language_group"] = recode_language_group(
        admissions["language"]
    )
    admissions["race_group"] = admissions["race"].map(group_race).astype("string")
    admissions["insurance"] = admissions["insurance"].fillna("unknown")
    admissions["marital_status"] = admissions["marital_status"].fillna("unknown")

    info = {"patients_file": PATIENTS.name, "admissions_file": ADMISSIONS.name,
            "patients_columns_used": PATIENT_COLUMNS, "admissions_columns_used": ADMISSION_COLUMNS}
    return patients, admissions, info


def group_race(value: object) -> str:
    """Group the 33 race categories into 5 groups + unknown (DU 6.2). Draft — to be reviewed."""
    if pd.isna(value):
        return "unknown"
    v = str(value).upper()
    if v in {"UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER"}:
        return "unknown"
    if v.startswith("WHITE"):
        return "white"
    if v.startswith("BLACK"):
        return "black"
    if v.startswith("HISPANIC") or v.startswith("SOUTH AMERICAN"):
        return "hispanic"
    if v.startswith("ASIAN"):
        return "asian"
    return "other"


# ---------------------------------------------------------------------------
# Step 4: derived fields and dataset
# ---------------------------------------------------------------------------

def calculate_age_at_report(frame: pd.DataFrame, chart_year: pd.Series) -> pd.Series:
    """anchor_age + (exam year − anchor_year), capped at 91 (DU 5.3).

    v1.0 set ages > 91 to missing (11,855 reports). v1.1 caps them at 91 instead,
    because > 91 only arises from the de-identification cap plus later exam years.
    """
    anchor_age = frame["anchor_age"].astype("Int64")
    age = anchor_age + chart_year - frame["anchor_year"].astype("Int64")
    age = age.mask(anchor_age.eq(AGE_CAP), AGE_CAP)
    age = age.clip(upper=AGE_CAP)
    age = age.where(age.ge(0))
    return age.astype("Int16")


def approx_exam_year(anchor_year_group: pd.Series, years_from_anchor: pd.Series) -> pd.Series:
    """Midpoint of the anchor window + years since anchor year (BCR-6; ±1 year; DU 5.3).

    The real anchor year lies somewhere in the 3-year window (e.g. "2014 - 2016"), so the
    midpoint (2015) is unbiased; the start year used up to v1.1.5 was ≈ 1 year too early.
    """
    start = pd.to_numeric(anchor_year_group.str.slice(0, 4), errors="coerce").astype("Int64")
    end = pd.to_numeric(anchor_year_group.str.slice(-4), errors="coerce").astype("Int64")
    return ((start + end) // 2 + years_from_anchor).astype("Int16")


def add_derived(chunk: pd.DataFrame) -> pd.DataFrame:
    chart = pd.to_datetime(chunk["charttime"], errors="coerce")
    chunk["charttime"] = chart
    chart_year = chart.dt.year.astype("Int64")

    chunk["age_at_report"] = calculate_age_at_report(chunk, chart_year)
    chunk["years_from_anchor"] = (chart_year - chunk["anchor_year"].astype("Int64")).astype("Int16")
    chunk["approx_exam_year"] = approx_exam_year(chunk["anchor_year_group"], chunk["years_from_anchor"])
    chunk["exam_hour"] = chart.dt.hour.astype("Int8")
    chunk["exam_weekday"] = chart.dt.dayofweek.astype("Int8")     # 0 = Monday

    # care setting at exam time (DU 6.3, 6.5)
    chunk["has_hadm_id"] = chunk["hadm_id"].notna().astype("int8")
    chunk["exam_during_stay"] = (chart.ge(chunk["admittime"]) & chart.le(chunk["dischtime"])) \
        .fillna(False).astype("int8")
    chunk["exam_in_ed"] = (chart.ge(chunk["edregtime"]) & chart.le(chunk["edouttime"])) \
        .fillna(False).astype("int8")
    chunk["has_ed_timestamps"] = (
        chunk["edregtime"].notna() & chunk["edouttime"].notna()
    ).astype("int8")
    chunk["exam_before_admission"] = chart.lt(chunk["admittime"]).fillna(False).astype("int8")
    hours_before_admission = (chunk["admittime"] - chart).dt.total_seconds() / 3600
    chunk["exam_within_24h_before_admission"] = (
        hours_before_admission.gt(0) & hours_before_admission.le(24)
    ).fillna(False).astype("int8")
    no_adm = chunk["has_hadm_id"].eq(0)
    for column in ["admission_type_group", "admission_location", "insurance",
                   "marital_status", "race_group", "language_group"]:
        chunk[column] = chunk[column].astype("string").mask(no_adm, "no_admission")

    # Raw-text lengths (DU 7.1); C1 handles addendum cleaning separately.
    chunk["text_n_chars"] = chunk["text"].str.len().fillna(0).astype("int32")
    chunk["text_n_words"] = chunk["text"].str.split().str.len().fillna(0).astype("int32")
    chunk["short_report"] = (chunk["text_n_words"] < SHORT_REPORT_WORDS).astype("int8")

    return chunk


OUTPUT_COLUMNS = (
    ["note_id", "subject_id", "hadm_id", "charttime", "text",
     "has_addendum", "n_addenda", "addendum_pathology_correlation", "has_unplanned_addendum"]
    + ["exam_name_line1", "exam_code_line1", "exam_names_all", "exam_codes_all",
       "main_exam_name", "main_exam_code", "main_exam_unknown", "modality_group",
       "n_exam_lines", "n_regular_exam_lines", "n_exam_codes_unique", "combined_exam",
       "interventional", "has_billing_modifier", "has_sedation_line", "has_exam_name",
       "cpt_code_primary", "cpt_codes_all", "n_cpt_code_rows", "has_cpt"]
    + ["gender", "anchor_year_group", "age_at_report", "years_from_anchor", "approx_exam_year",
       "exam_hour", "exam_weekday"]
    + ["has_hadm_id", "exam_during_stay", "exam_in_ed", "has_ed_timestamps",
       "exam_before_admission", "exam_within_24h_before_admission",
       "admission_type", "admission_type_group", "admission_location",
       "insurance", "language", "language_group", "marital_status", "race", "race_group"]
    + ["text_n_chars", "text_n_words", "short_report"]
)

STRING_COLUMNS = ["note_id", "subject_id", "hadm_id", "text",
                  "exam_name_line1", "exam_code_line1", "exam_names_all", "exam_codes_all",
                  "main_exam_name", "main_exam_code", "modality_group",
                  "cpt_code_primary", "cpt_codes_all", "gender", "anchor_year_group",
                  "admission_type", "admission_type_group", "admission_location",
                  "insurance", "language", "language_group", "marital_status", "race", "race_group"]
INT_FILL_COLUMNS = {
    "int32": ["n_exam_lines", "n_regular_exam_lines", "n_exam_codes_unique", "n_cpt_code_rows",
              "text_n_chars", "text_n_words"],
    "int16": ["n_addenda"],
    "int8": ["has_addendum", "addendum_pathology_correlation", "has_unplanned_addendum",
             "main_exam_unknown", "combined_exam",
             "interventional", "has_billing_modifier", "has_sedation_line", "has_exam_name", "has_cpt",
             "has_hadm_id", "exam_during_stay", "exam_in_ed", "has_ed_timestamps",
             "exam_before_admission", "exam_within_24h_before_admission", "short_report"],
}


def coerce_output_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    for column in STRING_COLUMNS:
        frame[column] = frame[column].astype("string") if column in frame \
            else pd.Series(pd.NA, index=frame.index, dtype="string")
    for dtype, columns in INT_FILL_COLUMNS.items():
        for column in columns:
            frame[column] = (frame[column] if column in frame else 0)
            frame[column] = frame[column].fillna(0).astype(dtype)
    # RRs without exam lines (DU 3.2): main exam unknown
    no_exam = frame["has_exam_name"].eq(0)
    frame.loc[no_exam, "main_exam_name"] = "unknown"
    frame.loc[no_exam, "modality_group"] = "unknown"
    frame.loc[no_exam, "main_exam_unknown"] = 1
    frame["charttime"] = pd.to_datetime(frame["charttime"])
    return frame[OUTPUT_COLUMNS]


def build_dataset(valid: pd.DataFrame, exam: pd.DataFrame,
                  patients: pd.DataFrame, admissions: pd.DataFrame,
                  outcome_flags: pd.DataFrame) -> tuple[dict, dict]:
    log("Step 3/4: writing one analytical row per original RR ...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_DATASET.exists():
        OUT_DATASET.unlink()

    addendum_counts = valid.groupby("parent_id").size().rename("n_addenda").reset_index() \
        .rename(columns={"parent_id": "note_id"})

    counts: Counter = Counter()
    modality_counts: Counter = Counter()
    main_exam_counts: Counter = Counter()
    language_group_counts: Counter = Counter()
    type_a_modality_counts: Counter = Counter()
    type_a_period_counts: Counter = Counter()
    pre_admission_lag_parts: list[np.ndarray] = []
    seen_note_ids: set[str] = set()
    writer: pq.ParquetWriter | None = None
    arrow_schema: pa.Schema | None = None

    reader = pd.read_csv(RADIOLOGY,
                         usecols=["note_id", "subject_id", "hadm_id", "note_type", "charttime", "text"],
                         dtype="string", chunksize=CHUNK_SIZE)
    try:
        for chunk_number, chunk in enumerate(reader, start=1):
            if DEBUG_MAX_CHUNKS and chunk_number > DEBUG_MAX_CHUNKS:
                break
            counts["radiology_rows_read_pass2"] += len(chunk)
            for column in ["note_id", "subject_id", "hadm_id", "note_type", "charttime"]:
                chunk[column] = clean_str(chunk[column])
            # identifiers can be written as "123.0" by tools that read them as float
            chunk["hadm_id"] = chunk["hadm_id"].str.replace(r"\.0$", "", regex=True)
            chunk = chunk.loc[chunk["note_type"].eq("RR")].copy()
            counts["rr_rows"] += len(chunk)

            # Preserve the raw text, but reject missing or whitespace-only reports early.
            blank_text = chunk["text"].fillna("").str.strip().eq("")
            invalid = chunk["note_id"].isna() | chunk["subject_id"].isna() | blank_text
            counts["excluded_missing_id_or_empty_text"] += int(invalid.sum())
            chunk = chunk.loc[~invalid].copy()

            if (chunk["note_id"].duplicated(keep=False) | chunk["note_id"].isin(seen_note_ids)).any():
                raise RuntimeError("Duplicate RR note_id values found; investigate first.")
            seen_note_ids.update(chunk["note_id"].tolist())
            if chunk.empty:
                continue

            chunk = chunk.drop(columns=["note_type"])
            chunk = chunk.merge(addendum_counts, on="note_id", how="left", validate="one_to_one")
            chunk["n_addenda"] = chunk["n_addenda"].fillna(0).astype("int16")
            chunk["has_addendum"] = (chunk["n_addenda"] > 0).astype("int8")
            chunk = chunk.merge(outcome_flags, on="note_id", how="left", validate="one_to_one")
            chunk["addendum_pathology_correlation"] = (
                chunk["addendum_pathology_correlation"].fillna(0).astype("int8"))
            chunk["has_unplanned_addendum"] = unplanned_addendum(
                chunk["has_addendum"], chunk["addendum_pathology_correlation"])

            n_before = len(chunk)
            chunk = chunk.merge(exam, on="note_id", how="left", validate="one_to_one")
            chunk = chunk.merge(patients, on="subject_id", how="left", validate="many_to_one")
            chunk = chunk.merge(admissions, on="hadm_id", how="left", validate="many_to_one")
            if len(chunk) != n_before:
                raise RuntimeError("A join changed the number of rows.")

            counts["missing_patient_record"] += int(chunk["anchor_age"].isna().sum())
            counts["hadm_id_not_in_admissions"] += int(
                (chunk["hadm_id"].notna() & chunk["admission_type"].isna()).sum())

            chunk = add_derived(chunk)

            # Aggregate the full positive pre-admission lag distribution for
            # data-quality validation. The row-level lag is deliberately not
            # written to the canonical Parquet dataset.
            before_mask = chunk["exam_before_admission"].eq(1)
            if before_mask.any():
                lag_hours = (
                    chunk.loc[before_mask, "admittime"]
                    - chunk.loc[before_mask, "charttime"]
                ).dt.total_seconds().div(3600).dropna()
                if not lag_hours.empty:
                    pre_admission_lag_parts.append(
                        lag_hours.to_numpy(dtype="float64", copy=True)
                    )

            chunk = coerce_output_dtypes(chunk)

            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                arrow_schema = table.schema
                writer = pq.ParquetWriter(OUT_DATASET, arrow_schema, compression="zstd")
            else:
                table = table.cast(arrow_schema)
            writer.write_table(table)

            counts["eligible_rows"] += len(chunk)
            counts["positives"] += int(chunk["has_addendum"].sum())
            for column in [
                "has_hadm_id", "has_exam_name", "has_cpt", "main_exam_unknown",
                "exam_during_stay", "exam_in_ed", "has_ed_timestamps",
                "exam_before_admission", "exam_within_24h_before_admission",
                "short_report", "combined_exam", "interventional",
                "addendum_pathology_correlation", "has_unplanned_addendum",
            ]:
                counts[f"n_{column}"] += int(chunk[column].sum())
            counts["type_a_without_addendum"] += int(
                (chunk["addendum_pathology_correlation"].eq(1) & chunk["has_addendum"].eq(0)).sum())
            type_a_rows = chunk["addendum_pathology_correlation"].eq(1)
            type_a_modality_counts.update(chunk.loc[type_a_rows, "modality_group"].tolist())
            type_a_period_counts.update(
                chunk.loc[type_a_rows, "anchor_year_group"].astype("string").fillna("missing").tolist())
            counts["with_age_at_report"] += int(chunk["age_at_report"].notna().sum())
            counts["empty_text"] += int(chunk["text_n_words"].eq(0).sum())
            modality_counts.update(chunk["modality_group"].tolist())
            language_group_counts.update(chunk["language_group"].astype("string").fillna("missing").tolist())
            raw_language = chunk["language"].astype("string").str.strip().str.upper()
            counts["n_language_question_mark_not_unknown"] += int(
                (raw_language.eq("?") & chunk["language_group"].ne("unknown")).sum())
            main_exam_counts.update(chunk["main_exam_name"].tolist())

            if chunk_number % 5 == 0:
                log(f"  {counts['eligible_rows']:,} rows written ...")
    finally:
        if writer is not None:
            writer.close()

    counts["unique_eligible_note_ids"] = len(seen_note_ids)
    stats = {str(k): int(v) for k, v in counts.items()}
    stats["modality_group_counts"] = {k: suppress(v) for k, v in sorted(modality_counts.items())}
    stats["language_group_counts"] = suppress_category_counts(language_group_counts)
    stats["language_group_values_seen"] = sorted(language_group_counts)
    # type-A reports by modality and by anchor-year group; small cells are pooled because
    # the total number of type-A reports is published (no derivable cells)
    stats["type_a_modality_counts"], stats["type_a_modality_pooled_categories"] = (
        pool_small_cells(type_a_modality_counts))
    stats["type_a_anchor_year_group_counts"], stats["type_a_anchor_year_group_pooled_categories"] = (
        pool_small_cells(type_a_period_counts))

    if pre_admission_lag_parts:
        lag_values = np.concatenate(pre_admission_lag_parts)
        quantiles = np.quantile(lag_values, [0.25, 0.50, 0.75, 0.95, 0.99])
        stats["pre_admission_lag_hours"] = {
            "observations": int(lag_values.size),
            "min": float(lag_values.min()),
            "p25": float(quantiles[0]),
            "median": float(quantiles[1]),
            "p75": float(quantiles[2]),
            "p95": float(quantiles[3]),
            "p99": float(quantiles[4]),
            "max": float(lag_values.max()),
            "over_24_hours": int((lag_values > 24).sum()),
        }
    else:
        stats["pre_admission_lag_hours"] = {
            "observations": 0,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p95": None,
            "p99": None,
            "max": None,
            "over_24_hours": 0,
        }

    # Review template: same structure as config/modality_map.json, most frequent exams first.
    ordered = [name for name, _ in main_exam_counts.most_common() if name != "unknown"]
    draft = {
        "_how_to_use": (
            "Review 'mapping' (exam_name -> modality_group), correct groups where needed and save "
            "the file as config/modality_map.json in the repo. '_n_reports_for_review' is only a "
            "help for prioritising (counts < 10 suppressed) and may be deleted."
        ),
        "allowed_groups": MODALITY_GROUPS,
        "mapping": {name: draft_modality(name) for name in ordered},
        "_n_reports_for_review": {name: suppress(main_exam_counts[name]) for name in ordered},
    }
    return stats, draft


def main() -> int:
    set_large_csv_limit()
    validate_draft_modality_rules()
    log(f"01_build_dataset.py v{SCRIPT_VERSION}")
    log(f"  radiology : {RADIOLOGY}\n  detail    : {DETAIL}\n  patients  : {PATIENTS}\n"
        f"  admissions: {ADMISSIONS}\n  output    : {OUT_DIR}")

    pairs, exam, detail_stats = read_detail()
    valid, link_stats, excluded_reasons = validate_links(pairs)
    outcome_flags, outcome_stats = read_addendum_outcome_flags(valid)
    log("Step 3/4 (a): loading patient and admission context ...")
    patients, admissions, context_info = load_context()
    dataset_stats, modality_draft = build_dataset(valid, exam, patients, admissions, outcome_flags)

    OUT_MODALITY_DRAFT.write_text(json.dumps(modality_draft, indent=2), encoding="utf-8")

    eligible = dataset_stats.get("eligible_rows", 0)
    positives = dataset_stats.get("positives", 0)
    expected_positive_parents = int(valid["parent_id"].nunique())

    checks = {
        "one_row_per_eligible_note_id": eligible == dataset_stats.get("unique_eligible_note_ids", 0),
        "all_valid_parents_present_in_eligible_dataset": positives == expected_positive_parents,
        "validated_parent_ids_unique": bool(valid["parent_id"].is_unique),
        "validated_addendum_ids_unique": bool(valid["addendum_id"].is_unique),
        "exam_metadata_unique_by_note_id": bool(exam["note_id"].is_unique),
        "every_report_has_patient_record": dataset_stats.get("missing_patient_record", 1) == 0,
        "every_hadm_id_found_in_admissions": dataset_stats.get("hadm_id_not_in_admissions", 1) == 0,
        "no_empty_text": dataset_stats.get("empty_text", 1) == 0,
        "pre_admission_lag_observations_match_flag": (
            dataset_stats["pre_admission_lag_hours"]["observations"]
            == dataset_stats.get("n_exam_before_admission", 0)
        ),
        "within_24h_is_subset_of_before_admission": (
            dataset_stats.get("n_exam_within_24h_before_admission", 0)
            <= dataset_stats.get("n_exam_before_admission", 0)
        ),
        "language_question_mark_always_unknown": (
            dataset_stats.get("n_language_question_mark_not_unknown", 1) == 0
        ),
        "language_group_values_valid": set(
            dataset_stats.get("language_group_values_seen", ["invalid"])
        ).issubset(LANGUAGE_GROUPS),
        "all_validated_addenda_have_text": (
            outcome_stats["addendum_text_found"] == int(len(valid))
            and outcome_stats["addendum_text_blank"] == 0
        ),
        "type_a_only_on_reports_with_addendum": dataset_stats.get("type_a_without_addendum", 1) == 0,
        "type_a_count_matches_flag_pass": (
            dataset_stats.get("n_addendum_pathology_correlation", -1) == outcome_stats["type_a_flagged"]
        ),
        "unplanned_equals_positives_minus_type_a": (
            dataset_stats.get("n_has_unplanned_addendum", -1)
            == positives - dataset_stats.get("n_addendum_pathology_correlation", 0)
        ),
        "over_24h_count_matches_flag_difference": (
            dataset_stats["pre_admission_lag_hours"]["over_24_hours"]
            == dataset_stats.get("n_exam_before_admission", 0)
            - dataset_stats.get("n_exam_within_24h_before_admission", 0)
        ),
    }

    # A rule-based modality is useful for data-quality EDA but is not yet a
    # validated model feature. Promote it automatically only after the team has
    # supplied the reviewed config/modality_map.json.
    column_roles = {role: list(columns) for role, columns in COLUMN_ROLES.items()}
    if detail_stats["modality_source"] != "reviewed":
        for column in ["modality_group", "interventional"]:
            if column in column_roles["feature"]:
                column_roles["feature"].remove(column)
            if column not in column_roles["descriptive_only"]:
                column_roles["descriptive_only"].append(column)

    summary = {
        "note": "Aggregate counts only; no report text or identifiers.",
        "script_version": SCRIPT_VERSION,
        "runtime": {"python": platform.python_version(), "pandas": pd.__version__,
                    "pyarrow": pa.__version__, "chunk_size": CHUNK_SIZE,
                    "debug_max_chunks": DEBUG_MAX_CHUNKS},
        "source_files": {"radiology": RADIOLOGY.name, "radiology_detail": DETAIL.name,
                         "patients": PATIENTS.name, "admissions": ADMISSIONS.name},
        "detail": detail_stats,
        "links": {**publish_link_stats(link_stats), **publish_excluded_reasons(excluded_reasons)},  # BCR-10
        "outcomes": {"outcomes_version": OUTCOMES_VERSION, **outcome_stats},
        "context_tables": context_info,
        "dataset": {**dataset_stats,
                    "positive_rate": positives / eligible if eligible else None,
                    "valid_parents_expected": expected_positive_parents,
                    "output_size_bytes": OUT_DATASET.stat().st_size if OUT_DATASET.is_file() else 0},
        "column_roles": column_roles,
        "critical_checks": checks,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log("Step 4/4: build complete.")
    log(f"  eligible RR rows : {eligible:,}")
    log(f"  positives        : {positives:,} (expected valid parents: {expected_positive_parents:,})")
    log(f"  modality map     : {detail_stats['modality_source']} "
        f"(draft for review: {OUT_MODALITY_DRAFT.name})")
    log(f"  dataset LOCAL ONLY: {OUT_DATASET}")
    log(f"  aggregate summary : {OUT_SUMMARY}")

    if not DEBUG_MAX_CHUNKS and not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError("Critical build checks failed: " + ", ".join(failed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
