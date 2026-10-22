#!/usr/bin/env python3
"""Compute the text-derived features F1 to F5 for every report (decisions C3 and C1).

Stage: after ``03_clean_text.py`` (cleaned text) and ``02_audit_and_split.py`` (split). The features are
computed from the cleaned text of ONE rule (R1 main, R2 for the sensitivity analysis) and carry that rule
as provenance. The cleaning rule C1-v2.3 and decision C3 are final, so the features are final
(see the decision log).

Inputs (local / restricted, all under <processed>/)
    text_clean.parquet         cleaned text of rule R1  (text_clean_R2.parquet for R2)
    dataset.parquet            note_id, subject_id, main_exam_name, modality_group, n_regular_exam_lines
    subject_split.parquet      subject_id -> split (used ONLY to choose the reports that fit the F1 lookup
                               and to report acceptance counts on train; no outcome is read)

Outputs
    <processed>/text_features_R1.parquet          one row per report, no text, no split, no outcome
    <processed>/relative_length_lookup_R1.json    F1 lookup (train only), local
    results/text_features_summary.json            aggregates only (R2: text_features_summary_R2.json,
                                                   provenance and checks, no feature counts)
    results/text_features_r1_vs_r2.json           with --compare: rows that differ between R1 and R2, out of the
                                                   train reports whose cleaned text differs between the two rules

Rules
- The input files are checked first (identifiers and labels only, no text is read), so a wrong or incomplete
  file stops the run in seconds and not after the text analysis (about half an hour for all reports).
- Fixed rules only (``addenda.sections``, ``addenda.text_features``). The only learned object is the F1
  lookup, fitted on the train reports (addendum-only reports excluded) and applied unchanged to all splits.
- Summaries use the training split only (handover ground rule 2); validation and test are never counted.
- No text, note_id or subject_id is written to a result file. Small cells (small-cell rule: no cell of 1 to 9,
  shown or derivable) are handled in three ways: a yes / no feature hides its count and share if the yes- or
  the no-side is below 10; every group of numbers that add up to the number of reports is published ONCE, as
  a partition, and cells below 10 are pooled with the two smallest other cells; sums and shares of those
  cells (for example weak structure = 0 or 1 core sections, or "no impression header") are published only
  when nothing is pooled. The acceptance block shows a difference to an EDA value only when the number itself
  is published (the EDA value is public, so the difference would reveal it).
- R1 and R2 feature counts are NOT both published: their difference could reveal a small cell. Only the
  number of rows that differ is published, and only if it is 0 or at least 10.

Usage (inside the activated .venv, repository root)
    python scripts/08_text_features.py                      # R1, main run
    python scripts/08_text_features.py --text-rule R2       # R2, needs text_clean_R2.parquet
    python scripts/08_text_features.py --compare            # after both runs
Add --overwrite to replace existing outputs after checking them. --debug-max-batches N is a smoke test.
--workers N runs the text analysis in N processes (the result does not depend on N).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from addenda import text_features as TF
from addenda.relative_length import (
    RELATIVE_LENGTH_LABELS,
    RELATIVE_LENGTH_VERSION,
    SOURCES,
    apply_lookup,
    fit_lookup,
    lines_group,
    relative_length_group,
)
from addenda.sections import INPUT_SOURCES, SECTIONS_VERSION
from addenda.small_cells import SUPPRESSED, flag_count, is_small, pool_small_cells
from addenda.text import RULES_VERSION, VALID_RULES

SCRIPT_VERSION = "0.2.0"
REPO_ROOT = Path(__file__).resolve().parents[1]

SIDECAR_COLUMNS = [
    "note_id", "text_clean", "addendum_only_report", "text_n_words_clean", "rules_version", "cleaning_rule",
]
DATASET_COLUMNS = ["note_id", "subject_id", "main_exam_name", "modality_group", "n_regular_exam_lines"]

# Pre-registered tolerances (not tuned): written down before the first run on the real data.
#  - exact references (counts / shares of the EDA that depend only on the cleaned text and the fixed patterns):
#    0.005 % of the reports in scope (about 80 reports) or 0.06 percentage points for shares rounded to 0.1;
#  - announcement-based references: the EDA classified mentions in the original text with the priority
#    header > reference > announcement, decision C7 5.1 uses the cleaned text without priority; reports with
#    an attending-review block or a removed reference can differ, so 0.04 % (about 640 reports).
EXACT_TOLERANCE_FRACTION = 0.00005
SHARE_TOLERANCE_POINTS = 0.06
ANNOUNCEMENT_TOLERANCE_FRACTION = 0.0004
RELATIVE_LENGTH_MATERIAL_CHANGE = 0.05      # log units (about 5 % of the length)

# EDA reference values (train, 14 addendum-only reports excluded, 1,604,666 reports, rule R1):
# data_preparation_handover.md section 2b; EDA 6.4, 6.4c, 6.5, 7.1, 7.3c.
EDA_REFERENCE = {
    "weak_struct": 65_455,
    "comparison": {
        "pending": 4_016, "outside": 17_866, "none": 326_952,
        "prior_referenced": 808_654, "empty_section": 240, "no_section": 446_938,
    },
    "language_share_pct": {
        "recommendation": 12.0, "preliminary_read": 1.3, "hedging": 17.4,
        "technical_limitation": 11.9, "clinical_correlation": 2.0, "communication": 6.6,
    },
    "any_header_share_pct": 99.4,
    "impression_present_share_pct": 89.1,
    "marker_any": 9_932,
    "marker_announced": 2_590,
    "marker_comparison_pending": 4_016,
}

COMPARE_COLUMNS = [*TF.FEATURE_COLUMNS, "rel_length_source"]


OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("note_id", pa.large_string(), nullable=False),
        pa.field("text_rule", pa.string(), nullable=False),
        pa.field("rules_version", pa.string(), nullable=False),
        pa.field("sections_version", pa.string(), nullable=False),
        pa.field("text_features_version", pa.string(), nullable=False),
        pa.field("relative_length_version", pa.string(), nullable=False),
        pa.field("provisional", pa.int8(), nullable=False),
        *[
            pa.field(name, pa.int8() if kind == "int8" else pa.string(), nullable=False)
            for name, kind in TF.FEATURE_COLUMNS.items()
        ],
        pa.field("rel_log_length", pa.float64(), nullable=False),
        pa.field("rel_length_source", pa.string(), nullable=False),
    ]
)


class CheckFailed(RuntimeError):
    """An integrity check of the run failed; nothing is published."""


# ---------------------------------------------------------------------------------------------------
# helpers for shareable numbers
# ---------------------------------------------------------------------------------------------------


def difference_shown(difference: int) -> int | str:
    """A difference of counts: 0, the number if at least 10 (in absolute value), else "<10"."""
    difference = int(difference)
    return SUPPRESSED if is_small(abs(difference)) else difference


def percent_shown(ones: int, total: int) -> float | str:
    """Share in percent of a yes / no feature; "<10" when the count behind it (yes or no) is hidden.

    A share with three decimals would let the reader calculate a hidden count, so it is hidden too.
    """
    if flag_count(ones, total) == SUPPRESSED:
        return SUPPRESSED
    return round(100 * int(ones) / int(total), 3)


def write_json_atomic(data: dict, path: Path, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use --overwrite after checking it.")
    partial = path.with_name(path.name + ".partial")
    try:
        partial.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        json.loads(partial.read_text(encoding="utf-8"))          # valid JSON before the final name appears
        partial.replace(path)
    finally:
        if partial.exists():
            partial.unlink()


# ---------------------------------------------------------------------------------------------------
# step 1: features from the cleaned text
# ---------------------------------------------------------------------------------------------------


def compute_text_columns(texts: list, pool=None, chunk_size: int = 2_000) -> tuple[dict, dict]:
    """F2 to F5 values and QA diagnostics for a list of cleaned texts (one list per column, same order).

    With a process pool the texts are cut into chunks that are analysed in parallel; ``Pool.map`` returns the
    chunks in the original order, so the result is the same as without a pool.
    """
    if pool is None:
        return TF.analyse_many(texts)
    chunks = [texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size)]
    features = {name: [] for name in TF.FEATURE_COLUMNS}
    diagnostics = {name: [] for name in TF.DIAGNOSTIC_COLUMNS}
    for part_features, part_diagnostics in pool.map(TF.analyse_many, chunks):
        for name in features:
            features[name].extend(part_features[name])
        for name in diagnostics:
            diagnostics[name].extend(part_diagnostics[name])
    return features, diagnostics


def read_sidecar(path: Path, rule: str, batch_size: int, max_batches: int, pool=None, log=print):
    """Stream the cleaned-text sidecar; returns the per-report frame (no text) and the text columns."""
    source = pq.ParquetFile(path)
    missing = [c for c in SIDECAR_COLUMNS if c not in source.schema_arrow.names]
    if missing:
        raise CheckFailed(f"{path.name} lacks columns {missing}")
    expected_rows = source.metadata.num_rows
    meta_parts, feature_parts, diagnostic_parts = [], [], []
    bad_version = bad_rule = 0
    for number, batch in enumerate(source.iter_batches(batch_size=batch_size, columns=SIDECAR_COLUMNS), start=1):
        if max_batches and number > max_batches:
            break
        frame = batch.to_pandas()
        bad_version += int((frame["rules_version"] != RULES_VERSION).sum())
        bad_rule += int((frame["cleaning_rule"] != rule).sum())
        if frame["text_clean"].isna().any():
            raise CheckFailed("Null cleaned text in the sidecar.")
        features, diagnostics = compute_text_columns(frame["text_clean"].tolist(), pool)
        meta_parts.append(frame[["note_id", "addendum_only_report", "text_n_words_clean"]].reset_index(drop=True))
        feature_parts.append(pd.DataFrame(features))
        diagnostic_parts.append(pd.DataFrame(diagnostics))
        if number % 5 == 0:
            log(f"  {sum(len(p) for p in meta_parts):,} of {expected_rows:,} reports processed ...")
    if not meta_parts:
        raise CheckFailed("No batches were processed.")
    meta = pd.concat(meta_parts, ignore_index=True)
    return (
        meta,
        pd.concat(feature_parts, ignore_index=True),
        pd.concat(diagnostic_parts, ignore_index=True),
        {"rows_in_sidecar": expected_rows, "bad_rules_version_rows": bad_version, "bad_cleaning_rule_rows": bad_rule},
    )


# ---------------------------------------------------------------------------------------------------
# step 2/3: metadata, split, F1
# ---------------------------------------------------------------------------------------------------


def read_metadata(processed: Path, note_ids: pd.Series, complete: bool) -> pd.DataFrame:
    dataset_path = processed / "dataset.parquet"
    split_path = processed / "subject_split.parquet"
    for path, columns in ((dataset_path, DATASET_COLUMNS), (split_path, ["subject_id", "split"])):
        if not path.is_file():
            raise CheckFailed(f"{path.name} not found in {processed}")
        missing = [c for c in columns if c not in pq.ParquetFile(path).schema_arrow.names]
        if missing:
            raise CheckFailed(f"{path.name} lacks columns {missing}")
    dataset = pq.read_table(dataset_path, columns=DATASET_COLUMNS).to_pandas()
    split = pq.read_table(split_path, columns=["subject_id", "split"]).to_pandas()
    dataset["subject_id"] = dataset["subject_id"].astype(str)
    split["subject_id"] = split["subject_id"].astype(str)
    if not dataset["note_id"].is_unique:
        raise CheckFailed("Duplicate note_id in the dataset.")
    if not split["subject_id"].is_unique:
        raise CheckFailed("Duplicate subject_id in the split manifest.")
    if not note_ids.is_unique:
        raise CheckFailed("Duplicate note_id in the cleaned-text sidecar.")
    if complete and len(dataset) != len(note_ids):
        raise CheckFailed("The sidecar and the dataset have a different number of reports.")
    keyed = pd.DataFrame({"note_id": note_ids.to_numpy()})
    merged = keyed.merge(dataset, on="note_id", how="left", validate="one_to_one", indicator=True)
    if (merged["_merge"] != "both").any():
        raise CheckFailed("Some reports of the sidecar are not in the dataset.")
    merged = merged.drop(columns="_merge")
    merged = merged.merge(split, on="subject_id", how="left", validate="many_to_one")
    if merged["split"].isna().any():
        raise CheckFailed("Some reports have no split assignment.")
    return merged


def preflight(processed: Path, sidecar_path: Path, rule: str, complete: bool) -> None:
    """Cheap checks of the input files, so that a problem costs seconds and not the half hour of the text analysis.

    Only the identifier and the two label columns of the sidecar are read (no text). The same conditions
    are checked again at the end of the run (``checks``), this is only the early warning.
    """
    names = pq.ParquetFile(sidecar_path).schema_arrow.names
    missing = [c for c in SIDECAR_COLUMNS if c not in names]
    if missing:
        raise CheckFailed(f"{sidecar_path.name} lacks columns {missing}")
    labels = pq.read_table(sidecar_path, columns=["note_id", "rules_version", "cleaning_rule"]).to_pandas()
    failed = []
    if (labels["rules_version"] != RULES_VERSION).any():
        failed.append("sidecar_rules_version_is_expected")
    if (labels["cleaning_rule"] != rule).any():
        failed.append("sidecar_cleaning_rule_is_expected")
    if failed:
        raise CheckFailed("Integrity checks failed: " + ", ".join(failed))
    info = read_metadata(processed, labels["note_id"], complete)
    if info[["main_exam_name", "modality_group", "n_regular_exam_lines"]].isna().any().any():
        raise CheckFailed("main_exam_name, modality_group or n_regular_exam_lines has missing values in the dataset.")
    try:
        lines_group(info["n_regular_exam_lines"])
    except ValueError as error:
        raise CheckFailed(f"dataset.parquet: {error}") from error


# ---------------------------------------------------------------------------------------------------
# step 5: summary
# ---------------------------------------------------------------------------------------------------


NOT_SHOWN = "pooled"       # a number that would let a hidden cell be calculated is replaced by this word

IMPRESSION_INPUT_ATOMS = (
    "impression_text",
    "no_impression_header__findings_input",
    "no_impression_header__full_text_input",
    "empty_impression_header__findings_input",
    "empty_impression_header__full_text_input",
)


def partition(cells: dict) -> dict:
    """One breakdown of all reports in scope into exclusive cells, published once.

    The total of the cells is public, so a cell between 1 and 9 is pooled with the two smallest other cells
    (small-cell rule). Anything that is a sum or a share of these cells ("marginals") may only be published when
    nothing is pooled, otherwise it would let the pooled cells be calculated. ``marginals_shown`` says which.
    """
    published, pooled = pool_small_cells(cells)
    return {
        "counts": published,
        "pooled_categories": pooled,
        "zero_categories": sorted(k for k, v in cells.items() if v == 0),
        "marginals_shown": not pooled,
    }


def breakdown(series: pd.Series, order: tuple) -> tuple[dict, dict]:
    """Cells of a categorical column (in the fixed ``order``) and their published partition."""
    counts = series.value_counts()
    cells = {k: int(counts.get(k, 0)) for k in order}
    if sum(cells.values()) != len(series):
        raise CheckFailed("A value outside the fixed list of categories was found: " + ", ".join(
            sorted(str(k) for k in counts.index if k not in order)))
    return cells, partition(cells)


def marginal(part: dict, cells: dict, names: list, n: int) -> dict:
    """Count and share of a union of cells; only shown when no cell of the partition is pooled."""
    if not part["marginals_shown"]:
        return {"reports": NOT_SHOWN, "pct": NOT_SHOWN}
    total = sum(cells[name] for name in names)
    return {"reports": total, "pct": round(100 * total / n, 3)}


def cell_share(part: dict, cells: dict, name: str, n: int) -> float | str:
    """Share of one cell; shown only if the cell itself is published (not pooled)."""
    if name in part["pooled_categories"]:
        return NOT_SHOWN
    return round(100 * cells[name] / n, 3)


def flag_summary(count: int, n: int) -> dict:
    """A yes / no feature: the count and the share, both hidden if the yes- or the no-side is between 1 and 9."""
    return {"reports": flag_count(count, n), "pct": percent_shown(count, n)}


def published_cell(part: dict, cells: dict, name: str):
    """The count of a cell if it is published as a number, else NOT_SHOWN."""
    return cells[name] if name not in part["pooled_categories"] else NOT_SHOWN


def accept_count(shown, true_value: int, reference: int, tolerance_reports: int) -> dict:
    """A published count against the EDA reference (a public number).

    ``shown`` is the number as published (an integer) or NOT_SHOWN; the difference and the tolerance check of a
    number that is not published are not published either (the reference is public, so the difference would
    give the number away).
    """
    if not isinstance(shown, int):
        return {"observed": shown, "reference_eda": int(reference), "difference": NOT_SHOWN,
                "tolerance_reports": int(tolerance_reports), "within_tolerance": NOT_SHOWN,
                "_true_within": abs(int(true_value) - int(reference)) <= tolerance_reports}
    difference = shown - int(reference)
    return {
        "observed": shown,
        "reference_eda": int(reference),
        "difference": difference_shown(difference),
        "tolerance_reports": int(tolerance_reports),
        "within_tolerance": abs(difference) <= tolerance_reports,
        "_true_within": abs(difference) <= tolerance_reports,
    }


def accept_share(shown, true_pct: float, reference_pct: float) -> dict:
    """A published share (float) against the EDA share, or the same words when the share is not published."""
    within = abs(round(true_pct, 3) - reference_pct) <= SHARE_TOLERANCE_POINTS
    if not isinstance(shown, float):
        return {"observed_pct": shown, "reference_eda_pct": reference_pct, "difference_points": NOT_SHOWN,
                "tolerance_points": SHARE_TOLERANCE_POINTS, "within_tolerance": NOT_SHOWN, "_true_within": within}
    return {
        "observed_pct": shown,
        "reference_eda_pct": reference_pct,
        "difference_points": round(shown - reference_pct, 3),
        "tolerance_points": SHARE_TOLERANCE_POINTS,
        "within_tolerance": within,
        "_true_within": within,
    }


def build_scope_summary(frame: pd.DataFrame, diagnostics: pd.DataFrame, n_scope: int, lookup: dict) -> tuple[dict, dict]:
    """Aggregates of the reports in scope (train, addendum-only excluded), and the cells behind them.

    ``frame`` and ``diagnostics`` are already restricted to the scope. Every group of numbers that add up to the
    number of reports is published once, as a partition; yes / no features are published with ``flag_summary``.
    Returns ``(summary, cells)``; ``cells`` holds the true cells for the acceptance check and is never written.
    """
    n = n_scope
    cells: dict = {}
    summary: dict = {}

    # structure: header presence, core sections (F2) and weak structure
    core_cells, core = breakdown(frame["n_core_sections"].astype(str), tuple("012345"))
    cells["core"] = (core_cells, core)
    summary["structure"] = {
        "any_header": flag_summary(int(diagnostics["has_any_header"].sum()), n),
        "n_core_sections": core,
        "weak_struct": marginal(core, core_cells, ["0", "1"], n),
    }

    # impression and the text input of the section-based model: ONE partition (the missing / empty / present
    # impression and the source of the input are linked: findings + full text = missing + empty)
    source = frame["section_input_source"]
    missing = frame["impression_missing"] == 1
    empty = diagnostics["impression_empty"] == 1
    atoms = {
        "impression_text": int((source == "impression").sum()),
        "no_impression_header__findings_input": int((missing & (source == "findings")).sum()),
        "no_impression_header__full_text_input": int((missing & (source == "full")).sum()),
        "empty_impression_header__findings_input": int((empty & (source == "findings")).sum()),
        "empty_impression_header__full_text_input": int((empty & (source == "full")).sum()),
    }
    if sum(atoms.values()) != n:
        raise CheckFailed("The impression / input partition does not add up to the reports in scope.")
    impression = partition(atoms)
    cells["impression"] = (atoms, impression)
    no_header = ["no_impression_header__findings_input", "no_impression_header__full_text_input"]
    empty_header = ["empty_impression_header__findings_input", "empty_impression_header__full_text_input"]
    summary["impression_and_input"] = {
        "partition": impression,
        "marginals": {
            "impression_header_missing": marginal(impression, atoms, no_header, n),
            "impression_header_without_text": marginal(impression, atoms, empty_header, n),
            "impression_present": marginal(impression, atoms, ["impression_text", *empty_header], n),
            "input_from_impression": marginal(impression, atoms, ["impression_text"], n),
            "input_from_findings": marginal(
                impression, atoms, [a for a in atoms if a.endswith("findings_input")], n),
            "input_from_full_text": marginal(
                impression, atoms, [a for a in atoms if a.endswith("full_text_input")], n),
        },
    }
    summary["section_diagnostics"] = {
        "impression_text_ends_at_unmapped_header": flag_summary(int(diagnostics["impression_stops_at_other_header"].sum()), n),
        "canonical_section_with_several_headers": flag_summary(int(diagnostics["has_repeated_section"].sum()), n),
    }

    # comparison category (F3)
    comparison_cells, comparison = breakdown(frame["comparison_category"], TF.COMPARISON_CATEGORIES)
    cells["comparison"] = (comparison_cells, comparison)
    summary["comparison"] = {"category": comparison}

    # language families (F4)
    summary["language"] = {
        name: {
            **flag_summary(int(frame[f"lang_{name}"].sum()), n),
            "extra_reports_if_wrapped_lines_are_joined": flag_summary(int(diagnostics[f"normalised_extra_{name}"].sum()), n),
        }
        for name in TF.LANGUAGE_FAMILIES
    }
    families_cells, families = breakdown(frame["n_language_families"].astype(str), tuple("0123456"))
    summary["language"]["n_language_families"] = families

    # planned markers (F5); the pending marker is the pending cell of the comparison partition
    markers = {
        name: flag_summary(int(frame[name].sum()), n)
        for name in ("marker_announced", "marker_birads0", "marker_prior_retrieval", "marker_any")
    }
    pending = published_cell(comparison, comparison_cells, "pending")
    markers["marker_comparison_pending"] = (
        {"reports": pending, "pct": cell_share(comparison, comparison_cells, "pending", n)}
        if isinstance(pending, int) else {"reports": NOT_SHOWN, "pct": NOT_SHOWN}
    )
    summary["markers"] = dict(sorted(markers.items()))

    # relative length (F1)
    rel = frame["rel_log_length"]
    groups = relative_length_group(rel).astype(str)
    group_cells, group_part = breakdown(groups, RELATIVE_LENGTH_LABELS)
    source_cells, source_part = breakdown(frame["rel_length_source"], SOURCES)
    summary["relative_length"] = {
        "min_stratum_reports": int(lookup["min_reports"]),
        "n_strata_stored": int(lookup["n_strata_stored"]),
        "groups": group_part,
        "much_longer_pct": cell_share(group_part, group_cells, "much_longer", n),
        "much_shorter_pct": cell_share(group_part, group_cells, "much_shorter", n),
        "reference_level": source_part,
        "median_relative_length": round(float(rel.median()), 4),
    }
    return summary, cells


def build_acceptance(frame: pd.DataFrame, diagnostics: pd.DataFrame, summary: dict, cells: dict, n_scope: int) -> dict:
    """Comparison with the values of the EDA (reported, not enforced: see the tolerances above).

    Only numbers that the summary publishes are shown; for a number that is pooled or hidden the difference to the
    (public) EDA value is hidden as well.
    """
    exact = int(round(EXACT_TOLERANCE_FRACTION * n_scope))
    announced = int(round(ANNOUNCEMENT_TOLERANCE_FRACTION * n_scope))
    ref = EDA_REFERENCE
    n = n_scope
    core_cells, core = cells["core"]
    impression_cells, impression = cells["impression"]
    comparison_cells, comparison = cells["comparison"]
    structure = summary["structure"]
    weak = structure["weak_struct"]["reports"]
    n_header = int(diagnostics["has_any_header"].sum())
    present_true = sum(impression_cells[a] for a in ("impression_text", *[k for k in impression_cells if k.startswith("empty")]))
    present_shown = summary["impression_and_input"]["marginals"]["impression_present"]["pct"]
    any_header_shown = structure["any_header"]["pct"]

    accept: dict = {
        "weak_struct": accept_count(weak, core_cells["0"] + core_cells["1"], ref["weak_struct"], exact),
        "any_header_pct": accept_share(any_header_shown, 100 * n_header / n, ref["any_header_share_pct"]),
        "impression_present_pct": accept_share(present_shown, 100 * present_true / n, ref["impression_present_share_pct"]),
        "comparison": {
            name: accept_count(published_cell(comparison, comparison_cells, name), comparison_cells[name], value, exact)
            for name, value in ref["comparison"].items()
        },
        "language_pct": {
            name: accept_share(summary["language"][name]["pct"], 100 * int(frame[f"lang_{name}"].sum()) / n, value)
            for name, value in ref["language_share_pct"].items()
        },
        "marker_comparison_pending": accept_count(
            summary["markers"]["marker_comparison_pending"]["reports"], comparison_cells["pending"],
            ref["marker_comparison_pending"], exact),
        "marker_announced": accept_count(
            summary["markers"]["marker_announced"]["reports"], int(frame["marker_announced"].sum()),
            ref["marker_announced"], announced),
        "marker_any": accept_count(
            summary["markers"]["marker_any"]["reports"], int(frame["marker_any"].sum()), ref["marker_any"], announced),
    }
    verdicts: list[bool] = []

    def walk(node):
        if isinstance(node, dict):
            if "_true_within" in node:
                verdicts.append(bool(node.pop("_true_within")))
            else:
                for value in node.values():
                    walk(value)

    walk(accept)
    accept["all_within_tolerance"] = all(verdicts)
    # Short sentences: the leak guard treats any string of more than 200 characters in results/ as possible free text.
    accept["tolerance_notes"] = [
        "Tolerances are fixed before the run: exact references 0.005 % of the reports in scope, shares 0.06 points, "
        "announcement-based references 0.04 %.",
        "EDA 5.3d classified mentions in the original text with priority header > reference > announcement; "
        "C7 5.1 uses the cleaned text without priority.",
        "A difference outside the tolerance is reported, not hidden, and has to be explained before the features are used.",
        "The difference to a number that is pooled or hidden in the summary is hidden too.",
    ]
    return accept


# ---------------------------------------------------------------------------------------------------
# the main run
# ---------------------------------------------------------------------------------------------------


def paths_for(processed: Path, results_dir: Path, rule: str, debug: bool) -> dict:
    stem = f"text_features_{rule}" + ("_debug" if debug else "")
    return {
        "sidecar": processed / ("text_clean.parquet" if rule == "R1" else "text_clean_R2.parquet"),
        "features": processed / f"{stem}.parquet",
        "lookup": processed / f"relative_length_lookup_{rule}{'_debug' if debug else ''}.json",
        "summary": (processed / f"{stem}_summary.json") if debug else
                   results_dir / ("text_features_summary.json" if rule == "R1" else "text_features_summary_R2.json"),
    }


def run(
    processed: Path,
    results_dir: Path,
    rule: str = "R1",
    batch_size: int = 50_000,
    debug_max_batches: int = 0,
    overwrite: bool = False,
    workers: int = 1,
    log=print,
) -> dict:
    """Compute and write the features of one cleaning rule; returns the summary that was written."""
    if rule not in VALID_RULES:
        raise ValueError(f"rule must be one of {sorted(VALID_RULES)}")
    if batch_size <= 0 or debug_max_batches < 0 or workers < 1:
        raise ValueError("batch_size must be > 0, debug_max_batches >= 0 and workers >= 1")
    debug = debug_max_batches > 0
    complete = not debug
    out = paths_for(processed, results_dir, rule, debug)
    if not out["sidecar"].is_file():
        raise CheckFailed(f"{out['sidecar'].name} not found in {processed}. Run 03_clean_text.py first "
                          f"(CLEAN_RULE={rule}).")
    for key in ("features", "lookup", "summary"):
        if out[key].exists() and not overwrite:
            raise FileExistsError(f"{out[key]} already exists. Use --overwrite after checking it.")

    log(f"Text rule {rule} ({RULES_VERSION}); features {TF.TEXT_FEATURES_VERSION}; sections {SECTIONS_VERSION}"
        f"; mode {'FULL' if complete else 'DEBUG'}")
    log("Checking the input files (no text is read) ...")
    preflight(processed, out["sidecar"], rule, complete)
    log("Step 1/4: features from the cleaned text ...")
    if workers == 1:
        meta, features, diagnostics, sidecar_stats = read_sidecar(
            out["sidecar"], rule, batch_size, debug_max_batches, None, log)
    else:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            meta, features, diagnostics, sidecar_stats = read_sidecar(
                out["sidecar"], rule, batch_size, debug_max_batches, pool, log)
    n_rows = len(meta)

    log("Step 2/4: metadata and split ...")
    info = read_metadata(processed, meta["note_id"], complete)
    is_train = (info["split"] == "train").to_numpy()
    addendum_only = meta["addendum_only_report"].astype(bool).to_numpy()
    scope = is_train & ~addendum_only

    log("Step 3/4: F1 relative length (lookup fitted on train) ...")
    exam, modality, lines = info["main_exam_name"], info["modality_group"], info["n_regular_exam_lines"]
    words = meta["text_n_words_clean"]
    if not scope.any():
        raise CheckFailed("No train reports in scope.")
    lookup = fit_lookup(exam[scope], modality[scope], lines[scope], words[scope])
    rel, source = apply_lookup(lookup, exam, modality, lines, words)

    table = pd.DataFrame({"note_id": meta["note_id"].to_numpy()})
    table["text_rule"] = rule
    table["rules_version"] = RULES_VERSION
    table["sections_version"] = SECTIONS_VERSION
    table["text_features_version"] = TF.TEXT_FEATURES_VERSION
    table["relative_length_version"] = RELATIVE_LENGTH_VERSION
    table["provisional"] = np.int8(1 if TF.PROVISIONAL else 0)
    for name in features.columns:
        table[name] = features[name].to_numpy()
    table["rel_log_length"] = rel.to_numpy()
    table["rel_length_source"] = source.to_numpy()

    checks = {
        "sidecar_rules_version_is_expected": sidecar_stats["bad_rules_version_rows"] == 0,
        "sidecar_cleaning_rule_is_expected": sidecar_stats["bad_cleaning_rule_rows"] == 0,
        "note_id_unique": bool(table["note_id"].is_unique),
        "row_count_matches_sidecar": (n_rows == sidecar_stats["rows_in_sidecar"]) or not complete,
        "weak_struct_equals_at_most_one_core_section": bool((table["weak_struct"] == (table["n_core_sections"] <= 1)).all()),
        "marker_any_is_the_union": bool(
            (table["marker_any"] == table[["marker_announced", "marker_comparison_pending", "marker_birads0",
                                           "marker_prior_retrieval"]].max(axis=1)).all()),
        "n_language_families_is_the_sum": bool(
            (table["n_language_families"] == table[[f"lang_{n}" for n in TF.LANGUAGE_FAMILIES]].sum(axis=1)).all()),
        "pending_marker_equals_pending_category": bool(
            (table["marker_comparison_pending"] == (table["comparison_category"] == "pending")).all()),
        "categories_are_in_the_fixed_lists": bool(
            table["comparison_category"].isin(TF.COMPARISON_CATEGORIES).all()
            and table["section_input_source"].isin(INPUT_SOURCES).all()
            and table["rel_length_source"].isin(SOURCES).all()),
        "impression_input_only_if_impression_present": bool(
            ((table["section_input_source"] != "impression") | (table["impression_missing"] == 0)).all()),
        "no_missing_relative_length": bool(table["rel_log_length"].notna().all()),
        "lookup_fitted_on_train_reports_only": int(lookup["n_fit_reports"]) == int(scope.sum()),
    }
    failed = [name for name, ok in checks.items() if ok is not True]
    if failed:
        raise CheckFailed("Integrity checks failed: " + ", ".join(failed))
    # Reported, not fatal: a sanity check of F1 (the median of the relative length is 0 by construction in
    # every stored stratum, so it has to be close to 0 over the train reports).
    soft_checks = {"relative_length_median_within_0.05_of_zero_on_train": bool(abs(float(rel[scope].median())) < 0.05)}

    n_scope = int(scope.sum())
    n_train = int(is_train.sum())
    if is_small(n_train - n_scope):
        raise CheckFailed("The number of addendum-only reports in the train split is between 1 and 9: the train "
                          "size and the size of the scope together would reveal it. Review the small-cell rule "
                          "before publishing.")

    summary: dict = {
        "script_version": SCRIPT_VERSION,
        "text_rule": rule,
        "rules_version": RULES_VERSION,
        "sections_version": SECTIONS_VERSION,
        "text_features_version": TF.TEXT_FEATURES_VERSION,
        "relative_length_version": RELATIVE_LENGTH_VERSION,
        "provisional": bool(TF.PROVISIONAL),
        "run_mode": "full" if complete else "debug",
        "complete_run": complete,
        "input_files": {"sidecar": out["sidecar"].name, "dataset": "dataset.parquet", "split": "subject_split.parquet"},
        "output_file": out["features"].name,
        "n_rows": n_rows,
        "n_train_reports": n_train,
        "n_reports_in_scope": n_scope,
        "scope": "train split, addendum-only reports excluded (as in the EDA); validation and test are not counted",
        "checks": checks,
        "soft_checks": soft_checks,
    }
    if rule == "R1":
        scope_frame = table.loc[scope]
        scope_diag = diagnostics.loc[scope]
        scope_summary, cells = build_scope_summary(scope_frame, scope_diag, n_scope, lookup)
        summary.update(scope_summary)
        if complete:
            summary["acceptance_vs_eda"] = build_acceptance(scope_frame, scope_diag, summary, cells, n_scope)
    else:
        summary["feature_counts"] = (
            "not published for R2: together with the R1 counts they would reveal small differences; "
            "see text_features_r1_vs_r2.json (run with --compare)"
        )
    log("Step 4/4: writing outputs ...")
    meta_schema = OUTPUT_SCHEMA.with_metadata({
        b"text_rule": rule.encode(), b"rules_version": RULES_VERSION.encode(),
        b"text_features_version": TF.TEXT_FEATURES_VERSION.encode(),
        b"provisional": b"1" if TF.PROVISIONAL else b"0",
    })
    arrow_table = pa.Table.from_pandas(table, schema=meta_schema, preserve_index=False)
    out["features"].parent.mkdir(parents=True, exist_ok=True)
    partial = out["features"].with_name(out["features"].name + ".partial")
    try:
        pq.write_table(arrow_table, partial, compression="zstd")
        if pq.read_metadata(partial).num_rows != n_rows:
            raise CheckFailed("Written row count differs from processed rows.")
        partial.replace(out["features"])
    finally:
        if partial.exists():
            partial.unlink()
    write_json_atomic(lookup, out["lookup"], overwrite=True)      # existing files were checked at the start
    write_json_atomic(summary, out["summary"], overwrite)
    log(f"Done. rows={n_rows:,}; train reports in scope={n_scope:,}")
    log(f"Features: {out['features']}")
    log(f"Summary:  {out['summary']}")
    acceptance = summary.get("acceptance_vs_eda")
    if acceptance is not None and not acceptance["all_within_tolerance"]:
        log("ATTENTION: some values differ from the EDA references by more than the tolerance; "
            "see acceptance_vs_eda in the summary. Explain the differences before using the features.")
    return summary


# ---------------------------------------------------------------------------------------------------
# R1 versus R2
# ---------------------------------------------------------------------------------------------------


def compare_rules(processed: Path, results_dir: Path, overwrite: bool = False, log=print) -> dict:
    """Rows of the train scope whose feature values differ between the R1 and the R2 text.

    R2 cuts more text than R1 and nothing else, so a feature can only differ in a report whose cleaned text
    differs (its word count is lower under R2). That number is the denominator of every count here, and a
    change outside those reports stops the run.
    """
    first, second = (processed / f"text_features_{r}.parquet" for r in ("R1", "R2"))
    for path in (first, second):
        if not path.is_file():
            raise CheckFailed(f"{path.name} not found: run this script for R1 and for R2 first.")
    columns = ["note_id", "text_features_version", "rules_version", *COMPARE_COLUMNS, "rel_log_length"]
    a = pq.read_table(first, columns=columns).to_pandas()
    b = pq.read_table(second, columns=columns).to_pandas()
    if not a["note_id"].is_unique or not b["note_id"].is_unique or set(a["note_id"]) != set(b["note_id"]):
        raise CheckFailed("R1 and R2 feature files do not describe the same reports.")
    if a["text_features_version"].nunique() != 1 or set(a["text_features_version"]) != set(b["text_features_version"]):
        raise CheckFailed("R1 and R2 were computed with different feature versions.")
    if set(a["rules_version"]) != set(b["rules_version"]):
        raise CheckFailed("R1 and R2 were computed with different cleaning-rule versions.")
    b = b.set_index("note_id").loc[a["note_id"]].reset_index()

    info = read_metadata(processed, a["note_id"], complete=True)
    flags = {}
    words = {}
    for rule, name in (("R1", "text_clean.parquet"), ("R2", "text_clean_R2.parquet")):
        sidecar_path = processed / name
        if not sidecar_path.is_file():
            raise CheckFailed(f"{name} not found in {processed}")
        sidecar = pq.read_table(
            sidecar_path, columns=["note_id", "addendum_only_report", "text_n_words_clean"]).to_pandas()
        sidecar = sidecar.set_index("note_id").loc[a["note_id"]]
        flags[rule] = sidecar["addendum_only_report"].to_numpy()
        words[rule] = sidecar["text_n_words_clean"].to_numpy()
    same_flags = bool((flags["R1"] == flags["R2"]).all())
    # the scope is defined by the main rule R1; a report that is addendum-only under one rule only is reported
    scope = ((info["split"] == "train").to_numpy()) & (flags["R1"] == 0)
    n_scope = int(scope.sum())
    text_differs = words["R1"] != words["R2"]
    n_text_differs = int((scope & text_differs).sum())

    changed = {}
    outside = 0
    for column in COMPARE_COLUMNS:
        differs = a[column].to_numpy() != b[column].to_numpy()
        changed[column] = int((scope & differs).sum())
        outside += int((scope & differs & ~text_differs).sum())
    rel_difference = np.abs(a.loc[scope, "rel_log_length"].to_numpy() - b.loc[scope, "rel_log_length"].to_numpy())
    changed["rel_log_length_by_more_than_threshold"] = int((rel_difference > RELATIVE_LENGTH_MATERIAL_CHANGE).sum())
    if outside:
        raise CheckFailed("A feature differs between R1 and R2 in a report whose cleaned text is the same.")

    summary = {
        "script_version": SCRIPT_VERSION,
        "rules_version": sorted(set(a["rules_version"]))[0],
        "text_features_version": sorted(set(a["text_features_version"]))[0],
        "provisional": bool(TF.PROVISIONAL),
        "scope": "train split, addendum-only reports excluded; validation and test are not counted",
        "n_reports_in_scope": n_scope,
        "addendum_only_flags_identical_in_R1_and_R2": same_flags,
        "reports_whose_cleaned_text_differs": 0 if n_text_differs == 0 else difference_shown(n_text_differs),
        "changes_only_where_the_cleaned_text_differs": True,
        "note": "a feature can differ only in the reports whose cleaned text differs; counts are out of that number",
        "relative_length_material_change_log_units": RELATIVE_LENGTH_MATERIAL_CHANGE,
        "rows_that_differ_between_R1_and_R2": {
            name: (0 if count == 0 else difference_shown(count)) for name, count in changed.items()
        },
        "max_abs_relative_length_difference": round(float(rel_difference.max()), 4) if n_scope else 0.0,
    }
    write_json_atomic(summary, results_dir / "text_features_r1_vs_r2.json", overwrite)
    log(f"Wrote {results_dir / 'text_features_r1_vs_r2.json'}; train reports whose cleaned text differs: "
        f"{summary['reports_whose_cleaned_text_differs']}")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--text-rule", default="R1", choices=sorted(VALID_RULES))
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--debug-max-batches", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1,
                        help="processes for the text analysis (same result for any number; default 1)")
    parser.add_argument("--compare", action="store_true", help="compare the R1 and the R2 feature files")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    from addenda.config import load_config      # local settings; imported here so the module imports without them

    processed = Path(load_config().processed)
    results_dir = REPO_ROOT / "results"
    try:
        if args.compare:
            compare_rules(processed, results_dir, overwrite=args.overwrite)
        else:
            run(processed, results_dir, args.text_rule, args.batch_size, args.debug_max_batches, args.overwrite,
                args.workers)
    except (CheckFailed, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())