#!/usr/bin/env python3
"""Audit the canonical dataset and create patient-level data partitions.

M10 (2026-10-18, BCR-6): the period bins of `approx_exam_period_share_by_split` now come from
`addenda.periods` (the EDA notebooks use the same definition). The bins and the output are
identical to v1.1.7, so the version number is unchanged (checked by comparing split_summary.json).

Version 1.1.7-B-reviewed — BCR-10: the reference checks use the total number of excluded links and
the number of addenda without a valid original report (the build summary no longer publishes the
small per-reason counts or the orphan count). New checks: the published exclusion reasons add up
and show no cell below the minimum, and the private link statistics are not in the summary.

Version 1.1.5-B-reviewed — audit schema updated for BCR-2.
The four obsolete inline-addendum indicators are no longer required.
Text cleaning remains a separate data-preparation step.

Version 1.1 — paths from the team config (config.yaml), audit of the new v1.1
columns, reference checks against the Data Understanding results, split
stability check and additional balance diagnostics. The split algorithm and salt
are unchanged, so every patient keeps the partition assigned in v1.0.

Inputs (local only):
    data/processed/dataset.parquet
    data/processed/build_summary.json

Outputs (local only unless explicitly described otherwise):
    data/processed/subject_split.parquet   RESTRICTED: contains subject_id
    data/processed/split_summary.json      aggregate counts only

The split is deterministic and patient-level. Every report belonging to the
same subject_id receives the same partition, preventing patient overlap across
train, validation and test.

Default proportions:
    train      70%
    validation 15%
    test       15%

The assignment uses SHA-256 rather than Python's built-in hash, whose value can
change across processes. The held-out test partition should remain unused for
EDA, feature selection, hyperparameter tuning and model selection.

Usage from the repository root (environment activated):
    python scripts/02_audit_and_split.py

Set AUDIT_REFERENCE_STRICT=0 to report (instead of fail on) deviations from the
Data Understanding reference numbers, e.g. for smoke tests on partial data.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from addenda.config import load_config
from addenda.periods import exam_period


SCRIPT_VERSION = "1.1.7-B-reviewed"

PROCESSED_DIR = Path(load_config().processed)
REFERENCE_STRICT = os.environ.get("AUDIT_REFERENCE_STRICT", "1") != "0"
DATASET = PROCESSED_DIR / "dataset.parquet"
BUILD_SUMMARY = PROCESSED_DIR / "build_summary.json"
OUT_SUBJECT_SPLIT = PROCESSED_DIR / "subject_split.parquet"
OUT_SUMMARY = PROCESSED_DIR / "split_summary.json"

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15

# Freeze this value once the first official split has been generated.
SPLIT_SALT = "mimic-radiology-addenda-v1"
HASH_BUCKETS = 1_000_000

REQUIRED_COLUMNS = [
    "note_id",
    "subject_id",
    "hadm_id",
    "n_addenda",
    "has_addendum",
    # added in v1.1.6 (BCR-3, decision record C7)
    "addendum_pathology_correlation",
    "has_unplanned_addendum",
    "n_exam_lines",
    "n_regular_exam_lines",
    "n_exam_codes_unique",
    "n_cpt_code_rows",
    "has_exam_name",
    "has_cpt",
    "has_hadm_id",
    "gender",
    "admission_type",
    "age_at_report",
    "text_n_chars",
    "text_n_words",
    # added in v1.1
    "main_exam_unknown",
    "modality_group",
    "combined_exam",
    "interventional",
    "exam_during_stay",
    "exam_in_ed",
    "has_ed_timestamps",
    "exam_before_admission",
    "exam_within_24h_before_admission",
    "short_report",
    "approx_exam_year",
    "anchor_year_group",
]

MIN_CELL = 10   # counts below this are never published (same threshold as the build)
PRIVATE_LINK_STATS = ("orphan_addenda", "requested_link_note_ids_found")   # same list as in 01

# Reference numbers established in the Data Understanding notebook (DU 4.1–4.5).
# The build must reproduce them exactly on the full MIMIC-IV-Note v2.2 data.
REFERENCE = {
    "candidate_links_unique": 25_735,
    "valid_pairs": 25_600,
    "excluded_links_total": 135,
    "addenda_without_valid_parent": 120,
    "eligible_rows": 2_295_635,
}


def log(message: str) -> None:
    print(message, flush=True)


def require(path: Path) -> None:
    if not path.is_file():
        raise SystemExit(f"ERROR: missing required file: {path}")


def load_build_summary() -> dict:
    require(BUILD_SUMMARY)
    return json.loads(BUILD_SUMMARY.read_text(encoding="utf-8"))


def parquet_schema_and_rows() -> tuple[list[str], int]:
    parquet_file = pq.ParquetFile(DATASET)
    return parquet_file.schema_arrow.names, parquet_file.metadata.num_rows


def deterministic_bucket(subject_id: str) -> int:
    value = f"{SPLIT_SALT}|{subject_id}".encode("utf-8")
    digest = hashlib.sha256(value).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % HASH_BUCKETS


def bucket_to_split(bucket: int) -> str:
    train_end = int(TRAIN_FRACTION * HASH_BUCKETS)
    validation_end = int((TRAIN_FRACTION + VALIDATION_FRACTION) * HASH_BUCKETS)
    if bucket < train_end:
        return "train"
    if bucket < validation_end:
        return "validation"
    return "test"


def percentage(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def run_audit(frame: pd.DataFrame, expected: dict) -> dict[str, bool]:
    expected_rows = int(expected["dataset"]["eligible_rows"])
    expected_positives = int(expected["dataset"]["positives"])

    checks = {
        "row_count_matches_build_summary": len(frame) == expected_rows,
        "note_id_has_no_missing_values": bool(frame["note_id"].notna().all()),
        "subject_id_has_no_missing_values": bool(frame["subject_id"].notna().all()),
        "note_id_is_unique": bool(frame["note_id"].is_unique),
        "outcome_is_binary": bool(frame["has_addendum"].isin([0, 1]).all()),
        "positive_count_matches_build_summary": int(frame["has_addendum"].sum())
        == expected_positives,
        "outcome_columns_are_binary": bool(
            frame[["addendum_pathology_correlation", "has_unplanned_addendum"]].isin([0, 1]).all().all()
        ),
        "type_a_only_on_reports_with_addendum": bool(
            frame["addendum_pathology_correlation"].le(frame["has_addendum"]).all()
        ),
        "unplanned_equals_addendum_minus_type_a": bool(
            frame["has_unplanned_addendum"]
            .eq(frame["has_addendum"] - frame["addendum_pathology_correlation"]).all()
        ),
        "outcome_matches_n_addenda": bool(
            frame["has_addendum"].eq(frame["n_addenda"].gt(0).astype("int8")).all()
        ),
        "text_character_count_is_positive": bool(frame["text_n_chars"].gt(0).all()),
        "text_word_count_is_positive": bool(frame["text_n_words"].gt(0).all()),
        "exam_name_flag_matches_count": bool(
            frame["has_exam_name"]
            .eq(frame["n_exam_lines"].gt(0).astype("int8"))
            .all()
        ),
        "regular_lines_not_more_than_all_lines": bool(
            frame["n_regular_exam_lines"].le(frame["n_exam_lines"]).all()
        ),
        "cpt_flag_matches_count": bool(
            frame["has_cpt"].eq(frame["n_cpt_code_rows"].gt(0).astype("int8")).all()
        ),
        "hadm_flag_matches_identifier": bool(
            frame["has_hadm_id"].eq(frame["hadm_id"].notna().astype("int8")).all()
        ),
        "age_is_missing_or_in_expected_range": bool(
            frame["age_at_report"].dropna().between(0, 91).all()
        ),
        # v1.1 checks
        "age_is_complete": bool(frame["age_at_report"].notna().all()),
        "modality_group_has_no_missing_values": bool(frame["modality_group"].notna().all()),
        "binary_flags_are_binary": bool(
            frame[
                [
                    "main_exam_unknown",
                    "combined_exam",
                    "interventional",
                    "exam_during_stay",
                    "exam_in_ed",
                    "has_ed_timestamps",
                    "exam_before_admission",
                    "exam_within_24h_before_admission",
                    "short_report",
                ]
            ].isin([0, 1]).all().all()
        ),
        "within_24h_implies_before_admission": bool(
            frame["exam_within_24h_before_admission"]
            .le(frame["exam_before_admission"])
            .all()
        ),
        "nonnegative_metadata_counts": bool(
            frame[
                [
                    "n_addenda",
                    "n_exam_lines",
                    "n_regular_exam_lines",
                    "n_exam_codes_unique",
                    "n_cpt_code_rows",
                ]
            ]
            .ge(0)
            .all()
            .all()
        ),
    }
    return checks


def reference_checks(build: dict) -> dict[str, bool]:
    """Compare the build summary with the Data Understanding reference numbers."""
    links = build["links"]
    excluded_total = build["detail"]["candidate_links_unique"] - links["valid_pairs"]
    observed = {
        "candidate_links_unique": build["detail"]["candidate_links_unique"],
        "valid_pairs": links["valid_pairs"],
        "excluded_links_total": excluded_total,
        "addenda_without_valid_parent": links["addenda_without_valid_parent"],
        "eligible_rows": build["dataset"]["eligible_rows"],
    }
    checks = {f"reference_{key}": int(observed[key]) == value for key, value in REFERENCE.items()}
    checks["reference_all_valid_pairs_share_note_seq"] = (
        links["valid_pairs_with_same_note_seq"] == links["valid_pairs"]
    )
    # BCR-10 (outline M1): no small cell, shown or derivable, in the link statistics.
    published = links["excluded_reason_counts"]
    shown = [int(v) for v in published.values() if not str(v).startswith("<")]
    hidden = len(shown) < len(published)
    checks["excluded_reasons_add_up"] = (sum(shown) <= excluded_total) if hidden else (sum(shown) == excluded_total)
    checks["excluded_reasons_no_small_cell"] = all(n >= MIN_CELL for n in shown)
    checks["addenda_without_valid_parent_matches_counts"] = (
        links["addenda_without_valid_parent"] == links["note_type_counts"]["AR"] - links["valid_pairs"]
    )
    checks["private_link_stats_not_published"] = not set(PRIVATE_LINK_STATS) & set(links)
    return checks


def distribution_by_split(frame: pd.DataFrame, column: str) -> dict:
    """Share of reports per category within each split (aggregate only)."""
    table = pd.crosstab(frame[column].astype("string").fillna("missing"), frame["split"],
                        normalize="columns")
    return {split: {str(k): round(float(v), 4) for k, v in table[split].items()}
            for split in table.columns}


def build_subject_manifest(frame: pd.DataFrame) -> pd.DataFrame:
    subjects = pd.DataFrame(
        {"subject_id": frame["subject_id"].drop_duplicates().astype("string")}
    ).reset_index(drop=True)
    subjects["split_bucket"] = subjects["subject_id"].map(deterministic_bucket).astype(
        "int32"
    )
    subjects["split"] = subjects["split_bucket"].map(bucket_to_split).astype("string")

    if not subjects["subject_id"].is_unique:
        raise RuntimeError("The subject-level split manifest is not unique by subject_id.")
    if not subjects["split"].isin(["train", "validation", "test"]).all():
        raise RuntimeError("An unexpected split label was generated.")
    return subjects


def summarize_partition(frame: pd.DataFrame, split_name: str) -> dict:
    part = frame.loc[frame["split"].eq(split_name)]
    rows = int(len(part))
    positives = int(part["has_addendum"].sum())
    type_a = int(part["addendum_pathology_correlation"].sum())
    unplanned = int(part["has_unplanned_addendum"].sum())
    subjects = int(part["subject_id"].nunique())
    positive_subjects = int(
        part.loc[part["has_addendum"].eq(1), "subject_id"].nunique()
    )
    return {
        "reports": rows,
        "report_fraction": percentage(rows, len(frame)),
        "subjects": subjects,
        "positive_reports": positives,
        "positive_rate": percentage(positives, rows),
        # candidate classifications (C7); has_addendum stays the reference outcome
        "type_a_reports": type_a,
        "type_a_share_of_positives": percentage(type_a, positives),
        "unplanned_reports": unplanned,
        "unplanned_rate": percentage(unplanned, rows),
        "subjects_with_at_least_one_positive_report": positive_subjects,
        "with_hadm_id": int(part["has_hadm_id"].sum()),
        "with_exam_name": int(part["has_exam_name"].sum()),
        "with_regular_main_exam": int(part["main_exam_unknown"].eq(0).sum()),
        "with_cpt": int(part["has_cpt"].sum()),
        "with_age_at_report": int(part["age_at_report"].notna().sum()),
    }


def main() -> int:
    if abs(TRAIN_FRACTION + VALIDATION_FRACTION + TEST_FRACTION - 1.0) > 1e-12:
        raise RuntimeError("Train, validation and test fractions must sum to 1.")

    require(DATASET)
    build_summary = load_build_summary()
    schema_names, metadata_rows = parquet_schema_and_rows()

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(schema_names))
    if missing_columns:
        raise RuntimeError(
            "The canonical dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    log("Step 1/4: reading audit columns from the canonical Parquet dataset ...")
    frame = pd.read_parquet(DATASET, columns=REQUIRED_COLUMNS)

    log("Step 2/4: running structural, consistency and reference checks ...")
    audit_checks = run_audit(frame, build_summary)
    ref_checks = reference_checks(build_summary)
    if REFERENCE_STRICT:
        audit_checks.update(ref_checks)
    audit_checks["parquet_metadata_row_count_matches_loaded_rows"] = (
        metadata_rows == len(frame)
    )

    failed_audit_checks = [name for name, passed in audit_checks.items() if not passed]
    if failed_audit_checks:
        OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        failure_summary = {
            "note": "Aggregate counts only; no report text or identifiers.",
            "script_version": SCRIPT_VERSION,
            "status": "failed_before_split",
            "audit_checks": audit_checks,
            "failed_checks": failed_audit_checks,
        }
        OUT_SUMMARY.write_text(json.dumps(failure_summary, indent=2), encoding="utf-8")
        raise RuntimeError(
            "Dataset audit failed: " + ", ".join(failed_audit_checks)
        )

    log("Step 3/4: assigning deterministic patient-level partitions ...")
    subject_manifest = build_subject_manifest(frame)

    # Stability: an existing manifest must receive identical assignments (same salt).
    stability = {"previous_manifest_found": OUT_SUBJECT_SPLIT.is_file()}
    if OUT_SUBJECT_SPLIT.is_file():
        previous = pd.read_parquet(OUT_SUBJECT_SPLIT, columns=["subject_id", "split"])
        current_subjects = set(subject_manifest["subject_id"])
        previous_subjects = set(previous["subject_id"].astype("string"))
        stability["same_subject_set"] = current_subjects == previous_subjects
        stability["subjects_added"] = int(len(current_subjects - previous_subjects))
        stability["subjects_removed"] = int(len(previous_subjects - current_subjects))
        if not stability["same_subject_set"]:
            raise RuntimeError(
                "The subject set changed compared with the existing manifest."
            )
        compared = subject_manifest.merge(previous, on="subject_id", how="inner",
                                          suffixes=("", "_previous"))
        stability["subjects_compared"] = int(len(compared))
        stability["assignments_changed"] = int(
            compared["split"].ne(compared["split_previous"]).sum())
        if stability["assignments_changed"]:
            raise RuntimeError("The split assignment changed compared to the existing manifest.")
    frame = frame.merge(
        subject_manifest[["subject_id", "split"]],
        on="subject_id",
        how="left",
        validate="many_to_one",
    )

    split_report_counts = frame["split"].value_counts()
    split_checks = {
        "every_report_has_a_split": bool(frame["split"].notna().all()),
        "subject_manifest_is_unique": bool(subject_manifest["subject_id"].is_unique),
        "all_partitions_have_reports": all(
            int(split_report_counts.get(name, 0)) > 0
            for name in ["train", "validation", "test"]
        ),
        "train_validation_subject_overlap_is_zero": len(
            set(frame.loc[frame["split"].eq("train"), "subject_id"])
            & set(frame.loc[frame["split"].eq("validation"), "subject_id"])
        )
        == 0,
        "train_test_subject_overlap_is_zero": len(
            set(frame.loc[frame["split"].eq("train"), "subject_id"])
            & set(frame.loc[frame["split"].eq("test"), "subject_id"])
        )
        == 0,
        "validation_test_subject_overlap_is_zero": len(
            set(frame.loc[frame["split"].eq("validation"), "subject_id"])
            & set(frame.loc[frame["split"].eq("test"), "subject_id"])
        )
        == 0,
        "split_report_counts_sum_to_total": int(frame["split"].notna().sum())
        == len(frame),
        "split_positive_counts_sum_to_total": int(
            frame.groupby("split")["has_addendum"].sum().sum()
        )
        == int(frame["has_addendum"].sum()),
    }

    failed_split_checks = [name for name, passed in split_checks.items() if not passed]
    if failed_split_checks:
        raise RuntimeError(
            "Split checks failed: " + ", ".join(failed_split_checks)
        )

    log("Step 4/4: writing the local manifest and aggregate summary ...")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    subject_manifest.to_parquet(OUT_SUBJECT_SPLIT, index=False, compression="zstd")

    partitions = {
        split_name: summarize_partition(frame, split_name)
        for split_name in ["train", "validation", "test"]
    }
    overall_rows = int(len(frame))
    overall_positives = int(frame["has_addendum"].sum())
    positive_rates = [
        partitions[name]["positive_rate"]
        for name in partitions
        if partitions[name]["positive_rate"] is not None
    ]
    prevalence_range = (
        max(positive_rates) - min(positive_rates)
        if len(positive_rates) >= 2
        else None
    )
    overall_positive_rate = percentage(overall_positives, overall_rows)
    relative_prevalence_range = (
        prevalence_range / overall_positive_rate
        if prevalence_range is not None and overall_positive_rate
        else None
    )

    frame["exam_period"] = exam_period(frame["approx_exam_year"])   # one definition: addenda.periods (M10)

    summary = {
        "note": "Aggregate counts only; no report text or identifiers.",
        "script_version": SCRIPT_VERSION,
        "status": "passed",
        "input": {
            "dataset_file": DATASET.name,
            "parquet_metadata_rows": int(metadata_rows),
            "columns_audited": REQUIRED_COLUMNS,
        },
        "split_method": {
            "unit": "subject_id",
            "algorithm": "SHA-256 deterministic hash bucket",
            "salt": SPLIT_SALT,
            "hash_buckets": HASH_BUCKETS,
            "target_fractions": {
                "train": TRAIN_FRACTION,
                "validation": VALIDATION_FRACTION,
                "test": TEST_FRACTION,
            },
        },
        "overall": {
            "reports": overall_rows,
            "subjects": int(frame["subject_id"].nunique()),
            "positive_reports": overall_positives,
            "positive_rate": overall_positive_rate,
            "manifest_subjects": int(len(subject_manifest)),
            "manifest_size_bytes": OUT_SUBJECT_SPLIT.stat().st_size,
        },
        "partitions": partitions,
        "balance_diagnostics": {
            "positive_rate_max_minus_min": prevalence_range,
            "positive_rate_relative_range_vs_overall": relative_prevalence_range,
            "modality_group_share_by_split": distribution_by_split(frame, "modality_group"),
            "approx_exam_period_share_by_split": distribution_by_split(frame, "exam_period"),
        },
        "reference_checks": ref_checks,
        "reference_checks_enforced": REFERENCE_STRICT,
        "split_stability": stability,
        "audit_checks": audit_checks,
        "split_checks": split_checks,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log("Audit and patient-level split completed successfully.")
    for split_name in ["train", "validation", "test"]:
        part = partitions[split_name]
        log(
            f"  {split_name:10s}: {part['reports']:,} reports, "
            f"{part['subjects']:,} subjects, {part['positive_reports']:,} positives, "
            f"rate={part['positive_rate']:.4%}"
        )
    log(f"  subject manifest LOCAL ONLY: {OUT_SUBJECT_SPLIT}")
    log(f"  aggregate summary          : {OUT_SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
