#!/usr/bin/env python3
"""Write the time features F6 and F7 for every report (feature tasks F6 and F7).

F6  ``time_block``      block of the exam hour: late night, early morning, day, evening (EDA 3.2).
F7  ``n_prior_reports`` number of reports of the same patient with a strictly earlier ``charttime``
                         (EDA 3.4b, data-quality log G16). Optional candidate feature (analysis specification, section 3.1).

Both are fixed rules (``addenda.features``): nothing is learned from data, so nothing from validation or test can
leak in, and the values do not depend on the split. They are final, not provisional; F7 stays an
optional candidate until the team decides whether to use it.

Stage: after ``02_audit_and_split.py`` (needs ``dataset.parquet`` and ``subject_split.parquet``).

Inputs (local / restricted, under <processed>/)
    dataset.parquet         note_id, subject_id, charttime, exam_hour (no other column is read: no text, no outcome)
    subject_split.parquet   subject_id -> split (used ONLY to count the train reports for the summary)

Outputs
    <processed>/time_features.parquet      one row per report: note_id, features_version, time_block, n_prior_reports
                                           (no text, no split, no outcome, no date); stays outside the repository
    results/time_features_summary.json     aggregates of the train split only; counts of 1 to 9 are never shown

Rules
- F7 is computed over all reports of each patient in the dataset (all reports of a patient are in the same split, so
  the value is the same whenever it is computed). It covers only the reports that are in the dataset: history before the
  MIMIC period or outside this hospital is unknown (left truncation, log G16). The order uses the exam time
  (``charttime``), not the signing time.
- The input is checked before anything is written. If a check fails the run stops and no file is written or replaced.
- Summaries use the training split only (handover ground rule 2). Every group of numbers that add up to the number of
  train reports is published once, as a partition; a cell of 1 to 9 is pooled with the two smallest other cells
  (small-cell rule); a share is shown only if its cell is shown.

Usage (inside the activated .venv, repository root)
    python scripts/09_time_features.py
Add --overwrite to replace existing outputs after checking them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from addenda.features import (
    FEATURES_VERSION,
    PRIOR_REPORT_LABELS,
    TIME_BLOCK_NAMES,
    previous_report_count,
    prior_report_group,
    time_block,
)
from addenda.small_cells import pool_small_cells

SCRIPT_VERSION = "0.1.0"
REPO_ROOT = Path(__file__).resolve().parents[1]

DATASET_COLUMNS = ["note_id", "subject_id", "charttime", "exam_hour"]
OUTPUT_COLUMNS = ["note_id", "features_version", "time_block", "n_prior_reports"]
OUTPUT_NAME = "time_features.parquet"
SUMMARY_NAME = "time_features_summary.json"
NOT_SHOWN = "pooled"        # a number that would let a pooled cell be calculated is replaced by this word

OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("note_id", pa.large_string(), nullable=False),
        pa.field("features_version", pa.string(), nullable=False),
        pa.field("time_block", pa.string(), nullable=False),
        pa.field("n_prior_reports", pa.int32(), nullable=False),
    ]
)


class CheckFailed(RuntimeError):
    """An integrity check of the run failed; nothing is written."""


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


def partition(cells: dict, n: int, order: tuple) -> dict:
    """One breakdown of all train reports into exclusive cells, published once (small-cell rule).

    A cell between 1 and 9 is pooled with the two smallest other cells. A share is shown only for a cell that
    is shown as a number; nothing that adds cells up is published when a cell is pooled. ``order`` is the natural
    order of the groups (the file itself is written with sorted keys).
    """
    published, pooled = pool_small_cells(cells)
    shares = {
        name: (NOT_SHOWN if name in pooled else round(100 * int(count) / n, 3))
        for name, count in cells.items()
        if int(count) > 0
    }
    return {
        "order": list(order),
        "counts": published,
        "pooled_categories": pooled,
        "share_pct": dict(sorted(shares.items())),
        "zero_categories": sorted(k for k, v in cells.items() if int(v) == 0),
        "marginals_shown": not pooled,
    }


# ---------------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------------


def read_inputs(processed: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The four dataset columns and the split manifest; a missing file or column stops the run."""
    paths = {"dataset.parquet": (processed / "dataset.parquet", DATASET_COLUMNS),
             "subject_split.parquet": (processed / "subject_split.parquet", ["subject_id", "split"])}
    for name, (path, columns) in paths.items():
        if not path.is_file():
            raise CheckFailed(f"{name} not found in {processed}")
        missing = [c for c in columns if c not in pq.ParquetFile(path).schema_arrow.names]
        if missing:
            raise CheckFailed(f"{name} lacks columns {missing}")
    dataset = pq.read_table(paths["dataset.parquet"][0], columns=DATASET_COLUMNS).to_pandas()
    split = pq.read_table(paths["subject_split.parquet"][0], columns=["subject_id", "split"]).to_pandas()
    return dataset, split


def assign_split(dataset: pd.DataFrame, split: pd.DataFrame) -> pd.Series:
    """The split of every report (by patient). Duplicate patients in the manifest or a patient without a split stop the run."""
    keys = split["subject_id"].astype(str)
    if not keys.is_unique:
        raise CheckFailed("Duplicate subject_id in the split manifest.")
    assigned = dataset["subject_id"].astype(str).map(pd.Series(split["split"].to_numpy(), index=keys.to_numpy()))
    if assigned.isna().any():
        raise CheckFailed("Some reports have no split assignment.")
    return assigned


# ---------------------------------------------------------------------------------------------------
# features and checks
# ---------------------------------------------------------------------------------------------------


def compute_features(dataset: pd.DataFrame) -> pd.DataFrame:
    """F6 and F7 for every row of the dataset, in the order of the dataset (same index)."""
    try:
        block = time_block(dataset["exam_hour"])
        prior = previous_report_count(dataset["subject_id"], dataset["charttime"])
    except (ValueError, TypeError) as error:
        raise CheckFailed(f"Invalid input for F6 or F7: {error}") from error
    return pd.DataFrame(
        {
            "note_id": dataset["note_id"],
            "features_version": FEATURES_VERSION,
            "time_block": block,
            "n_prior_reports": prior,
        },
        index=dataset.index,
    )


def run_checks(dataset: pd.DataFrame, table: pd.DataFrame) -> tuple[dict, dict]:
    """Integrity checks (fatal) and a consistency check (reported, not fatal).

    Each check of F7 looks at the values that exist, so that a missing value is reported by one check only.
    """
    prior = table["n_prior_reports"]
    values = prior.dropna().astype("int64")
    subject = dataset["subject_id"].loc[values.index]
    per_patient = dataset.groupby("subject_id").size()
    checks = {
        "note_id_unique": bool(table["note_id"].is_unique),
        "n_prior_reports_has_no_missing_value": bool(prior.notna().all()),
        "n_prior_reports_is_never_negative": bool((values >= 0).all()),
        "every_patient_has_a_first_report_with_zero_previous_reports": bool((values.groupby(subject).min() == 0).all()),
        "n_prior_reports_is_smaller_than_the_number_of_reports_of_the_patient": bool(
            (values < subject.map(per_patient)).all()),
        "time_block_is_one_of_the_four_blocks_for_every_report": bool(table["time_block"].isin(TIME_BLOCK_NAMES).all()),
        "all_time_blocks_occur": set(table["time_block"].dropna().unique()) == set(TIME_BLOCK_NAMES),
    }
    chart = pd.to_datetime(dataset["charttime"])
    both = chart.notna() & dataset["exam_hour"].notna()
    soft_checks = {
        "exam_hour_equals_the_hour_of_charttime": bool(
            (chart[both].dt.hour.astype("int64") == dataset.loc[both, "exam_hour"].astype("int64")).all()),
    }
    return checks, soft_checks


def build_summary(table: pd.DataFrame, is_train: pd.Series, checks: dict, soft_checks: dict) -> dict:
    train = table.loc[is_train]
    n_train = len(train)
    if n_train == 0:
        raise CheckFailed("There are no train reports.")
    counts = train["time_block"].value_counts()
    block_cells = {name: int(counts.get(name, 0)) for name in TIME_BLOCK_NAMES}
    groups = prior_report_group(train["n_prior_reports"].astype("int64"))
    group_counts = groups.value_counts()
    prior_cells = {str(label): int(group_counts.get(label, 0)) for label in PRIOR_REPORT_LABELS}
    return {
        "script_version": SCRIPT_VERSION,
        "features_version": FEATURES_VERSION,
        "provisional": False,
        "status": "F6 final; F7 is an optional candidate feature (analysis specification, section 3.1)",
        "rule": "fixed rules, nothing is learned from data; the values do not depend on the split",
        "input_files": {"dataset": "dataset.parquet", "split": "subject_split.parquet"},
        "columns_read_from_dataset": DATASET_COLUMNS,
        "output_file": OUTPUT_NAME,
        "output_columns": OUTPUT_COLUMNS,
        "n_rows": int(len(table)),
        "n_train_reports": int(n_train),
        "scope": "train split; validation and test are not counted",
        "checks": checks,
        "soft_checks": soft_checks,
        "time_block_train": partition(block_cells, n_train, TIME_BLOCK_NAMES),
        "n_prior_reports_train": partition(prior_cells, n_train, PRIOR_REPORT_LABELS),
    }


# ---------------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------------


def run(processed: Path, results_dir: Path, overwrite: bool = False, log=print) -> dict:
    out_file = processed / OUTPUT_NAME
    out_summary = results_dir / SUMMARY_NAME
    if not overwrite:
        for path in (out_file, out_summary):
            if path.exists():
                raise FileExistsError(f"{path} already exists. Use --overwrite after checking it.")
    log("Step 1/3: reading the input files ...")
    dataset, split = read_inputs(processed)
    split_of_report = assign_split(dataset, split)
    log(f"  {len(dataset):,} reports")
    log("Step 2/3: computing F6 and F7 and checking them ...")
    table = compute_features(dataset)
    checks, soft_checks = run_checks(dataset, table)
    failed = [name for name, ok in checks.items() if ok is not True]
    if failed:
        raise CheckFailed("Integrity checks failed: " + ", ".join(failed))
    summary = build_summary(table, split_of_report.eq("train").to_numpy(), checks, soft_checks)
    log("Step 3/3: writing the outputs ...")
    schema = OUTPUT_SCHEMA.with_metadata({b"features_version": FEATURES_VERSION.encode()})
    arrow_table = pa.Table.from_pandas(
        table.astype({"n_prior_reports": "int32"}), schema=schema, preserve_index=False)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    partial = out_file.with_name(out_file.name + ".partial")
    try:
        pq.write_table(arrow_table, partial, compression="zstd")
        if pq.read_metadata(partial).num_rows != len(table):
            raise CheckFailed("Written row count differs from processed rows.")
        partial.replace(out_file)
    finally:
        if partial.exists():
            partial.unlink()
    write_json_atomic(summary, out_summary, overwrite)
    log(f"Done. rows={len(table):,}; train reports={summary['n_train_reports']:,}")
    log(f"Features: {out_file}")
    log(f"Summary:  {out_summary}")
    if not all(soft_checks.values()):
        log("ATTENTION: a consistency check failed (see soft_checks in the summary).")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    from addenda.config import load_config      # local settings; imported here so the module imports without them

    processed = Path(load_config().processed)
    try:
        run(processed, REPO_ROOT / "results", overwrite=args.overwrite)
    except (CheckFailed, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
