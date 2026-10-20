#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from addenda import text_features as TF
from addenda.outcomes import C3_OUTCOME_VERSION, OUTCOMES_VERSION, unannounced_unplanned_addendum
from addenda.small_cells import SUPPRESSED, is_small
from addenda.text import RULES_VERSION, VALID_RULES

SCRIPT_VERSION = "0.1.0"
REPO_ROOT = Path(__file__).resolve().parents[1]

EDA_REFERENCE_C3_POSITIVES = 12_850
TOLERANCE_POSITIVES = 100

DATASET_COLUMNS = ["note_id", "subject_id", "has_addendum", "has_unplanned_addendum"]
FEATURE_COLUMNS = ["note_id", "text_rule", "rules_version", "text_features_version", "provisional", "marker_any"]
SIDECAR_COLUMNS = ["note_id", "addendum_only_report"]
OUTCOME_COLUMN = "has_unannounced_unplanned_addendum"

OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("note_id", pa.large_string(), nullable=False),
        pa.field("text_rule", pa.string(), nullable=False),
        pa.field("rules_version", pa.string(), nullable=False),
        pa.field("text_features_version", pa.string(), nullable=False),
        pa.field("outcomes_version", pa.string(), nullable=False),
        pa.field("c3_outcome_version", pa.string(), nullable=False),
        pa.field(OUTCOME_COLUMN, pa.int8(), nullable=False),
    ]
)


class CheckFailed(RuntimeError):
    pass


def shown(count: int) -> int | str:
    count = int(count)
    return SUPPRESSED if is_small(abs(count)) else count


def write_json_atomic(data: dict, path: Path, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use --overwrite after checking it.")
    partial = path.with_name(path.name + ".partial")
    try:
        partial.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        json.loads(partial.read_text(encoding="utf-8"))
        partial.replace(path)
    finally:
        if partial.exists():
            partial.unlink()


def paths_for(processed: Path, results_dir: Path, rule: str) -> dict:
    return {
        "dataset": processed / "dataset.parquet",
        "split": processed / "subject_split.parquet",
        "sidecar": processed / ("text_clean.parquet" if rule == "R1" else "text_clean_R2.parquet"),
        "features": processed / f"text_features_{rule}.parquet",
        "output": processed / f"outcome_c3_{rule}.parquet",
        "summary": results_dir / ("c3_outcome_summary.json" if rule == "R1" else "c3_outcome_summary_R2.json"),
    }


def read_columns(path: Path, columns: list) -> pd.DataFrame:
    if not path.is_file():
        raise CheckFailed(f"{path.name} not found in {path.parent}")
    missing = [c for c in columns if c not in pq.ParquetFile(path).schema_arrow.names]
    if missing:
        raise CheckFailed(f"{path.name} lacks columns {missing}")
    return pq.read_table(path, columns=columns).to_pandas()


def aligned(frame: pd.DataFrame, note_ids: pd.Series, name: str) -> pd.DataFrame:
    if not frame["note_id"].is_unique:
        raise CheckFailed(f"Duplicate note_id in {name}.")
    if len(frame) != len(note_ids) or set(frame["note_id"]) != set(note_ids):
        raise CheckFailed(f"{name} and the dataset do not describe the same reports.")
    return frame.set_index("note_id").loc[note_ids].reset_index()


def run(processed: Path, results_dir: Path, rule: str = "R1", overwrite: bool = False, log=print) -> dict:
    if rule not in VALID_RULES:
        raise ValueError(f"rule must be one of {sorted(VALID_RULES)}")
    out = paths_for(processed, results_dir, rule)
    for key in ("output", "summary"):
        if out[key].exists() and not overwrite:
            raise FileExistsError(f"{out[key]} already exists. Use --overwrite after checking it.")

    log(f"c3 outcome for text rule {rule} ({RULES_VERSION}); features {TF.TEXT_FEATURES_VERSION}")
    dataset = read_columns(out["dataset"], DATASET_COLUMNS)
    if not dataset["note_id"].is_unique:
        raise CheckFailed("Duplicate note_id in the dataset.")
    note_ids = dataset["note_id"]
    features = aligned(read_columns(out["features"], FEATURE_COLUMNS), note_ids, out["features"].name)
    sidecar = aligned(read_columns(out["sidecar"], SIDECAR_COLUMNS), note_ids, out["sidecar"].name)
    split = read_columns(out["split"], ["subject_id", "split"])
    split["subject_id"] = split["subject_id"].astype(str)
    if not split["subject_id"].is_unique:
        raise CheckFailed("Duplicate subject_id in the split manifest.")
    split_of = dataset["subject_id"].astype(str).map(split.set_index("subject_id")["split"])
    if split_of.isna().any():
        raise CheckFailed("Some reports have no split assignment.")

    failed = []
    if (features["text_rule"] != rule).any():
        failed.append("features_text_rule_is_expected")
    if (features["rules_version"] != RULES_VERSION).any():
        failed.append("features_rules_version_is_expected")
    if (features["text_features_version"] != TF.TEXT_FEATURES_VERSION).any():
        failed.append("features_version_is_expected")
    if (features["provisional"] != 0).any():
        failed.append("features_are_final")
    for name, values in (("has_addendum", dataset["has_addendum"]),
                         ("has_unplanned_addendum", dataset["has_unplanned_addendum"]),
                         ("marker_any", features["marker_any"])):
        if values.isna().any() or not values.isin([0, 1]).all():
            failed.append(f"{name}_is_binary")
    if failed:
        raise CheckFailed("Integrity checks failed: " + ", ".join(failed))

    c1 = dataset["has_unplanned_addendum"].astype("int8")
    c3 = unannounced_unplanned_addendum(c1, features["marker_any"])
    checks = {
        "c1_at_most_has_addendum": bool((c1 <= dataset["has_addendum"].astype("int8")).all()),
        "c3_at_most_c1": bool((c3 <= c1).all()),
        "c3_is_zero_where_a_planned_marker_is_found": bool((c3[features["marker_any"] == 1] == 0).all()),
        "c3_equals_c1_where_no_planned_marker_is_found": bool(
            (c3[features["marker_any"] == 0] == c1[features["marker_any"] == 0]).all()),
    }
    failed = [name for name, ok in checks.items() if ok is not True]
    if failed:
        raise CheckFailed("Integrity checks failed: " + ", ".join(failed))

    is_train = (split_of == "train").to_numpy()
    scope = is_train & ~sidecar["addendum_only_report"].astype(bool).to_numpy()
    n_train = int(is_train.sum())
    n_scope = int(scope.sum())
    if n_scope == 0:
        raise CheckFailed("No train reports in scope.")
    if is_small(n_train - n_scope):
        raise CheckFailed("The number of addendum-only reports in the train split is between 1 and 9.")

    summary = {
        "script_version": SCRIPT_VERSION,
        "text_rule": rule,
        "rules_version": RULES_VERSION,
        "text_features_version": TF.TEXT_FEATURES_VERSION,
        "outcomes_version": OUTCOMES_VERSION,
        "c3_outcome_version": C3_OUTCOME_VERSION,
        "definition": "c3 = c1 and no planned marker (marker_any = 0) in the cleaned report text",
        "n_rows": int(len(dataset)),
        "n_reports_in_scope": n_scope,
        "scope": "train split, addendum-only reports excluded; validation and test are not counted",
        "checks": checks,
    }
    if rule == "R1":
        positives = int(c3[scope].sum())
        difference = positives - EDA_REFERENCE_C3_POSITIVES
        summary["c3_positives"] = shown(positives)
        summary["c3_prevalence_pct"] = SUPPRESSED if is_small(positives) else round(100 * positives / n_scope, 3)
        summary["acceptance_vs_eda"] = {
            "observed": shown(positives),
            "reference_eda": EDA_REFERENCE_C3_POSITIVES,
            "difference": "pooled" if is_small(positives) else (0 if difference == 0 else shown(difference)),
            "tolerance_positives": TOLERANCE_POSITIVES,
            "within_tolerance": abs(difference) <= TOLERANCE_POSITIVES,
            "note": "reference: EDA 7.3c, C7 record section 9; tolerance fixed before the first run",
        }
    else:
        summary["counts"] = "not published for R2: together with the R1 counts they could reveal a small difference"

    table = pd.DataFrame({
        "note_id": note_ids.to_numpy(),
        "text_rule": rule,
        "rules_version": RULES_VERSION,
        "text_features_version": TF.TEXT_FEATURES_VERSION,
        "outcomes_version": OUTCOMES_VERSION,
        "c3_outcome_version": C3_OUTCOME_VERSION,
        OUTCOME_COLUMN: c3.to_numpy().astype("int8"),
    })
    arrow_table = pa.Table.from_pandas(table, schema=OUTPUT_SCHEMA, preserve_index=False)
    out["output"].parent.mkdir(parents=True, exist_ok=True)
    partial = out["output"].with_name(out["output"].name + ".partial")
    try:
        pq.write_table(arrow_table, partial, compression="zstd")
        if pq.read_metadata(partial).num_rows != len(table):
            raise CheckFailed("Written row count differs from the dataset.")
        partial.replace(out["output"])
    finally:
        if partial.exists():
            partial.unlink()
    write_json_atomic(summary, out["summary"], overwrite)
    log(f"Done. rows={len(table):,}; train reports in scope={n_scope:,}")
    log(f"Outcome: {out['output']}")
    log(f"Summary: {out['summary']}")
    acceptance = summary.get("acceptance_vs_eda")
    if acceptance is not None and not acceptance["within_tolerance"]:
        log("ATTENTION: the number of c3 positives differs from the EDA reference by more than the tolerance.")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Outcome c3 (C7 section 5.1) from c1 and the planned-marker flags F5.")
    parser.add_argument("--text-rule", default="R1", choices=sorted(VALID_RULES))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    from addenda.config import load_config

    processed = Path(load_config().processed)
    results_dir = REPO_ROOT / "results"
    try:
        run(processed, results_dir, args.text_rule, args.overwrite)
    except (CheckFailed, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
