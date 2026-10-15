#!/usr/bin/env python3

"""C1 length-only leakage sanity check.

Fits one univariate logistic-regression model for each text version:

- raw
- C1-R1
- C1-R2

Models are fitted on train and evaluated on validation only.
Only train and validation split assignments are materialised.
Test-set rows are not used for model fitting or evaluation.

Only numeric aggregates are written to results/.
No report text or identifiers are written.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from addenda.config import load_config
from addenda.text import RULES_VERSION


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_VERSION = "0.2.0"
DEFAULT_BATCH_SIZE = 50_000
MIN_CELL = 10
SUPPRESSED = f"<{MIN_CELL}"


def suppress(n: int):
    """Suppress non-zero counts below the minimum cell size."""
    return SUPPRESSED if 0 < n < MIN_CELL else int(n)


def need(path: Path, columns: list[str]) -> None:
    """Fail if a parquet file or required column is missing."""
    if not path.is_file():
        raise SystemExit(f"ERROR: file not found: {path}")

    present = pq.ParquetFile(path).schema_arrow.names
    missing = [c for c in columns if c not in present]

    if missing:
        raise SystemExit(
            f"ERROR: {path.name} lacks columns {missing}. "
            f"Columns present: {present}"
        )


def aligned_batches(
    specs: list[tuple[Path, list[str]]],
    batch_size: int,
):
    """Yield row-aligned RecordBatch slices across parquet files.

    The input files may have different parquet row-group layouts.
    Alignment is therefore based on row order rather than row groups.
    """
    iterators = [
        iter(
            pq.ParquetFile(path).iter_batches(
                batch_size=batch_size,
                columns=columns,
            )
        )
        for path, columns in specs
    ]

    current = [None] * len(iterators)
    offsets = [0] * len(iterators)
    exhausted = [False] * len(iterators)

    while True:
        for i, it in enumerate(iterators):
            if current[i] is None and not exhausted[i]:
                try:
                    current[i] = next(it)
                    offsets[i] = 0
                except StopIteration:
                    exhausted[i] = True

        if any(exhausted):
            if all(exhausted):
                return

            raise SystemExit(
                "ERROR: parquet files ended at different row positions."
            )

        available = [
            len(batch) - offset
            for batch, offset in zip(current, offsets)
        ]
        n_rows = min(available)

        pieces = [
            batch.slice(offset, n_rows)
            for batch, offset in zip(current, offsets)
        ]

        for i in range(len(current)):
            offsets[i] += n_rows

            if offsets[i] == len(current[i]):
                current[i] = None
                offsets[i] = 0

        yield pieces


def fit_length_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
) -> float:
    """Fit one deterministic length-only logistic model and return AUPRC."""
    if set(np.unique(y_train)) != {0, 1}:
        raise SystemExit(
            "ERROR: training outcome must contain both classes."
        )

    if set(np.unique(y_validation)) != {0, 1}:
        raise SystemExit(
            "ERROR: validation outcome must contain both classes."
        )

    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        class_weight=None,
    )

    model.fit(x_train.reshape(-1, 1), y_train)

    probabilities = model.predict_proba(
        x_validation.reshape(-1, 1)
    )[:, 1]

    return float(
        average_precision_score(
            y_validation,
            probabilities,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise SystemExit("ERROR: --batch-size must be > 0.")

    processed = Path(load_config().processed)

    data_path = processed / "dataset.parquet"
    split_path = processed / "subject_split.parquet"
    r2_path = processed / "text_clean.parquet"
    r1_path = processed / "text_clean_R1.parquet"

    out_path = REPO_ROOT / "results" / "length_leakage_probe.json"

    if out_path.exists() and not args.overwrite:
        raise SystemExit(
            f"ERROR: {out_path} already exists. "
            "Use --overwrite only after checking the existing result."
        )

    data_cols = [
        "note_id",
        "subject_id",
        "has_addendum",
        "text_n_words",
    ]

    r2_cols = [
        "note_id",
        "addendum_only_report",
        "text_n_words_clean",
        "rules_version",
        "cleaning_rule",
    ]

    r1_cols = [
        "note_id",
        "text_n_words_clean",
        "rules_version",
        "cleaning_rule",
    ]

    need(data_path, data_cols)
    need(split_path, ["subject_id", "split"])
    need(r2_path, r2_cols)
    need(r1_path, r1_cols)

    n_data = pq.ParquetFile(data_path).metadata.num_rows
    n_r2 = pq.ParquetFile(r2_path).metadata.num_rows
    n_r1 = pq.ParquetFile(r1_path).metadata.num_rows

    if not (n_data == n_r2 == n_r1):
        raise SystemExit(
            "ERROR: dataset, R2 and R1 row counts do not match."
        )

    # Materialise train and validation assignments only.
    split = pq.read_table(
        split_path,
        columns=["subject_id", "split"],
        filters=[("split", "in", ["train", "validation"])],
    ).to_pandas()

    if split["subject_id"].duplicated().any():
        raise SystemExit(
            "ERROR: duplicate subject_id values in subject_split.parquet."
        )

    unexpected_splits = set(split["split"].dropna().unique()) - {
        "train",
        "validation",
    }
    if unexpected_splits:
        raise SystemExit(
            "ERROR: unexpected split values were materialised."
        )

    split_lookup = split.set_index("subject_id")["split"]

    if not (split["split"] == "train").any():
        raise SystemExit("ERROR: train split is empty.")

    if not (split["split"] == "validation").any():
        raise SystemExit("ERROR: validation split is empty.")

    arrays = {
        "train": {
            "y": [],
            "raw": [],
            "R1": [],
            "R2": [],
        },
        "validation": {
            "y": [],
            "raw": [],
            "R1": [],
            "R2": [],
        },
    }

    excluded_addendum_only = {
        "train": 0,
        "validation": 0,
    }

    split_rows = {
        "train": 0,
        "validation": 0,
    }
    split_positives = {
        "train": 0,
        "validation": 0,
    }

    rows_seen = 0
    next_progress = 250_000

    specs = [
        (data_path, data_cols),
        (r2_path, r2_cols),
        (r1_path, r1_cols),
    ]

    for data_batch, r2_batch, r1_batch in aligned_batches(
        specs,
        args.batch_size,
    ):
        data = data_batch.to_pandas()
        r2 = r2_batch.to_pandas()
        r1 = r1_batch.to_pandas()

        n_batch = len(data)
        rows_seen += n_batch

        if len(r2) != n_batch or len(r1) != n_batch:
            raise SystemExit(
                "ERROR: aligned batch sizes do not match."
            )

        data_note_ids = data_batch.column(
            data_batch.schema.get_field_index("note_id")
        )
        r2_note_ids = r2_batch.column(
            r2_batch.schema.get_field_index("note_id")
        )
        r1_note_ids = r1_batch.column(
            r1_batch.schema.get_field_index("note_id")
        )

        if (
            data_note_ids.null_count
            or r2_note_ids.null_count
            or r1_note_ids.null_count
        ):
            raise SystemExit(
                "ERROR: null note_id values found."
            )

        if not data_note_ids.equals(r2_note_ids):
            raise SystemExit(
                "ERROR: dataset and R2 note_id row order differs."
            )

        if not data_note_ids.equals(r1_note_ids):
            raise SystemExit(
                "ERROR: dataset and R1 note_id row order differs."
            )

        if not r2["rules_version"].eq(RULES_VERSION).all():
            raise SystemExit(
                "ERROR: unexpected rules_version in R2 sidecar."
            )

        if not r1["rules_version"].eq(RULES_VERSION).all():
            raise SystemExit(
                "ERROR: unexpected rules_version in R1 sidecar."
            )

        if not r2["cleaning_rule"].eq("R2").all():
            raise SystemExit(
                "ERROR: unexpected cleaning_rule in R2 sidecar."
            )

        if not r1["cleaning_rule"].eq("R1").all():
            raise SystemExit(
                "ERROR: unexpected cleaning_rule in R1 sidecar."
            )

        row_split = data["subject_id"].map(split_lookup)
        eligible = row_split.notna()

        if not eligible.any():
            continue

        y = data.loc[eligible, "has_addendum"].astype(int)
        raw_words = data.loc[eligible, "text_n_words"]
        r2_words = r2.loc[eligible, "text_n_words_clean"]
        r1_words = r1.loc[eligible, "text_n_words_clean"]
        addendum_only = r2.loc[eligible, "addendum_only_report"].astype(int)
        row_split = row_split[eligible]

        if not y.isin([0, 1]).all():
            raise SystemExit(
                "ERROR: has_addendum must be binary."
            )

        if (
            raw_words.isna().any()
            or r2_words.isna().any()
            or r1_words.isna().any()
        ):
            raise SystemExit(
                "ERROR: null word counts found."
            )

        if (
            (raw_words < 0).any()
            or (r2_words < 0).any()
            or (r1_words < 0).any()
        ):
            raise SystemExit(
                "ERROR: negative word counts found."
            )

        if not addendum_only.isin([0, 1]).all():
            raise SystemExit(
                "ERROR: addendum_only_report must be binary."
            )

        for split_name in ("train", "validation"):
            in_split = row_split.eq(split_name)

            split_rows[split_name] += int(in_split.sum())
            split_positives[split_name] += int(
                (in_split & y.eq(1)).sum()
            )

            excluded_addendum_only[split_name] += int(
                (in_split & addendum_only.eq(1)).sum()
            )

            use = in_split & addendum_only.eq(0)

            if not use.any():
                continue

            arrays[split_name]["y"].append(
                y[use].to_numpy(dtype=np.int8)
            )

            arrays[split_name]["raw"].append(
                np.log1p(
                    raw_words[use].to_numpy(dtype=np.float64)
                )
            )

            arrays[split_name]["R1"].append(
                np.log1p(
                    r1_words[use].to_numpy(dtype=np.float64)
                )
            )

            arrays[split_name]["R2"].append(
                np.log1p(
                    r2_words[use].to_numpy(dtype=np.float64)
                )
            )

        if rows_seen >= next_progress:
            print(
                f"  {rows_seen:,} aligned rows processed ..."
            )
            while rows_seen >= next_progress:
                next_progress += 250_000

    if rows_seen != n_data:
        raise SystemExit(
            f"ERROR: processed {rows_seen:,} rows, expected {n_data:,}."
        )

    final = {}

    for split_name in ("train", "validation"):
        final[split_name] = {}

        for key in ("y", "raw", "R1", "R2"):
            if not arrays[split_name][key]:
                raise SystemExit(
                    f"ERROR: no {split_name} values collected for {key}."
                )

            final[split_name][key] = np.concatenate(
                arrays[split_name][key]
            )

        n_rows = len(final[split_name]["y"])

        if not (
            len(final[split_name]["raw"])
            == len(final[split_name]["R1"])
            == len(final[split_name]["R2"])
            == n_rows
        ):
            raise SystemExit(
                f"ERROR: {split_name} array lengths differ."
            )

    y_train = final["train"]["y"]
    y_validation = final["validation"]["y"]

    scores = {}

    for version in ("raw", "R1", "R2"):
        scores[version] = fit_length_probe(
            final["train"][version],
            y_train,
            final["validation"][version],
            y_validation,
        )

    validation_prevalence = float(y_validation.mean())

    result = {
        "script_version": SCRIPT_VERSION,
        "sklearn_version": sklearn.__version__,
        "rules_version": RULES_VERSION,
        "outcome": "has_addendum",
        "predictor": "log1p(word_count)",
        "model": {
            "type": "univariate logistic regression",
            "regularization": "L2 (scikit-learn default)",
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 1000,
            "class_weight": None,
        },
        "fit_split": "train",
        "evaluation_split": "validation",
        "test_split_used_for_fit_or_evaluation": False,
        "cohort_rule": (
            "exclude R2 addendum_only_report from raw, R1 and R2"
        ),
        "row_alignment_checked": True,
        "n_rows_input": int(n_data),
        "n_train_split": int(split_rows["train"]),
        "n_validation_split": int(split_rows["validation"]),
        "train_positives_split": suppress(split_positives["train"]),
        "validation_positives_split": suppress(
            split_positives["validation"]
        ),
        "excluded_r2_addendum_only_train": suppress(
            excluded_addendum_only["train"]
        ),
        "excluded_r2_addendum_only_validation": (
            "not reported (small count; would be derivable from "
            "split totals)"
        ),
        "validation_prevalence_modelling_cohort": round(
            validation_prevalence, 4
        ),
        "validation_auprc": {
            "raw": scores["raw"],
            "R1": scores["R1"],
            "R2": scores["R2"],
        },
        "delta_auprc_vs_raw": {
            "R1_minus_raw": scores["R1"] - scores["raw"],
            "R2_minus_raw": scores["R2"] - scores["raw"],
        },
        "provenance_checks": {
            "R1_rules_version_expected": True,
            "R1_cleaning_rule_expected": True,
            "R2_rules_version_expected": True,
            "R2_cleaning_rule_expected": True,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = out_path.with_suffix(
        out_path.suffix + ".tmp"
    )

    tmp_path.write_text(
        json.dumps(
            result,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    tmp_path.replace(out_path)

    print(f"Done. rows checked={rows_seen:,}")
    print(
        "Validation prevalence: "
        f"{validation_prevalence:.4f}"
    )
    print(
        "Validation AUPRC: "
        f"raw={scores['raw']:.6f}, "
        f"R1={scores['R1']:.6f}, "
        f"R2={scores['R2']:.6f}"
    )
    print(
        "Delta vs raw: "
        f"R1={scores['R1'] - scores['raw']:+.6f}, "
        f"R2={scores['R2'] - scores['raw']:+.6f}"
    )
    print(f"Result: {out_path}")


if __name__ == "__main__":
    main()