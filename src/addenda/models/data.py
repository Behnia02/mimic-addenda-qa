"""Train cohort for modelling: load, check versions, join by note_id, keep the train split (notebooks 05-07, 1.1-1.2).

Validation and test reports are dropped right after the join and never returned. Addendum-only reports are excluded.
Every check fails hard (``CheckFailed``); nothing is repaired silently. The report text is not loaded here: it is read
in batches by ``TextReader`` and never printed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from addenda.features import FEATURES_VERSION
from addenda.relative_length import RELATIVE_LENGTH_VERSION
from addenda.sections import SECTIONS_VERSION
from addenda.text import RULES_VERSION
from addenda.text_features import TEXT_FEATURES_VERSION

from .settings import AGE_CAP, F5_COLUMNS, LANGUAGE_COLUMNS, OUTCOMES, RARE_EXAM_MIN


class CheckFailed(RuntimeError):
    pass


EXPECTED_VERSIONS = {
    "rules_version": RULES_VERSION,
    "sections_version": SECTIONS_VERSION,
    "relative_length_version": RELATIVE_LENGTH_VERSION,
    "text_features_version": TEXT_FEATURES_VERSION,
    "features_version": FEATURES_VERSION,
}
VERSION_COLUMNS = ("text_rule", "cleaning_rule", "provisional")
CATEGORICAL_INPUTS = ["main_exam_name", "time_block", "comparison_category"]
NUMERIC_INPUTS = ["n_regular_exam_lines", "age_at_report", "rel_log_length", "n_core_sections"]
FLAG_INPUTS = ["weak_struct"] + LANGUAGE_COLUMNS + F5_COLUMNS + ["n_prior_reports"]


def files(processed: Path) -> dict:
    return {
        "dataset": processed / "dataset.parquet",
        "split": processed / "subject_split.parquet",
        "clean": processed / "text_clean.parquet",
        "text_feat": processed / "text_features_R1.parquet",
        "time_feat": processed / "time_features.parquet",
        "c3": processed / "outcome_c3_R1.parquet",
    }


def is_version(column: str) -> bool:
    return column.endswith("_version") or column in VERSION_COLUMNS


def columns_of(path: Path) -> list:
    return pq.ParquetFile(path).schema_arrow.names


def read(path: Path, columns=None) -> pd.DataFrame:
    if columns is not None:
        lacking = [c for c in columns if c not in columns_of(path)]
        if lacking:
            raise CheckFailed(f"{path.name} lacks columns {lacking}")
    return pq.read_table(path, columns=columns).to_pandas()


def load_train_cohort(processed: Path) -> tuple[pd.DataFrame, dict]:
    """Train reports (addendum-only excluded) with all model inputs and the three outcomes; plus the data versions."""
    f = files(processed)
    missing = [k for k, p in f.items() if not p.is_file()]
    if missing:
        raise CheckFailed(f"Missing files {missing}: run the data-preparation scripts first.")
    ds = read(f["dataset"], ["note_id", "subject_id", "has_addendum", "has_unplanned_addendum",
                             "main_exam_name", "n_regular_exam_lines", "age_at_report"]
              + [c for c in columns_of(f["dataset"]) if is_version(c)])
    split = read(f["split"], ["subject_id", "split"])
    clean = read(f["clean"], ["note_id", "addendum_only_report"] + [c for c in columns_of(f["clean"]) if is_version(c)])
    tf, tm, c3 = read(f["text_feat"]), read(f["time_feat"]), read(f["c3"])

    named = (("dataset", ds), ("clean", clean), ("text_features", tf), ("time_features", tm), ("c3", c3))
    for name, frame in named:
        if not frame["note_id"].is_unique:
            raise CheckFailed(f"duplicate note_id in {name}")
        if len(frame) != len(ds):
            raise CheckFailed(f"{name} has a different number of reports than the dataset")
    if not split["subject_id"].is_unique:
        raise CheckFailed("duplicate subject_id in the split manifest")

    versions = {}
    for name, frame in named:
        for column in [c for c in frame.columns if is_version(c)]:
            versions[f"{name}.{column}"] = sorted(frame[column].astype(str).unique())
    found = {}
    for key, values in versions.items():
        found.setdefault(key.split(".", 1)[1], set()).update(values)
    for key, expected in EXPECTED_VERSIONS.items():
        if found.get(key) != {expected}:
            raise CheckFailed(f"{key}: found {sorted(found.get(key, []))}, expected {expected}")
    if found.get("provisional") != {"0"}:
        raise CheckFailed("text features are provisional")
    if found.get("text_rule") != {"R1"} or found.get("cleaning_rule") != {"R1"}:
        raise CheckFailed("text features or cleaned text are not the R1 version")

    ds["subject_id"] = ds["subject_id"].astype(str)
    split["subject_id"] = split["subject_id"].astype(str)
    df = ds.drop(columns=[c for c in ds.columns if is_version(c)]).merge(split, on="subject_id", how="left",
                                                                           validate="many_to_one")
    if df["split"].isna().any():
        raise CheckFailed("some reports have no split assignment")
    df = df[df["split"] == "train"].drop(columns="split")      # validation and test are dropped here
    ids = set(df["note_id"])
    parts = {
        "clean": clean[["note_id", "addendum_only_report"]],
        "tf": tf.drop(columns=[c for c in tf.columns if is_version(c)]),
        "tm": tm.drop(columns=[c for c in tm.columns if is_version(c)]),
        "c3": c3[["note_id", "has_unannounced_unplanned_addendum"]],
    }
    for part in parts.values():
        df = df.merge(part[part["note_id"].isin(ids)], on="note_id", how="left", validate="one_to_one")
    df = df[df["addendum_only_report"] == 0].drop(columns="addendum_only_report").reset_index(drop=True)
    for outcome in OUTCOMES:
        if not df[outcome].isin([0, 1]).all():
            raise CheckFailed(f"{outcome} is not binary")
    check_inputs(df)
    return df, versions


def check_inputs(df: pd.DataFrame) -> dict:
    """Notebook 1.2: all model inputs present; flags complete (protocol P13 stops otherwise). Aggregate summary."""
    inputs = CATEGORICAL_INPUTS + NUMERIC_INPUTS + FLAG_INPUTS
    lacking = [c for c in inputs if c not in df.columns]
    if lacking:
        raise CheckFailed(f"columns not found: {lacking}")
    incomplete = [c for c in FLAG_INPUTS if df[c].isna().any()]
    if incomplete:
        raise CheckFailed(f"flags with missing values (protocol P13): {incomplete}")
    return {"missing": {c: int(df[c].isna().sum()) for c in inputs},
            "age_above_cap": int((df["age_at_report"] > AGE_CAP).sum()),
            "exam_lines_le_0": int((df["n_regular_exam_lines"] <= 0).sum()),
            "rare_exams": int((df["main_exam_name"].value_counts() < RARE_EXAM_MIN).sum())}


class TextReader:
    """Reads the cleaned report text in batches for the reports of ``df`` (never all text at once, never printed)."""

    def __init__(self, path: Path, note_ids, column: str, batch_size: int):
        if column not in columns_of(path):
            raise CheckFailed(f"text column {column} not found in {path.name}")
        self.path, self.column, self.batch_size = path, column, batch_size
        self.position = pd.Series(np.arange(len(note_ids)), index=pd.Series(note_ids).to_numpy())

    def batches(self, mask: np.ndarray):
        """Yield (row positions in df, texts) for the reports where ``mask`` is True."""
        for batch in pq.ParquetFile(self.path).iter_batches(columns=["note_id", self.column], batch_size=self.batch_size):
            part = batch.to_pandas()
            pos = part["note_id"].map(self.position)
            keep = pos.notna().to_numpy()
            pos = pos[keep].to_numpy(dtype=np.int64)
            inside = mask[pos]
            if inside.any():
                yield pos[inside], part.loc[keep, self.column].fillna("").to_numpy(dtype=object)[inside]
            del part


def outcome_counts(df: pd.DataFrame) -> dict:
    return {label: int(df[o].sum()) for o, label in OUTCOMES.items()}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
