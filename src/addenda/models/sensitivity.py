"""Sensitivity analyses on train CV (protocol section 6f): S1, S4, S8, S12 for B3, S3 for B2 selected and GBM structured.

A sensitivity run changes exactly one thing against the main run and keeps everything else: the same train cohort
(cohort of the main run, R1 addendum-only exclusion), folds, seeds, selected B2 set, settings and negative samples.

- S1: cleaning rule R2 instead of R1: B3 reads ``text_clean_R2.parquet`` and the text features F1-F5 come from
  ``text_features_R2.parquet``. Outcomes are unchanged (c3 stays the R1-based outcome definition).
- S4: section input instead of full text (IMPRESSION, else FINDINGS, else full text; ``addenda.sections``).
- S8: workflow keywords masked (``S8_MASK_PATTERN`` replaced by a space before vectorising).
- S12: Reiner report-text triggers masked (``S12_MASK_PATTERN``: critical findings, hedging, recommendation,
  technical limitation; protocol 6y A) replaced by a space before vectorising.
- S3: the care-setting / admission columns with role "sensitivity_only" in the data build added as categorical inputs
  (missing = own level) to B2 selected and to GBM structured.

Transformed texts (S4, S8, S12) are written once to a local parquet under the run folder (processed/model_runs, never
committed) and read in batches like the main text; S1 reads the R2 file directly.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from addenda.sections import section_input
from addenda.text_features import LANGUAGE_FAMILY_PATTERNS
from addenda.wp8_candidates import CRITICAL

from . import data as D
from .design import as_category, design
from .settings import RARE_EXAM_MIN

TEXT_SENSITIVITIES = ("S1", "S4", "S8", "S12")
STRUCTURED_SENSITIVITIES = ("S3",)
SENSITIVITY_VERSION = "S-v1"

# S8: word family "addend..." (addendum, addenda, addended) and the attending-review header phrase (protocol 6f)
S8_MASK_PATTERN = r"\baddend\w*|\battending\s+review\b"
_S8_RE = re.compile(S8_MASK_PATTERN, flags=re.IGNORECASE)

S12_MASK_PATTERN = "|".join(f"(?:{p})" for p in (CRITICAL.pattern, LANGUAGE_FAMILY_PATTERNS["hedging"],
                                                 LANGUAGE_FAMILY_PATTERNS["recommendation"],
                                                 LANGUAGE_FAMILY_PATTERNS["technical_limitation"]))
_S12_RE = re.compile(S12_MASK_PATTERN, flags=re.IGNORECASE)

# S3: columns with role "sensitivity_only" in scripts/01_build_dataset.py (COLUMN_ROLES)
S3_COLUMNS = ["has_hadm_id", "exam_during_stay", "exam_in_ed", "has_ed_timestamps", "exam_before_admission",
              "exam_within_24h_before_admission", "admission_type_group", "admission_location"]

DESCRIPTIONS = {
    "S1": "cleaning rule R2 instead of R1 (text and text features F1-F5); outcomes unchanged",
    "S3": "admission / care-setting columns (role sensitivity_only) added as categorical inputs",
    "S4": "section input (IMPRESSION -> FINDINGS -> full text) instead of the full text",
    "S8": f"workflow keywords masked: regex {S8_MASK_PATTERN!r}, case-insensitive, replaced by a space",
    "S12": "Reiner report-text triggers masked (critical findings, hedging, recommendation, technical limitation; "
           "protocol 6y A), case-insensitive, replaced by a space",
}


def sensitivity_settings(name: str) -> dict:
    out = {"sensitivity": name, "sensitivity_version": SENSITIVITY_VERSION, "description": DESCRIPTIONS[name]}
    if name == "S8":
        out["s8_mask_pattern"] = S8_MASK_PATTERN
    if name == "S12":
        out["s12_mask_pattern"] = S12_MASK_PATTERN
    if name == "S3":
        out["s3_columns"] = S3_COLUMNS
    return out


def mask_keywords(text: str) -> str:
    return _S8_RE.sub(" ", text)


def mask_reiner_triggers(text: str) -> str:
    return _S12_RE.sub(" ", text)


def section_text(text: str) -> str:
    return section_input(text)[0] if text else text


TRANSFORMS = {"S4": section_text, "S8": mask_keywords, "S12": mask_reiner_triggers}


def _transform_batch(name: str, note_ids, texts) -> pa.Table:
    fn = TRANSFORMS[name]
    return pa.table({"note_id": pa.array(list(note_ids), type=pa.string()),
                     "text": pa.array([fn(t or "") for t in texts], type=pa.large_string())})


def materialise_text(source: Path, column: str, note_ids, name: str, out_path: Path, batch_size: int,
                     n_jobs: int = 1, log=print) -> Path:
    """Write the transformed text of the given reports to ``out_path`` once (resumes by reusing a finished file)."""
    if out_path.is_file():
        log(f"{name}: transformed text loaded from the run folder")
        return out_path
    wanted = set(pd.Series(note_ids).astype(str))
    partial = out_path.with_name(out_path.name + ".partial")

    def batches():
        for batch in pq.ParquetFile(source).iter_batches(columns=["note_id", column], batch_size=batch_size):
            part = batch.to_pandas()
            part = part[part["note_id"].astype(str).isin(wanted)]
            if len(part):
                yield part["note_id"].astype(str).to_numpy(), part[column].to_numpy(dtype=object)

    writer, n = None, 0
    try:
        jobs = Parallel(n_jobs=n_jobs, return_as="generator")(delayed(_transform_batch)(name, ids, texts) for ids, texts in batches())
        for table in jobs:
            if writer is None:
                writer = pq.ParquetWriter(partial, table.schema)
            writer.write_table(table)
            n += table.num_rows
    finally:
        if writer is not None:
            writer.close()
    if n != len(wanted):
        partial.unlink(missing_ok=True)
        raise D.CheckFailed(f"{name}: {n} transformed reports, expected {len(wanted)}")
    partial.replace(out_path)
    log(f"{name}: transformed text written ({n:,} reports)")
    return out_path


def check_r2_files(processed: Path) -> dict:
    """S1: the R2 text and R2 text features exist and carry rule R2 and the expected versions."""
    clean, feats = processed / "text_clean_R2.parquet", processed / "text_features_R2.parquet"
    missing = [p.name for p in (clean, feats) if not p.is_file()]
    if missing:
        raise D.CheckFailed(f"S1 needs {missing}: run 03_clean_text.py with CLEAN_RULE=R2 and 08_text_features.py --text-rule R2")
    versions = {}
    for name, path in (("clean_R2", clean), ("text_features_R2", feats)):
        cols = [c for c in D.columns_of(path) if D.is_version(c)]
        frame = D.read(path, cols)
        for c in cols:
            versions[f"{name}.{c}"] = sorted(frame[c].astype(str).unique())
    for key, values in versions.items():
        column = key.split(".", 1)[1]
        if column in ("text_rule", "cleaning_rule") and values != ["R2"]:
            raise D.CheckFailed(f"{key}: found {values}, expected R2")
        if column in D.EXPECTED_VERSIONS and values != [D.EXPECTED_VERSIONS[column]]:
            raise D.CheckFailed(f"{key}: found {values}, expected {D.EXPECTED_VERSIONS[column]}")
        if column == "provisional" and values != ["0"]:
            raise D.CheckFailed(f"{key}: provisional")
    return versions


def swap_text_features(df: pd.DataFrame, processed: Path) -> pd.DataFrame:
    """S1: replace the R1 text-feature columns of the cohort by the R2 values (same reports, same order)."""
    path = processed / "text_features_R2.parquet"
    r2 = D.read(path)
    r2 = r2.drop(columns=[c for c in r2.columns if D.is_version(c)])
    r2 = r2[r2["note_id"].isin(set(df["note_id"]))]
    shared = [c for c in r2.columns if c != "note_id" and c in df.columns]
    lacking = [c for c in ("rel_log_length", "n_core_sections", "weak_struct", "comparison_category") if c not in shared]
    if lacking:
        raise D.CheckFailed(f"text_features_R2.parquet lacks {lacking}")
    out = df.drop(columns=shared).merge(r2[["note_id"] + shared], on="note_id", how="left", validate="one_to_one")
    if len(out) != len(df) or not (out["note_id"].to_numpy() == df["note_id"].to_numpy()).all():
        raise D.CheckFailed("S1: report order changed after the R2 swap")
    D.check_inputs(out)
    return out


def add_s3_columns(df: pd.DataFrame, processed: Path) -> pd.DataFrame:
    extra = D.read(D.files(processed)["dataset"], ["note_id"] + S3_COLUMNS)
    extra = extra[extra["note_id"].isin(set(df["note_id"]))]
    out = df.merge(extra, on="note_id", how="left", validate="one_to_one")
    if not (out["note_id"].to_numpy() == df["note_id"].to_numpy()).all():
        raise D.CheckFailed("S3: report order changed")
    return out


def s3_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({c: as_category(frame[c]) for c in S3_COLUMNS}, index=frame.index)


def make_b2_s3(use_f5: bool = False, use_f7: bool = False):
    """B2 selected plus the S3 columns (one-hot, rare levels merged as for the exam)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from .baselines import fit_counting
    from .settings import B2_C, B2_MAX_ITER

    key = f"B2 S3 f5={use_f5} f7={use_f7}"

    def frames(part):
        X, transformer = design(part, use_f5, use_f7)
        X = pd.concat([X, s3_frame(part)], axis=1)
        steps = list(transformer.transformers) + [
            ("s3", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=RARE_EXAM_MIN), S3_COLUMNS)]
        return X, ColumnTransformer(steps)

    def score(train, test, outcome, seed):
        X_train, transformer = frames(train)
        X_test, _ = frames(test)
        model = Pipeline([("prep", transformer), ("lr", LogisticRegression(C=B2_C, solver="lbfgs", max_iter=B2_MAX_ITER))])
        fit_counting(model, X_train, train[outcome], key)
        return model.predict_proba(X_test)[:, 1]

    return score


def s3_levels(df: pd.DataFrame) -> dict:
    return {c: sorted(as_category(df[c]).unique()) for c in S3_COLUMNS}


def add_s3_gbm(X: pd.DataFrame, frame: pd.DataFrame, levels: dict) -> pd.DataFrame:
    X = X.copy()
    for c in S3_COLUMNS:
        X[c] = pd.Categorical(as_category(frame[c]), categories=levels[c])
    return X

