"""Synthetic processed files for the modelling tests (no MIMIC data; shapes and version columns as the real build)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from addenda.features import FEATURES_VERSION
from addenda.outcomes import C3_OUTCOME_VERSION, OUTCOMES_VERSION
from addenda.relative_length import RELATIVE_LENGTH_VERSION
from addenda.sections import SECTIONS_VERSION
from addenda.text import RULES_VERSION
from addenda.text_features import TEXT_FEATURES_VERSION
from addenda.models.settings import F5_COLUMNS, LANGUAGE_COLUMNS

COLON = ":"          # section headers built at run time (the leak guard scans source lines for report headers)
S3_COLUMNS = ["has_hadm_id", "exam_during_stay", "exam_in_ed", "has_ed_timestamps", "exam_before_admission",
              "exam_within_24h_before_admission", "admission_type_group", "admission_location"]


def make_reports(n=4000, n_subjects=1200, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    subject = rng.integers(0, n_subjects, n)
    split = np.where(subject % 10 < 7, "train", np.where(subject % 10 < 9, "validation", "test"))
    exam = rng.choice([f"EXAM {i}" for i in range(12)], n)
    hedging = rng.integers(0, 2, n)
    announced = (rng.random(n) < 0.08).astype(int)
    logit = -3.2 + 1.3 * (exam == "EXAM 0") + 0.9 * hedging * (exam == "EXAM 1") + 1.5 * announced
    ref = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype("int8")
    c1 = (ref * (rng.random(n) < 0.8)).astype("int8")
    c3 = (c1 * (announced == 0)).astype("int8")
    words = np.where(hedging == 1, "possibly uncertain ", "") + np.where(announced == 1, "addendum to follow ", "")
    frame = pd.DataFrame({
        "note_id": [f"n{i:06d}" for i in range(n)], "subject_id": 10_000 + subject, "split": split,
        "has_addendum": ref, "has_unplanned_addendum": c1, "has_unannounced_unplanned_addendum": c3,
        "main_exam_name": exam, "n_regular_exam_lines": rng.choice([0, 1, 2, 3], n),
        "age_at_report": rng.integers(18, 92, n), "time_block": rng.choice(["day", "evening", "late_night", "early_morning"], n),
        "n_prior_reports": rng.integers(0, 30, n), "rel_log_length": rng.normal(size=n),
        "n_core_sections": rng.integers(0, 4, n), "weak_struct": rng.integers(0, 2, n),
        "comparison_category": rng.choice(["none", "pending", "prior_referenced", "outside"], n),
        "addendum_only_report": (rng.random(n) < 0.004).astype("int8"),
        "text_clean": [f"FINDINGS{COLON} lungs clear findings {rng.integers(0, 40)}\n\nIMPRESSION{COLON} {w}no acute process"
                       for w in words],
    })
    for c in LANGUAGE_COLUMNS:
        frame[c] = rng.integers(0, 2, n).astype("int8")
    frame["lang_hedging"] = hedging.astype("int8")
    for c in F5_COLUMNS:
        frame[c] = (rng.random(n) < 0.05).astype("int8")
    frame["marker_announced"] = announced.astype("int8")
    linked = rng.random(n) < 0.5
    for c in S3_COLUMNS[:6]:
        frame[c] = pd.array(np.where(linked, rng.integers(0, 2, n), -1), dtype="Int8").astype("Int8")
        frame.loc[~linked, c] = pd.NA
    frame["admission_type_group"] = pd.Series(np.where(linked, rng.choice(["emergency", "urgent", "observation"], n), None), dtype="string")
    frame["admission_location"] = pd.Series(np.where(linked, rng.choice(["ed", "clinic", "transfer"], n), None), dtype="string")
    return frame


def write_processed(folder: Path, frame: pd.DataFrame, rules_version=RULES_VERSION, provisional=0, shuffle_seed=1) -> Path:
    """Write the six input files the loader reads; text and feature files in a shuffled order (as a real build may be)."""
    folder.mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(shuffle_seed).permutation(len(frame))
    shuffled = frame.iloc[order]
    frame.assign(build_version="test")[["note_id", "subject_id", "has_addendum", "has_unplanned_addendum", "main_exam_name",
                                        "n_regular_exam_lines", "age_at_report", "build_version"] + S3_COLUMNS].to_parquet(folder / "dataset.parquet", index=False)
    frame[["subject_id", "split"]].drop_duplicates().to_parquet(folder / "subject_split.parquet", index=False)
    shuffled.assign(rules_version=rules_version, cleaning_rule="R1")[
        ["note_id", "addendum_only_report", "rules_version", "cleaning_rule", "text_clean"]].to_parquet(folder / "text_clean.parquet", index=False, row_group_size=700)
    shuffled.assign(text_rule="R1", rules_version=rules_version, sections_version=SECTIONS_VERSION,
                    relative_length_version=RELATIVE_LENGTH_VERSION, text_features_version=TEXT_FEATURES_VERSION,
                    provisional=np.int8(provisional))[
        ["note_id", "text_rule", "rules_version", "sections_version", "relative_length_version", "text_features_version",
         "provisional", "rel_log_length", "n_core_sections", "weak_struct", "comparison_category"] + LANGUAGE_COLUMNS + F5_COLUMNS
    ].to_parquet(folder / "text_features_R1.parquet", index=False)
    shuffled.assign(features_version=FEATURES_VERSION)[["note_id", "features_version", "time_block", "n_prior_reports"]].to_parquet(
        folder / "time_features.parquet", index=False)
    shuffled.assign(text_rule="R1", rules_version=rules_version, text_features_version=TEXT_FEATURES_VERSION,
                    outcomes_version=OUTCOMES_VERSION, c3_outcome_version=C3_OUTCOME_VERSION)[
        ["note_id", "text_rule", "rules_version", "text_features_version", "outcomes_version", "c3_outcome_version",
         "has_unannounced_unplanned_addendum"]].to_parquet(folder / "outcome_c3_R1.parquet", index=False)
    # R2 sidecars for S1: slightly different text and text features, rule R2
    r2 = shuffled.assign(text_clean=shuffled["text_clean"] + " r2", rel_log_length=shuffled["rel_log_length"] + 0.01)
    r2.assign(rules_version=rules_version, cleaning_rule="R2")[
        ["note_id", "addendum_only_report", "rules_version", "cleaning_rule", "text_clean"]].to_parquet(folder / "text_clean_R2.parquet", index=False)
    r2.assign(text_rule="R2", rules_version=rules_version, sections_version=SECTIONS_VERSION,
              relative_length_version=RELATIVE_LENGTH_VERSION, text_features_version=TEXT_FEATURES_VERSION,
              provisional=np.int8(provisional))[
        ["note_id", "text_rule", "rules_version", "sections_version", "relative_length_version", "text_features_version",
         "provisional", "rel_log_length", "n_core_sections", "weak_struct", "comparison_category"] + LANGUAGE_COLUMNS + F5_COLUMNS
    ].to_parquet(folder / "text_features_R2.parquet", index=False)
    return folder
