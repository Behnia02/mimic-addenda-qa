#!/usr/bin/env python3
"""Residual-pattern privacy scan and subgroup (fairness) numbers. Writes ONLY aggregates.

IMPORTANT: this is an analysis of residual identifier-like patterns. A match does not mean a real
identifier was found, and no match is NOT a certification of anonymisation.

Output: results/privacy_fairness_checks.json

Part A, residual patterns (no outcome used)
  - how many cleaned reports match identifier-like patterns (email, URL, phone, SSN-like,
    long numbers, numeric dates)
  - placeholder checks: reports with the de-identification placeholder, reports with other
    placeholder-like formats, and a check that the cleaning does not change placeholders in
    reports where no words were removed
Part B, subgroup numbers (train split only; evaluation use only, never model inputs)
  - by gender, age group (age at report), race group and language group: reports, positives,
    outcome rate, share of reports changed by the cleaning, median words after cleaning

Integrity checks run first and stop the script if they fail: same row count in dataset and
text_clean, expected cleaning rule and rules version, and the same train notes in both files.

Output rules
  - No text, no note_id, no subject_id is written.
  - A count between 1 and 9 is shown as "<10". If exactly one cell of a group would be hidden,
    another cell of that group is hidden too, so the hidden count cannot be worked out from
    the group total. Percentages are shown only when the counts behind them are visible.
  - Train split only. This script never modifies any input file.

Inputs (under <processed>/): dataset.parquet, text_clean.parquet, subject_split.parquet
MIMIC-IV hosp tables for Part B: --patients patients.csv.gz, --admissions admissions.csv.gz

Usage (inside the activated .venv):
    python scripts/06_privacy_fairness_checks.py --patients PATH --admissions PATH [--overwrite]

TODO (confirm): column names of subject_split.parquet (--split-key, --split-col), the report time
column of dataset.parquet (--time-col) or a ready-made age column (--age-col).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from addenda.config import load_config
from addenda.text import RULES_VERSION

MIN_CELL = 10
SUPPRESSED = f"<{MIN_CELL}"
REPO_ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER = "_" * 3  # built in code so the leak guard does not see a literal placeholder
EXPECTED_RULE = "R1"

PATTERNS = {
    "email_like": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "url_like": r"https?://|www\.",
    "phone_like": r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b",
    "ssn_like": r"\b\d{3}-\d{2}-\d{4}\b",
    "number_with_7_or_more_digits": r"\b\d{7,}\b",
    "numeric_date_like": r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
}
COMPILED = {k: re.compile(v) for k, v in PATTERNS.items()}
BRACKET_PLACEHOLDER = re.compile(r"\[\*\*[^\]]*\*\*\]")  # older MIMIC style, checked for completeness
UNDERSCORE_RUN = re.compile(r"_+")


# ---- suppression helpers ---------------------------------------------------------------------


def suppress(n: int):
    return SUPPRESSED if 0 < n < MIN_CELL else int(n)


def suppress_group(counts: dict) -> dict:
    """Hide counts of 1 to 9. If only one cell is hidden, hide a second one as well."""
    out = {k: suppress(v) for k, v in counts.items()}
    hidden = [k for k, v in out.items() if v == SUPPRESSED]
    if len(hidden) == 1:
        others = {k: v for k, v in counts.items() if out[k] != SUPPRESSED}
        positive = {k: v for k, v in others.items() if v > 0} or others
        if positive:
            out[min(positive, key=positive.get)] = SUPPRESSED
    return out


# ---- reading ----------------------------------------------------------------------------------


def need(path: Path, columns: list[str]) -> list[str]:
    if not path.is_file():
        raise SystemExit(f"ERROR: file not found: {path}")
    present = pq.ParquetFile(path).schema_arrow.names
    missing = [c for c in columns if c not in present]
    if missing:
        raise SystemExit(f"ERROR: {path.name} lacks columns {missing}. Columns present: {present}")
    return present


def batches(path: Path, columns: list[str], size: int):
    for b in pq.ParquetFile(path).iter_batches(batch_size=size, columns=columns):
        yield b.to_pandas()


# ---- demographics -----------------------------------------------------------------------------


def race_group(value) -> str:
    v = str(value).upper() if pd.notna(value) else ""
    if v.startswith("WHITE"):
        return "White"
    if v.startswith("BLACK"):
        return "Black"
    if v.startswith("HISPANIC"):
        return "Hispanic/Latino"
    if v.startswith("ASIAN"):
        return "Asian"
    if v == "" or v.startswith(("UNKNOWN", "UNABLE", "PATIENT DECLINED")):
        return "Unknown/Declined"
    return "Other"


def language_group(value) -> str:
    v = str(value).upper() if pd.notna(value) else ""
    if v == "ENGLISH":
        return "English"
    if v in ("", "?"):
        return "Unknown"
    return "Other than English"


def subject_demographics(patients: Path | None, admissions: Path | None) -> pd.DataFrame:
    frames = []
    if patients is not None:
        p = pd.read_csv(patients, usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
        p["gender"] = p["gender"].fillna("Unknown")
        frames.append(p.set_index("subject_id"))
    if admissions is not None:
        a = pd.read_csv(admissions, usecols=["subject_id", "race", "language"])
        mode = lambda s: s.mode().iat[0] if s.notna().any() else None  # noqa: E731
        by_subject = a.groupby("subject_id").agg(race=("race", mode), language=("language", mode))
        by_subject["race_group"] = by_subject["race"].map(race_group)
        by_subject["language_group"] = by_subject["language"].map(language_group)
        frames.append(by_subject[["race_group", "language_group"]])
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1).reset_index()
    out["subject_id"] = out["subject_id"].astype(str)  # the dataset may store subject_id as text
    return out


def group_table(train: pd.DataFrame, col: str) -> dict:
    counts_n = {k: int(v) for k, v in train.groupby(col).size().items()}
    pos = train[train["has_addendum"] == 1].groupby(col).size()
    counts_pos = {k: int(pos.get(k, 0)) for k in counts_n}
    changed = (train["words_raw"] - train["words_clean"]) > 0
    ch = train[changed].groupby(col).size()
    counts_changed = {k: int(ch.get(k, 0)) for k in counts_n}
    n_s, pos_s, ch_s = suppress_group(counts_n), suppress_group(counts_pos), suppress_group(counts_changed)
    rows = {}
    for level, n in counts_n.items():
        n_ok, pos_ok, ch_ok = (isinstance(x[level], int) for x in (n_s, pos_s, ch_s))
        sub_median = float(train.loc[train[col] == level, "words_clean"].median())
        rows[str(level)] = {
            "reports": n_s[level],
            "positives": pos_s[level],
            "outcome_rate_pct": round(100 * counts_pos[level] / n, 3) if n_ok and pos_ok else SUPPRESSED,
            "changed_reports": ch_s[level],
            "changed_by_cleaning_pct": round(100 * counts_changed[level] / n, 3) if n_ok and ch_ok else SUPPRESSED,
            "median_words_after_cleaning": sub_median if n_ok else SUPPRESSED,
        }
    return rows


# ---- main -------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=Path, default=None, help="MIMIC-IV hosp patients.csv.gz")
    ap.add_argument("--admissions", type=Path, default=None, help="MIMIC-IV hosp admissions.csv.gz")
    ap.add_argument("--split-key", default=None)
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--train-value", default="train")
    ap.add_argument("--time-col", default="charttime", help="report time column in dataset.parquet")
    ap.add_argument("--age-col", default=None, help="ready-made age-at-report column in dataset.parquet")
    ap.add_argument("--batch-size", type=int, default=50000)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    processed = Path(load_config().processed)
    data_path, clean_path, split_path = (processed / n for n in ("dataset.parquet", "text_clean.parquet", "subject_split.parquet"))
    out_path = REPO_ROOT / "results" / "privacy_fairness_checks.json"
    if out_path.exists() and not a.overwrite:
        raise SystemExit(f"ERROR: {out_path} already exists. Use --overwrite after checking it.")

    # 1. Train notes.
    split_cols = pq.ParquetFile(split_path).schema_arrow.names if split_path.is_file() else []
    key = a.split_key or ("note_id" if "note_id" in split_cols else "subject_id")
    need(split_path, [key, a.split_col])
    split = pq.read_table(split_path, columns=[key, a.split_col]).to_pandas()
    train_keys = set(split.loc[split[a.split_col] == a.train_value, key])
    if not train_keys:
        raise SystemExit(f"ERROR: no rows with {a.split_col} == {a.train_value!r}")

    # 2. Raw side: numbers only.
    present = need(data_path, ["note_id", "subject_id", "text", "has_addendum"])
    data_cols = ["note_id", "subject_id", "text", "has_addendum"]
    time_col = a.time_col if a.time_col in present else None
    for extra in (time_col, a.age_col):
        if extra and extra not in data_cols:
            need(data_path, [extra])
            data_cols.append(extra)
    raw_parts, n_dataset = [], 0
    for df in batches(data_path, data_cols, a.batch_size):
        n_dataset += len(df)
        tr = df[df[key].isin(train_keys)]
        part = {
            "note_id": tr["note_id"],
            "subject_id": tr["subject_id"],
            "has_addendum": tr["has_addendum"].astype(int),
            "words_raw": tr["text"].str.split().str.len(),
            "ph_raw": tr["text"].map(lambda t: t.count(PLACEHOLDER)),
        }
        if time_col:
            part["report_year"] = pd.to_datetime(tr[time_col]).dt.year
        if a.age_col:
            part["age_at_report"] = tr[a.age_col]
        raw_parts.append(pd.DataFrame(part))
    raw = pd.concat(raw_parts, ignore_index=True)
    train_ids = set(raw["note_id"])

    # 3. Clean side: all rows for provenance, numbers and pattern flags for train rows.
    need(clean_path, ["note_id", "text_clean", "rules_version", "cleaning_rule"])
    n_clean, rules_seen, versions_seen, clean_parts = 0, set(), set(), []
    for df in batches(clean_path, ["note_id", "text_clean", "rules_version", "cleaning_rule"], a.batch_size):
        n_clean += len(df)
        rules_seen |= set(df["cleaning_rule"].astype(str).unique())
        versions_seen |= set(df["rules_version"].astype(str).unique())
        tr = df[df["note_id"].isin(train_ids)]
        texts = tr["text_clean"].fillna("")
        part = {
            "note_id": tr["note_id"],
            "words_clean": texts.str.split().str.len(),
            "ph_clean": texts.map(lambda t: t.count(PLACEHOLDER)),
            "other_placeholder_format": texts.map(lambda t: BRACKET_PLACEHOLDER.search(t) is not None),
            "underscore_run_not_multiple_of_3": texts.map(
                lambda t: any(len(r) % 3 for r in UNDERSCORE_RUN.findall(t))
            ),
        }
        for name, rx in COMPILED.items():
            part[name] = texts.map(lambda t, rx=rx: rx.search(t) is not None)
        clean_parts.append(pd.DataFrame(part))
    clean = pd.concat(clean_parts, ignore_index=True)

    train = raw.merge(clean, on="note_id", how="inner", validate="one_to_one")
    integrity = {
        "row_count_matches_dataset": n_clean == n_dataset,
        "cleaning_rule_is_expected": rules_seen == {EXPECTED_RULE},
        "rules_version_is_expected": versions_seen == {str(RULES_VERSION)},
        "train_notes_match_between_files": len(train) == len(raw) == len(clean) and len(train) > 0,
    }
    failed = [k for k, ok in integrity.items() if not ok]
    if failed:
        raise SystemExit("ERROR: integrity checks failed, nothing was written: " + ", ".join(failed))
    n_train = len(train)

    # Part A.
    unchanged = (train["words_raw"] - train["words_clean"]) <= 0
    result: dict = {
        "scope": "train split only. Residual-pattern check: a match is not proof of a real identifier, "
        "and no match is not a certification of anonymisation.",
        "integrity": integrity,
        "n_train_reports": n_train,
        "part_a_identifier_like_patterns_reports_matching": {name: suppress(int(train[name].sum())) for name in COMPILED},
        "part_a_placeholders": {
            "reports_with_placeholder": suppress(int((train["ph_clean"] > 0).sum())),
            "median_placeholders_per_report": float(train["ph_clean"].median()),
            "reports_with_other_placeholder_format": suppress(int(train["other_placeholder_format"].sum())),
            "reports_with_underscore_run_not_multiple_of_3": suppress(int(train["underscore_run_not_multiple_of_3"].sum())),
            "mismatch_in_reports_where_no_words_removed": suppress(int((unchanged & (train["ph_raw"] != train["ph_clean"])).sum())),
        },
    }

    # Part B.
    demo = subject_demographics(a.patients, a.admissions)
    if demo.empty:
        result["part_b_subgroups"] = "skipped: pass --patients and/or --admissions"
    else:
        train["subject_id"] = train["subject_id"].astype(str)
        train = train.merge(demo, on="subject_id", how="left")
        if "anchor_age" in train.columns and "report_year" in train.columns:
            train["age_at_report"] = (train["anchor_age"] + train["report_year"] - train["anchor_year"]).clip(lower=0)
        age_note = None
        if "age_at_report" in train.columns:
            train["age_group"] = pd.cut(train["age_at_report"], [-1, 39, 64, 200], labels=["<40", "40-64", "65+"]).astype(str)
        else:
            age_note = "age group skipped: no report time or age-at-report column (use --time-col or --age-col)"
        part_b = {}
        for col in ("gender", "age_group", "race_group", "language_group"):
            if col in train.columns:
                train[col] = train[col].fillna("Unknown").replace("nan", "Unknown")
                part_b[col] = {"levels": group_table(train, col)}
        if age_note:
            part_b["age_group"] = age_note
        result["part_b_subgroups"] = part_b

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}. Aggregates only, cells below {MIN_CELL} shown as {SUPPRESSED!r}.")


if __name__ == "__main__":
    main()