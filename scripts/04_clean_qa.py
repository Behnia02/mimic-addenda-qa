#!/usr/bin/env python3
"""QA of the C1 cleaned text. Writes ONLY aggregates to results/cleaning_qa.json.

Inputs (local / restricted, all under <processed>/)
    text_clean.parquet       sidecar from 03_clean_text.py (R1, main rule; rule checked with --expected-rule)
    text_clean_R2.parquet    optional, sidecar of the alternative rule (R2, sensitivity analysis)
    dataset.parquet          canonical dataset: note_id, text, has_addendum (+ subject_id if needed)
    subject_split.parquet    split assignment (one row per subject, or per note)

The sidecar has no text, has_addendum or split, so they are joined here by note_id. The files are
read in batches and only small numeric columns are kept, so no report text stays in memory.

Output rules
- No text, no note_id, no other identifier is written.
- A count between 1 and 9 is shown as "<10". If a cell of a pair is suppressed, the pair total is too.
- Effects by outcome use the TRAIN split only.
- This script never modifies any input file.

Usage (inside the activated .venv):
    python scripts/04_clean_qa.py [--overwrite]

TODO (confirm): the column names of subject_split.parquet. Change them with --split-key / --split-col.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from addenda.config import load_config
from addenda.text import (
    RULES_VERSION,
    find_addendum_cut_position,
    normalize_unicode_whitespace,
)

MIN_CELL = 10
QUANTILES = (0.25, 0.5, 0.75)
STEM = "addend"  # guard:allow lowercase stem, used only to count mentions that remain
REPO_ROOT = Path(__file__).resolve().parents[1]
SUPPRESSED = f"<{MIN_CELL}"

# Reference values from the guide (train). Shown next to the observed ones, not used as pass/fail.
ALTERNATIVE_RULE = {"R1": "R2", "R2": "R1"}

REFERENCE_C1_V1 = {
    "R2": {"changed": 556, "addendum_only": 14, "median_words_removed": 31},
    "R1": {"changed": 407, "addendum_only": 14, "median_words_removed": 28},
    "mentions_remaining_pct_positives": 7.30,
    "mentions_remaining_pct_negatives": 0.089,
}


# ---- suppression helpers ---------------------------------------------------------------------


def suppress(n: int):
    return SUPPRESSED if 0 < n < MIN_CELL else int(n)


def by_outcome(mask: pd.Series, y: pd.Series) -> dict:
    """Counts by outcome with complementary suppression.

    If either outcome cell is between 1 and 9, BOTH outcome cells are shown as "<10"
    and only the total is shown. Hiding only the small cell is not enough: the total is
    published elsewhere (e.g. in r1_vs_r2), so the hidden cell could be derived by
    subtracting the visible one. A total between 1 and 9 is hidden as well.
    """
    cells = {"0": int((mask & (y == 0)).sum()), "1": int((mask & (y == 1)).sum())}
    small_cell = any(0 < v < MIN_CELL for v in cells.values())
    out = {k: (SUPPRESSED if small_cell else v) for k, v in cells.items()}
    out["all"] = suppress(cells["0"] + cells["1"])
    return out


def quantiles(values: pd.Series):
    v = values.dropna()
    if len(v) < MIN_CELL:
        return SUPPRESSED
    return {f"q{int(q * 100)}": float(v.quantile(q)) for q in QUANTILES}


def quantiles_by_outcome(values: pd.Series, y: pd.Series) -> dict:
    return {str(k): quantiles(values[y == k]) for k in (0, 1)}


def median_or_suppressed(values: pd.Series):
    return float(values.median()) if len(values) >= MIN_CELL else SUPPRESSED


# ---- reading ----------------------------------------------------------------------------------


def need(path: Path, columns: list[str]) -> None:
    if not path.is_file():
        raise SystemExit(f"ERROR: file not found: {path}")
    present = pq.ParquetFile(path).schema_arrow.names
    missing = [c for c in columns if c not in present]
    if missing:
        raise SystemExit(f"ERROR: {path.name} lacks columns {missing}. Columns present: {present}")


def batches(path: Path, columns: list[str], size: int):
    for b in pq.ParquetFile(path).iter_batches(batch_size=size, columns=columns):
        yield b.to_pandas()


# ---- main -------------------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split-key", default=None, help="join key in subject_split (default: auto)")
    p.add_argument("--split-col", default="split")
    p.add_argument("--train-value", default="train")
    p.add_argument("--batch-size", type=int, default=50000)
    p.add_argument("--expected-rule", default="R1", choices=["R1", "R2"])
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.batch_size <= 0:
        raise SystemExit("ERROR: --batch-size must be > 0.")

    processed = Path(load_config().processed)
    clean_path = processed / "text_clean.parquet"
    alt_rule = ALTERNATIVE_RULE[a.expected_rule]
    alt_path = processed / f"text_clean_{alt_rule}.parquet"
    data_path = processed / "dataset.parquet"
    split_path = processed / "subject_split.parquet"
    out_path = REPO_ROOT / "results" / "cleaning_qa.json"
    if out_path.exists() and not a.overwrite:
        raise SystemExit(f"ERROR: {out_path} already exists. Use --overwrite after checking it.")

    # 1. Which notes are in train?
    split_cols = pq.ParquetFile(split_path).schema_arrow.names if split_path.is_file() else []
    key = a.split_key or ("note_id" if "note_id" in split_cols else "subject_id")
    need(split_path, [key, a.split_col])
    split = pq.read_table(split_path, columns=[key, a.split_col]).to_pandas()
    train_keys = set(split.loc[split[a.split_col] == a.train_value, key])
    if not train_keys:
        raise SystemExit(f"ERROR: no rows with {a.split_col} == {a.train_value!r} in {split_path.name}")

    # 2. Raw side: keep only numbers for train notes.
    data_cols = ["note_id", "text", "has_addendum"] + ([] if key == "note_id" else [key])
    need(data_path, data_cols)
    raw_parts, n_dataset = [], 0
    for df in batches(data_path, data_cols, a.batch_size):
        n_dataset += len(df)
        tr = df[df[key].isin(train_keys)]
        raw_parts.append(
            pd.DataFrame(
                {
                    "note_id": tr["note_id"],
                    "has_addendum": tr["has_addendum"].astype(int),
                    "words_raw": tr["text"].str.split().str.len(),
                    "chars_raw": tr["text"].str.len(),
                }
            )
        )
    raw = pd.concat(raw_parts, ignore_index=True)
    train_ids = set(raw["note_id"])

    # 3. Clean side: integrity checks on ALL rows, numbers kept for train rows.
    clean_cols = [
    "note_id",
    "text_clean",
    "addendum_only_report",
    "text_n_chars_clean",
    "text_n_words_clean",
    "rules_version",
    "cleaning_rule",
    ]

    need(clean_path, clean_cols)
    n_clean = n_null = n_special = n_headers = 0
    n_bad_rules_version = 0
    n_bad_cleaning_rule = 0
    clean_parts = []
    for df in batches(clean_path, clean_cols, a.batch_size):
        n_clean += len(df)
        n_null += int(df["text_clean"].isna().sum())
        n_bad_rules_version += int(
            df["rules_version"].ne(RULES_VERSION).sum()
        )
        n_bad_cleaning_rule += int(
            df["cleaning_rule"].ne(a.expected_rule).sum()
        )
        texts = df["text_clean"].fillna("")
        n_special += sum(normalize_unicode_whitespace(t) != t for t in texts)
        n_headers += sum(find_addendum_cut_position(t, rule=a.expected_rule) is not None for t in texts)
        keep = df["note_id"].isin(train_ids)
        tr = df[keep]
        clean_parts.append(
            pd.DataFrame(
                {
                    "note_id": tr["note_id"],
                    "addendum_only": tr["addendum_only_report"].astype(bool),
                    "words_clean": tr["text_n_words_clean"],
                    "chars_clean": tr["text_n_chars_clean"],
                    "has_stem": texts[keep].str.lower().str.contains(STEM, regex=False),
                }
            )
        )
    clean = pd.concat(clean_parts, ignore_index=True)

    train = raw.merge(clean, on="note_id", how="inner", validate="one_to_one")
    y = train["has_addendum"]

    result: dict = {
        "checks": {
            "clean_row_count_matches_dataset": n_clean == n_dataset,
            "no_null_text_clean": n_null == 0,
            "no_special_unicode_whitespace": n_special == 0,
            "no_removable_header_left": n_headers == 0,
            "train_rows_match_between_files": len(train) == len(raw) == len(clean),
            "clean_never_longer_than_raw": bool((train["chars_clean"] <= train["chars_raw"]).all()),
            "rules_version_is_expected": n_bad_rules_version == 0,
            "cleaning_rule_is_expected": n_bad_cleaning_rule == 0,
        },
        "expected_cleaning_rule": a.expected_rule,
        "n_rows_dataset": n_dataset,
        "n_train": by_outcome(pd.Series(True, index=train.index), y),
        "special_whitespace_remaining_all_rows": suppress(n_special),
        "removable_headers_remaining_all_rows": suppress(n_headers),
        "unexpected_rules_version_rows": suppress(n_bad_rules_version),
        "unexpected_cleaning_rule_rows": suppress(n_bad_cleaning_rule),
    }

    # 4. Effect of the cleaning, by outcome, train only.
    removed = train["words_raw"] - train["words_clean"]
    changed = removed > 0
    result["changed_words_removed"] = by_outcome(changed, y)
    result["changed_length_in_chars"] = by_outcome(train["chars_clean"] < train["chars_raw"], y)
    result["addendum_only_report"] = by_outcome(train["addendum_only"], y)
    result["fewer_than_20_words_after_cleaning"] = suppress(int((train["words_clean"] < 20).sum()))
    result["checks"]["empty_only_where_addendum_only"] = bool(
        (~(train["words_clean"] == 0) | train["addendum_only"]).all()
    )
    result["median_words_removed_among_changed"] = median_or_suppressed(removed[changed])

    # 5. Leakage created by the cleaning itself: lengths before and after, by outcome.
    result["words_raw_quantiles"] = quantiles_by_outcome(train["words_raw"], y)
    result["words_clean_quantiles"] = quantiles_by_outcome(train["words_clean"], y)
    result["chars_raw_quantiles"] = quantiles_by_outcome(train["chars_raw"], y)
    result["chars_clean_quantiles"] = quantiles_by_outcome(train["chars_clean"], y)
    result["words_removed_quantiles_among_changed"] = quantiles_by_outcome(removed[changed], y[changed])

    # 6. Mentions that remain. NOT expected to be zero: future announcements stay in the text.
    result["mentions_remaining"] = by_outcome(train["has_stem"], y)
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    hit_pos, hit_neg = int((train["has_stem"] & (y == 1)).sum()), int((train["has_stem"] & (y == 0)).sum())
    result["mentions_remaining_rate_pct"] = {
        "1": round(100 * hit_pos / pos, 3) if hit_pos >= MIN_CELL and pos >= MIN_CELL else SUPPRESSED,
        "0": round(100 * hit_neg / neg, 3) if hit_neg >= MIN_CELL and neg >= MIN_CELL else SUPPRESSED,
        "reference_c1_v1_1": REFERENCE_C1_V1["mentions_remaining_pct_positives"],
        "reference_c1_v1_0": REFERENCE_C1_V1["mentions_remaining_pct_negatives"],
    }

    # 7. R1 versus R2. The alternative rule comes from its own sidecar, if it exists.
    main_rule = {
        "changed": suppress(int(changed.sum())),
        "addendum_only_report": suppress(int(train["addendum_only"].sum())),
        "median_words_removed_among_changed": median_or_suppressed(removed[changed]),
        "reference_c1_v1": REFERENCE_C1_V1[a.expected_rule],
    }
    if alt_path.is_file():
        r1_cols = [
            "note_id",
            "addendum_only_report",
            "text_n_words_clean",
            "rules_version",
            "cleaning_rule",
        ]
        need(alt_path, r1_cols)
        r1_bad_version = 0
        r1_bad_rule = 0
        r1_parts = []
        n_r1 = 0

        for df in batches(alt_path, r1_cols, a.batch_size):
            n_r1 += len(df)

            r1_bad_version += int(
                df["rules_version"].ne(RULES_VERSION).sum()
            )
            r1_bad_rule += int(
                df["cleaning_rule"].ne(alt_rule).sum()
            )

            r1_parts.append(
                df[df["note_id"].isin(train_ids)][
                    [
                        "note_id",
                        "addendum_only_report",
                        "text_n_words_clean",
                    ]
                ]
            )

        r1_clean = pd.concat(r1_parts, ignore_index=True)

        r1 = raw.merge(
            r1_clean,
            on="note_id",
            how="inner",
            validate="one_to_one",
        )
        r1_removed = r1["words_raw"] - r1["text_n_words_clean"]
        r1_changed = r1_removed > 0
        r1_train_coverage_ok = len(r1) == len(raw) == len(r1_clean)
        r1_summary = {
            "changed": suppress(int(r1_changed.sum())),
            "addendum_only_report": suppress(int(r1["addendum_only_report"].astype(bool).sum())),
            "median_words_removed_among_changed": median_or_suppressed(r1_removed[r1_changed]),
            "reference_c1_v1": REFERENCE_C1_V1[alt_rule],
            "train_rows_match": r1_train_coverage_ok,
            "rules_version_is_expected": r1_bad_version == 0,
            "cleaning_rule_is_expected": r1_bad_rule == 0,
            "unexpected_rules_version_rows": suppress(r1_bad_version),
            "unexpected_cleaning_rule_rows": suppress(r1_bad_rule),
            "row_count_matches_dataset": n_r1 == n_dataset,
        }
    else:
        r1_summary = f"{alt_path.name} not found: run 03_clean_text.py with CLEAN_RULE={alt_rule} first."
    result["r1_vs_r2"] = {a.expected_rule: main_rule, alt_rule: r1_summary}

    critical_checks = [
        "clean_row_count_matches_dataset",
        "no_null_text_clean",
        "no_special_unicode_whitespace",
        "no_removable_header_left",
        "train_rows_match_between_files",
        "clean_never_longer_than_raw",
        "rules_version_is_expected",
        "cleaning_rule_is_expected",
        "empty_only_where_addendum_only",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    failed_checks = [
        name
        for name in critical_checks
        if result["checks"].get(name) is not True
    ]

    if alt_path.is_file():
        r1_checks = result["r1_vs_r2"][alt_rule]

        if r1_checks["train_rows_match"] is not True:
            failed_checks.append(f"{alt_rule}_train_rows_match")

        if r1_checks["rules_version_is_expected"] is not True:
            failed_checks.append(f"{alt_rule}_rules_version_is_expected")

        if r1_checks["cleaning_rule_is_expected"] is not True:
            failed_checks.append(f"{alt_rule}_cleaning_rule_is_expected")

        if r1_checks["row_count_matches_dataset"] is not True:
            failed_checks.append(f"{alt_rule}_row_count_matches_dataset")

    print(
        f"Wrote {out_path}. Aggregates only, "
        f"cells below {MIN_CELL} shown as {SUPPRESSED!r}."
    )

    if failed_checks:
        raise SystemExit(
            "QA FAILED: critical checks failed: "
            + ", ".join(failed_checks)
        )

if __name__ == "__main__":
    main()