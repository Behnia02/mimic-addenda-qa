#!/usr/bin/env python3
"""Local closing check for BCR-3 (decision record C7) after rebuilding with build v1.1.6.

Reads the local dataset.parquet and subject_split.parquet (they never leave the machine) and
prints AGGREGATE results only: PASS/FAIL per check and counts with cells < 10 suppressed.
The printed output is safe to paste into the PR or to share with the team.

Also checks BCR-6 (`approx_exam_year` = midpoint of the anchor window + years from anchor).

Usage:  python tools/verify_bcr3.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from addenda.config import load_config  # noqa: E402

MIN_CELL = 10
EXPECTED = {
    "rows": 2_295_635, "positives": 25_600, "columns": 54,
    "type_a": {"train": 3_695, "validation": 771, "test": 815},   # tools/c7_rule_counts.py
    "positives_train": 17_887,
}
OUTCOMES = ["has_addendum", "addendum_pathology_correlation", "has_unplanned_addendum"]


def shown(n: int) -> str:
    return str(n) if n >= MIN_CELL or n == 0 else f"<{MIN_CELL}"


def main() -> int:
    processed = Path(load_config().processed)
    dataset, split_file = processed / "dataset.parquet", processed / "subject_split.parquet"
    names = pq.ParquetFile(dataset).schema_arrow.names
    frame = pd.read_parquet(dataset, columns=["subject_id"] + OUTCOMES
                            + ["anchor_year_group", "years_from_anchor", "approx_exam_year"])
    split = pd.read_parquet(split_file, columns=["subject_id", "split"])
    frame = frame.merge(split, on="subject_id", how="left", validate="many_to_one")
    results = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    a, c1, h = frame["addendum_pathology_correlation"], frame["has_unplanned_addendum"], frame["has_addendum"]
    by_split = frame.groupby("split")[OUTCOMES].sum().astype("int64")   # int8 would overflow in %

    check("row count unchanged", len(frame) == EXPECTED["rows"], f"{len(frame):,}")
    check("54 columns, no duplicates", len(names) == EXPECTED["columns"] == len(set(names)), str(len(names)))
    check("no addendum-text column in the dataset", not [n for n in names if "addendum" in n and n not in OUTCOMES + ["n_addenda"]])
    check("positives unchanged (has_addendum)", int(h.sum()) == EXPECTED["positives"], f"{int(h.sum()):,}")
    check("outcome columns are binary", bool(frame[OUTCOMES].isin([0, 1]).all().all()))
    check("type A only on reports with an addendum", bool((a <= h).all()))
    check("c1 <= has_addendum", bool((c1 <= h).all()))
    check("c1 = has_addendum - type A", bool((c1 == h - a).all()))
    check("every report assigned to a split", bool(frame["split"].notna().all()))
    check("train positives = 17,887", int(by_split.loc["train", "has_addendum"]) == EXPECTED["positives_train"])
    for part, expected in EXPECTED["type_a"].items():
        check(f"type A {part} = {expected:,}", int(by_split.loc[part, "addendum_pathology_correlation"]) == expected,
              f"{int(by_split.loc[part, 'addendum_pathology_correlation']):,}")

    group = frame["anchor_year_group"].astype("string")
    start = pd.to_numeric(group.str.slice(0, 4), errors="coerce")
    end = pd.to_numeric(group.str.slice(-4), errors="coerce")
    midpoint_year = (start + end) // 2 + frame["years_from_anchor"].astype("float")
    check("BCR-6: approx_exam_year = window midpoint + years from anchor",
          bool(midpoint_year.eq(frame["approx_exam_year"].astype("float")).where(midpoint_year.notna(), True).all()))
    year = frame["approx_exam_year"].astype("float")
    print(f"  approx_exam_year < 2008: {shown(int((year < 2008).sum()))}; > 2019: {shown(int((year > 2019).sum()))}"
          " (full data; for reference, the v1.1.5 start-year rule gave 30,096 and 12,912 on the training split, G4)")

    print("\nOutcome counts and prevalence by split (cells < 10 suppressed):")
    size = frame.groupby("split").size()
    table = by_split.copy()
    for col in OUTCOMES:
        # a percentage of a hidden cell would reveal it, so hide both
        table[f"{col}_%"] = (100 * by_split[col] / size).round(2).where(by_split[col] >= MIN_CELL, float("nan"))
    counts = table[OUTCOMES].apply(lambda col: col.map(lambda n: shown(int(n))))
    print(pd.concat([counts, table[[f"{c}_%" for c in OUTCOMES]]], axis=1).to_string())
    print(f"\n{'ALL CHECKS PASSED' if all(results) else 'SOME CHECKS FAILED'}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
