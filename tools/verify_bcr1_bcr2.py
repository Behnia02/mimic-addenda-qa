#!/usr/bin/env python3
"""Local closing check for BCR-1 / BCR-2 after rebuilding with v1.1.5.

Reads the local dataset.parquet and subject_split.parquet (never leaves the machine) and
prints AGGREGATE results only: PASS/FAIL per check and counts with cells < 10 suppressed.
The printed output is safe to paste into the PR or to share with the team.

SUPERSEDED by tools/verify_bcr3.py. This tool is only valid for data built with v1.1.5 (it expects 52 columns); it is
kept for the record and fails on the current build (54 columns).

Usage:  python tools/verify_bcr1_bcr2.py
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
OBSOLETE = ["inline_addendum_section", "addendum_mention",
            "possible_inline_addendum", "addendum_header_at_start"]
EXPECTED = {"rows": 2_295_635, "positives": 25_600, "columns": 52, "train_unknown": 89_268}


def shown(n: int) -> str:
    return str(n) if n >= MIN_CELL or n == 0 else f"<{MIN_CELL}"


def main() -> int:
    processed = Path(load_config().processed)
    dataset, split_file = processed / "dataset.parquet", processed / "subject_split.parquet"
    names = pq.ParquetFile(dataset).schema_arrow.names
    frame = pd.read_parquet(dataset, columns=["subject_id", "has_addendum", "language", "language_group"])
    split = pd.read_parquet(split_file, columns=["subject_id", "split"])
    frame = frame.merge(split, on="subject_id", how="left", validate="many_to_one")

    raw = frame["language"].astype("string").str.strip().str.upper()
    group = frame["language_group"].astype("string")
    train = frame["split"].eq("train")
    results = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    check("row count", len(frame) == EXPECTED["rows"], f"{len(frame):,}")
    check("positives", int(frame["has_addendum"].sum()) == EXPECTED["positives"], f"{int(frame['has_addendum'].sum()):,}")
    check("52 columns", len(names) == EXPECTED["columns"] == len(set(names)), str(len(names)))
    check("obsolete inline-addendum columns absent", not set(OBSOLETE) & set(names))
    check("every report assigned to a split", bool(frame["split"].notna().all()))
    check('raw "?" -> unknown for every linked stay', bool((group[raw.eq("?")] == "unknown").all()))
    check("unknown only comes from raw ?", bool(raw[group.eq("unknown")].eq("?").all()))
    check("non_english empty", int(group.eq("non_english").sum()) == 0, shown(int(group.eq("non_english").sum())))
    check("train unknown equals former non_english count",
          int((train & group.eq("unknown")).sum()) == EXPECTED["train_unknown"],
          f"{int((train & group.eq('unknown')).sum()):,}")
    check("categories valid", set(group.dropna().unique()) <= {"english", "non_english", "unknown", "missing", "no_admission"})

    print("\nlanguage_group counts by split (cells < 10 suppressed):")
    table = frame.assign(language_group=group).groupby(["split", "language_group"]).size().unstack(fill_value=0)
    print(table.apply(lambda col: col.map(shown)).to_string())
    print(f"\n{'ALL CHECKS PASSED' if all(results) else 'SOME CHECKS FAILED'}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())