#!/usr/bin/env python3
"""Local check for decision record C7 (type-A rule): aggregate counts only.

Runs on your machine against the raw MIMIC files (paths from config.yaml). It reads the
addendum (AR) text of the validated links, applies the FROZEN type-A rule of C7 section 5.1
and a measurement of the known gap (addenda that contain "discordan..." but are NOT
matched by the frozen rule), and prints counts per split with cells < 10 suppressed.

- The addendum text is only held in memory chunk by chunk, to derive integer flags.
  It is never printed, written to disk or logged.
- The gap is measured on the TRAIN split only. Validation and test counts of a candidate
  rule revision are deliberately not shown (rule choices are made on train, C7 section 5.1).
- The frozen-rule counts are shown for all splits, because they are an acceptance check
  (C7 section 7), not a tuning input.

Usage:  python tools/c7_rule_counts.py        (a few minutes: it re-reads the links)
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from addenda.config import load_config  # noqa: E402
from addenda.outcomes import PATHOLOGY_CORRELATION_RE, pathology_correlation  # noqa: E402

MIN_CELL = 10
DISCORDAN_RE = re.compile(r"\bdiscordan", re.IGNORECASE)
CHUNK_SIZE = 200_000
EXPECTED_TRAIN_TYPE_A = 3_695   # C7 section 5.1 (rule fixed on train)
EXPECTED_TRAIN_ADDENDA = 17_887


def shown(n: int) -> str:
    return str(n) if n >= MIN_CELL or n == 0 else f"<{MIN_CELL}"


def load_build_module():
    """Import scripts/01_build_dataset.py without running the build (main is guarded)."""
    path = REPO_ROOT / "scripts" / "01_build_dataset.py"
    spec = importlib.util.spec_from_file_location("build_dataset_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def flag_chunk(texts: pd.Series) -> pd.DataFrame:
    """Integer flags only; the text is not returned."""
    frozen = pathology_correlation(texts)
    discordan = pd.Series(
        [1 if isinstance(t, str) and DISCORDAN_RE.search(t) else 0 for t in texts],
        index=texts.index, dtype="int8")
    return pd.DataFrame({
        "type_a": frozen,
        "gap": ((discordan == 1) & (frozen == 0)).astype("int8"),
    })


def main() -> int:
    cfg = load_config()
    build = load_build_module()
    build.set_large_csv_limit()
    print("Reading links (same code as the build) ...")
    pairs, _exam, _stats = build.read_detail()
    valid, _link_stats, _reasons = build.validate_links(pairs)

    split = pd.read_parquet(Path(cfg.processed) / "subject_split.parquet", columns=["subject_id", "split"])
    addendum_ids = set(valid["addendum_id"])

    parts = []
    reader = pd.read_csv(build.RADIOLOGY, usecols=["note_id", "subject_id", "note_type", "text"],
                         dtype="string", chunksize=CHUNK_SIZE)
    for number, chunk in enumerate(reader, start=1):
        chunk = chunk.loc[chunk["note_type"].eq("AR") & chunk["note_id"].isin(addendum_ids)]
        if chunk.empty:
            continue
        flags = flag_chunk(chunk["text"])
        parts.append(pd.concat([chunk[["subject_id"]], flags], axis=1))  # text is dropped here
        if number % 5 == 0:
            print(f"  {number * CHUNK_SIZE:,} rows read ...")

    frame = pd.concat(parts, ignore_index=True)
    frame["subject_id"] = frame["subject_id"].astype("string")
    split["subject_id"] = split["subject_id"].astype("string")
    frame = frame.merge(split, on="subject_id", how="left", validate="many_to_one")
    unassigned = int(frame["split"].isna().sum())

    table = frame.groupby("split").agg(
        addenda_found=("type_a", "size"), type_a=("type_a", "sum"), gap=("gap", "sum"))
    table["type_a_share_%"] = (100 * table["type_a"] / table["addenda_found"]).round(2)
    out = table[["addenda_found", "type_a", "type_a_share_%"]].copy()
    for col in ["addenda_found", "type_a"]:
        out[col] = out[col].map(lambda n: shown(int(n)))
    print("\nFrozen type-A rule, all splits (cells < 10 suppressed):")
    print(out.to_string())
    print(f"all splits: addenda {shown(int(table['addenda_found'].sum()))}, "
          f"type A {shown(int(table['type_a'].sum()))}")

    train = table.loc["train"] if "train" in table.index else None
    print("\nKnown gap, TRAIN only (addenda with 'discordan...' not matched by the frozen rule):")
    if train is not None:
        gap = int(train["gap"])
        print(f"  gap = {shown(gap)}; frozen type A + gap would be "
              f"{shown(int(train['type_a']) + gap)} (+{100 * gap / max(int(train['type_a']), 1):.2f}% of type A)")

    print("\nChecks:")
    ok = []

    def check(name, cond, detail=""):
        ok.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    check("every validated addendum found as AR text", len(frame) == len(valid), f"{len(frame):,} of {len(valid):,}")
    check("every addendum belongs to a split", unassigned == 0, f"unassigned {unassigned}")
    if train is not None:
        check("train addenda = 17,887", int(train["addenda_found"]) == EXPECTED_TRAIN_ADDENDA,
              f"{int(train['addenda_found']):,}")
        check("train type A = 3,695 (C7 section 5.1)", int(train["type_a"]) == EXPECTED_TRAIN_TYPE_A,
              f"{int(train['type_a']):,}")
    print(f"\n{'ALL CHECKS PASSED' if all(ok) else 'SOME CHECKS FAILED'}")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())