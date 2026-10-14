#!/usr/bin/env python3
"""Local check of F6 (time block) and F7 (previous-report count) on the real dataset.

Reads the local dataset.parquet and subject_split.parquet (they never leave the machine) and prints
AGGREGATE results only: PASS/FAIL per structural check and counts with cells < 10 suppressed.
The rate table is TRAIN only (decide on train); F7 itself is computed on all reports of each patient
(all reports of a patient are in the same split, so the value does not depend on the split).

The EDA reference rates (data-quality log G16, unplanned outcome c1, train) are shown next to the
observed ones for information. Small differences are expected (the EDA used its own cohort and bins).

Usage:  python tools/verify_f6_f7.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from addenda.config import load_config  # noqa: E402
from addenda.features import TIME_BLOCK_NAMES, previous_report_count, time_block  # noqa: E402

MIN_CELL = 10
BINS = [-1, 0, 3, 10, 25, float("inf")]
LABELS = ["0 (first)", "1-3", "4-10", "11-25", ">25"]
EDA_G16_UNPLANNED_PCT = dict(zip(LABELS, [1.10, 1.06, 0.90, 0.78, 0.70]))


def shown(n: int) -> str:
    return str(n) if n >= MIN_CELL or n == 0 else f"<{MIN_CELL}"


def main() -> int:
    processed = Path(load_config().processed)
    frame = pd.read_parquet(processed / "dataset.parquet",
                            columns=["subject_id", "charttime", "exam_hour", "has_addendum", "has_unplanned_addendum"])
    split = pd.read_parquet(processed / "subject_split.parquet", columns=["subject_id", "split"])
    results = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    frame["f7"] = previous_report_count(frame["subject_id"], frame["charttime"])
    frame["f6"] = time_block(frame["exam_hour"])

    check("F7: no missing values", bool(frame["f7"].notna().all()))
    check("F7: never negative", bool((frame["f7"] >= 0).all()))
    check("F7: every patient has a report with 0 previous reports",
          bool((frame.groupby("subject_id")["f7"].min() == 0).all()))
    per_patient = frame.groupby("subject_id").size()
    check("F7: smaller than the number of reports of the patient",
          bool((frame["f7"].astype("int64") < frame["subject_id"].map(per_patient)).all()))
    check("F6: no missing values", bool(frame["f6"].notna().all()))
    check("F6: all four blocks occur", set(frame["f6"].dropna().unique()) == set(TIME_BLOCK_NAMES))

    frame = frame.merge(split, on="subject_id", how="left", validate="many_to_one")
    train = frame.loc[frame["split"].eq("train")].copy()
    train["bin"] = pd.cut(train["f7"].astype("int64"), bins=BINS, labels=LABELS)
    print("\nF7 by number of previous reports (TRAIN; cells < 10 suppressed):")
    rows = []
    for label, part in train.groupby("bin", observed=True):
        n, c1, h = len(part), int(part["has_unplanned_addendum"].sum()), int(part["has_addendum"].sum())
        rate = f"{100 * c1 / n:.2f}" if c1 >= MIN_CELL else "hidden"
        rows.append({"previous reports": label, "reports": shown(n), "share_%": round(100 * n / len(train), 1),
                     "c1 rate_%": rate, "EDA G16_%": EDA_G16_UNPLANNED_PCT[label],
                     "has_addendum rate_%": f"{100 * h / n:.2f}" if h >= MIN_CELL else "hidden"})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nF6 time block (TRAIN, share of reports):")
    print((100 * train["f6"].value_counts(normalize=True)).round(1).to_string())
    print(f"\n{'ALL CHECKS PASSED' if all(results) else 'SOME CHECKS FAILED'}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
