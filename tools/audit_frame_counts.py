#!/usr/bin/env python3
"""Local frame count for the manual audit of the type-A rule (decision record C7, section 8.1): aggregates only.

Runs on your machine. It builds the frame of the audit (the training addenda), assigns the strata of C7 section
8.1 and prints how many addenda and how many patients each stratum and period offers, whether the planned sample
fits, and the checks against the numbers of the C7 record. It is run BEFORE the draw, as the record says.

- Training split only. Validation and test are never read.
- The text of the addenda is read once, chunk by chunk in memory, only to find the 25 addenda that contain
  "discordan..." and are not matched by the frozen rule (the census stratum). Only their note ids are kept, in the
  local file <processed>/audit/census_ids.parquet (never in the repository). Run again with --refresh-census to
  read them again.
- Printed numbers follow the small-cell rule: a count of 1 to 9 is never shown; when a cell of a row is hidden, only
  the total of that row is shown, so that the hidden cell cannot be calculated.

Usage:  python tools/audit_frame_counts.py            (a few minutes the first time: it re-reads the links)
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from addenda.audit_frame import (  # noqa: E402
    CENSUS, PERIODS, STRATA, TARGETS, assign_strata, frame_counts, plan_allocation,
)
from addenda.config import load_config  # noqa: E402
from addenda.small_cells import is_small, suppress  # noqa: E402

DISCORDAN_RE = re.compile(r"\bdiscordan", re.IGNORECASE)
CHUNK_SIZE = 200_000
AUDIT_DIRNAME = "audit"
CENSUS_FILE = "census_ids.parquet"
DATASET_COLUMNS = ["note_id", "subject_id", "has_addendum", "addendum_pathology_correlation",
                   "main_exam_name", "approx_exam_year"]
EXPECTED = {"train_addenda": 17_887, "flagged": 3_695, "unflagged": 14_192, "census": 25}   # C7 sections 5.1 and 8.1


def audit_dir(processed: Path) -> Path:
    return Path(processed) / AUDIT_DIRNAME


def load_train_frame(processed: Path) -> pd.DataFrame:
    """The training addenda: one row per training report with an addendum (columns of ``FRAME_COLUMNS``)."""
    processed = Path(processed)
    data = pd.read_parquet(processed / "dataset.parquet", columns=DATASET_COLUMNS)
    split = pd.read_parquet(processed / "subject_split.parquet", columns=["subject_id", "split"])
    data["subject_id"] = data["subject_id"].astype("string")
    split["subject_id"] = split["subject_id"].astype("string")
    data = data.merge(split, on="subject_id", how="left", validate="many_to_one")
    if data["split"].isna().any():
        raise RuntimeError("some reports have no split; run the audit and split step first.")
    train = data.loc[data["split"].eq("train") & data["has_addendum"].eq(1)].copy()
    train = train.rename(columns={"addendum_pathology_correlation": "type_a"})
    train["type_a"] = train["type_a"].astype(int)
    train["approx_exam_year"] = train["approx_exam_year"].astype("float")
    train["note_id"] = train["note_id"].astype(str)
    train["subject_id"] = train["subject_id"].astype(str)
    return train[["note_id", "subject_id", "type_a", "main_exam_name", "approx_exam_year"]].reset_index(drop=True)


def load_build_module():
    """Import scripts/01_build_dataset.py without running the build (main is guarded)."""
    path = REPO_ROOT / "scripts" / "01_build_dataset.py"
    spec = importlib.util.spec_from_file_location("build_dataset_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_links(build) -> pd.DataFrame:
    """Validated links (parent_id, addendum_id), with the same code as the build."""
    print("Reading links (same code as the build) ...")
    pairs, _exam, _stats = build.read_detail()
    valid, _link_stats, _reasons = build.validate_links(pairs)
    return valid


def stream_addenda(build, addendum_ids: set, handle) -> None:
    """Call ``handle(chunk)`` for every chunk of AR notes whose id is in ``addendum_ids`` (columns note_id, text)."""
    reader = pd.read_csv(build.RADIOLOGY, usecols=["note_id", "note_type", "text"], dtype="string",
                         chunksize=CHUNK_SIZE)
    for number, chunk in enumerate(reader, start=1):
        chunk = chunk.loc[chunk["note_type"].eq("AR") & chunk["note_id"].isin(addendum_ids)]
        if not chunk.empty:
            handle(chunk[["note_id", "text"]])
        if number % 5 == 0:
            print(f"  {number * CHUNK_SIZE:,} rows read ...")


def find_census(build, frame: pd.DataFrame) -> list[str]:
    """Parent note ids of the training addenda that contain 'discordan...' and are not matched by the frozen rule."""
    valid = read_links(build)
    to_parent = dict(zip(valid["addendum_id"], valid["parent_id"]))
    mine = set(frame.loc[frame["type_a"].eq(0), "note_id"])
    wanted = {a for a, p in to_parent.items() if p in mine}
    found: list[str] = []

    def handle(chunk: pd.DataFrame) -> None:
        hit = chunk["text"].map(lambda t: isinstance(t, str) and bool(DISCORDAN_RE.search(t)))
        found.extend(to_parent[a] for a in chunk.loc[hit, "note_id"])   # only ids are kept, never the text

    stream_addenda(build, wanted, handle)
    return sorted(set(found))


def load_census(processed: Path) -> list[str] | None:
    path = audit_dir(processed) / CENSUS_FILE
    return list(pd.read_parquet(path)["note_id"].astype(str)) if path.is_file() else None


def save_census(processed: Path, ids: list[str]) -> None:
    folder = audit_dir(processed)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"note_id": ids}).to_parquet(folder / CENSUS_FILE, index=False)


def row_display(values: dict) -> dict:
    """Numbers of one row for printing: all cells if none is small, otherwise only the total of the row."""
    total = int(sum(values.values()))
    if any(is_small(v) for v in values.values()):
        return {"total": suppress(total), **{k: "hidden" for k in values}}
    return {"total": suppress(total), **{k: suppress(v) for k, v in values.items()}}


def table_text(table: pd.DataFrame) -> str:
    rows = []
    for stratum, row in table.iterrows():
        shown = row_display({c: int(v) for c, v in row.items()})
        rows.append({"stratum": stratum, **shown})
    return pd.DataFrame(rows).set_index("stratum").to_string()


def plan_text(plan: dict, available: dict) -> str:
    """One line per stratum. A reallocation between the periods would reveal the size of a small cell, so it is not detailed."""
    lines = []
    for stratum in STRATA:
        half = TARGETS[stratum] // 2
        if all(plan[(stratum, p)] == half for p in PERIODS):
            detail = "   ".join(f"{p}: {half}" for p in PERIODS)
        else:
            total = sum(plan[(stratum, p)] for p in PERIODS)
            detail = f"the periods are reallocated (a cell offers fewer than {half}); {suppress(total)} in all"
        lines.append(f"  {stratum:<18} target {TARGETS[stratum]:>3}   {detail}")
    return "\n".join(lines)


def run_checks(frame: pd.DataFrame, staged: pd.DataFrame, census: list[str], short: list[str]) -> list[tuple[str, bool, str]]:
    flagged = int(frame["type_a"].sum())
    out = [
        ("train addenda = 17,887", len(frame) == EXPECTED["train_addenda"], ""),
        ("flagged by the rule = 3,695 (C7 section 5.1)", flagged == EXPECTED["flagged"], ""),
        ("unflagged = 14,192", len(frame) - flagged == EXPECTED["unflagged"], ""),
        ("census = 25 (C7 section 5.1)", len(census) == EXPECTED["census"], ""),
        ("every census addendum is unflagged", bool(staged.loc[staged["stratum"].eq(CENSUS), "type_a"].eq(0).all()), ""),
        ("strata cover the frame once", int(staged["stratum"].isin([*STRATA, CENSUS]).sum()) == len(frame), ""),
        ("no addendum without an exam period", int(staged["period"].eq("unknown").sum()) == 0,
         "reports without approx_exam_year cannot be placed in early or late"),
        ("every stratum reaches its target", not short, ", ".join(short)),
    ]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--refresh-census", action="store_true", help="read the addendum texts again to find the census")
    args = parser.parse_args()
    cfg = load_config()
    processed = Path(cfg.processed)

    frame = load_train_frame(processed)
    census = None if args.refresh_census else load_census(processed)
    if census is None:
        build = load_build_module()
        build.set_large_csv_limit()
        census = find_census(build, frame)
        save_census(processed, census)
        print(f"census ids saved to {audit_dir(processed) / CENSUS_FILE} (local file, ids only)")
    staged = assign_strata(frame, census)

    counts = frame_counts(staged)
    available = {(s, p): int(counts["patients"].loc[s, p]) for s in STRATA for p in PERIODS}
    allocation = plan_allocation(available)

    print("\nAddenda per stratum and period (training split; a row with a hidden cell shows only its total):")
    print(table_text(counts["items"]))
    print("\nDistinct patients per stratum and period (at most one item per patient is drawn):")
    print(table_text(counts["patients"]))
    print("\nPlanned sample (C7 section 8.1; half per period, shortfall moved to the other period):")
    print(plan_text(allocation["plan"], available))
    print(f"\nAudit frame version and seed are fixed in addenda.audit_frame; census size: {suppress(len(census))}")

    print("\nChecks:")
    results = run_checks(frame, staged, census, allocation["short"])
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    good = all(ok for _n, ok, _d in results)
    print(f"\n{'ALL CHECKS PASSED' if good else 'SOME CHECKS FAILED'}")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
