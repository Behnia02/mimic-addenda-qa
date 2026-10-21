#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from addenda.fairness_groups import FAIRNESS_GROUPS_VERSION  # noqa: E402
from addenda.features import FEATURES_VERSION  # noqa: E402
from addenda.outcomes import C3_OUTCOME_VERSION, OUTCOMES_VERSION  # noqa: E402
from addenda.relative_length import RELATIVE_LENGTH_VERSION  # noqa: E402
from addenda.sections import SECTIONS_VERSION  # noqa: E402
from addenda.text import RULES_VERSION  # noqa: E402
from addenda.text_features import TEXT_FEATURES_VERSION  # noqa: E402

DATA_TAG = "data-v1.0"
OK, OUTDATED, MISSING = "OK", "OUTDATED", "MISSING"

STEPS = {
    "01": ("build", ["python scripts/01_build_dataset.py"], []),
    "02": ("audit and split", ["python scripts/02_audit_and_split.py"], ["01"]),
    "03R1": ("cleaned text R1", ['$env:CLEAN_RULE="R1"; $env:CLEAN_OVERWRITE="1"; python scripts/03_clean_text.py'], ["01"]),
    "03R2": ("cleaned text R2", ['$env:CLEAN_RULE="R2"; $env:CLEAN_OVERWRITE="1"; python scripts/03_clean_text.py'], ["01"]),
    "04": ("cleaning QA", ["python scripts/04_clean_qa.py --overwrite"], ["02", "03R1", "03R2"]),
    "08R1": ("text features R1", ["python scripts/08_text_features.py --workers 4 --overwrite"], ["02", "03R1"]),
    "08R2": ("text features R2", ["python scripts/08_text_features.py --text-rule R2 --workers 4 --overwrite"], ["02", "03R2"]),
    "08cmp": ("R1 vs R2 comparison", ["python scripts/08_text_features.py --compare --overwrite"], ["08R1", "08R2"]),
    "09": ("time features", ["python scripts/09_time_features.py --overwrite"], ["02"]),
    "10R1": ("c3 outcome R1", ["python scripts/10_c3_outcome.py --overwrite"], ["02", "03R1", "08R1"]),
    "10R2": ("c3 outcome R2", ["python scripts/10_c3_outcome.py --text-rule R2 --overwrite"], ["02", "03R2", "08R2"]),
    "06g": ("fairness groups", ["python scripts/06_privacy_fairness_checks.py --groups-only --overwrite"], ["01"]),
}


@dataclass
class Result:
    step: str
    item: str
    status: str
    detail: str


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def distinct(path: Path, column: str) -> list:
    table = pq.read_table(path, columns=[column])
    return sorted(str(v) for v in pc.unique(table.column(column)).to_pylist())


def rows(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def columns(path: Path) -> list:
    return pq.ParquetFile(path).schema_arrow.names


def check_versions(path: Path, expected: dict) -> list:
    present = set(columns(path))
    problems = []
    for column, value in expected.items():
        if column not in present:
            problems.append(f"column {column} missing")
            continue
        found = distinct(path, column)
        if found != [str(value)]:
            problems.append(f"{column} = {', '.join(found)} (expected {value})")
    return problems


def check_build(processed: Path, repo_results: Path) -> tuple[list, int | None]:
    out = []
    dataset = processed / "dataset.parquet"
    local = read_json(processed / "build_summary.json")
    repo = read_json(repo_results / "build_summary.json")
    if not dataset.is_file() or local is None:
        out.append(Result("01", "dataset.parquet", MISSING, "dataset.parquet or build_summary.json not found"))
        return out, None
    problems = []
    if repo is not None and local.get("script_version") != repo.get("script_version"):
        problems.append(f"build {local.get('script_version')} (expected {repo.get('script_version')})")
    n = rows(dataset)
    if n != local.get("dataset", {}).get("eligible_rows"):
        problems.append(f"{n:,} rows but the local build summary says {local.get('dataset', {}).get('eligible_rows')}")
    if repo is not None and n != repo.get("dataset", {}).get("eligible_rows"):
        problems.append(f"{n:,} rows (expected {repo.get('dataset', {}).get('eligible_rows'):,})")
    roles = (repo or {}).get("column_roles")
    if isinstance(roles, dict):
        wanted = {c for names in roles.values() for c in names}
        have = set(columns(dataset))
        if wanted != have:
            problems.append(f"columns differ from the committed build ({len(have)} vs {len(wanted)})")
    out.append(Result("01", "dataset.parquet", OUTDATED if problems else OK,
                      "; ".join(problems) or f"build {local.get('script_version')}, {n:,} rows"))
    return out, n


def check_split(processed: Path, repo_results: Path) -> list:
    manifest = processed / "subject_split.parquet"
    local = read_json(processed / "split_summary.json")
    repo = read_json(repo_results / "split_summary.json")
    if not manifest.is_file() or local is None:
        return [Result("02", "subject_split.parquet", MISSING, "subject_split.parquet or split_summary.json not found")]
    problems = []
    if local.get("status") != "passed":
        problems.append(f"split summary status {local.get('status')}")
    if repo is not None:
        if local.get("script_version") != repo.get("script_version"):
            problems.append(f"split {local.get('script_version')} (expected {repo.get('script_version')})")
        for name in ("train", "validation", "test"):
            a = local.get("partitions", {}).get(name, {}).get("reports")
            b = repo.get("partitions", {}).get(name, {}).get("reports")
            if a != b:
                problems.append(f"{name} {a} reports (expected {b})")
    if rows(manifest) != local.get("overall", {}).get("manifest_subjects"):
        problems.append("manifest size differs from the split summary")
    return [Result("02", "subject_split.parquet", OUTDATED if problems else OK,
                   "; ".join(problems) or f"split {local.get('script_version')}")]


def check_parquet(step: str, path: Path, expected: dict, n_dataset: int | None) -> Result:
    if not path.is_file():
        return Result(step, path.name, MISSING, "not found")
    problems = check_versions(path, expected)
    if n_dataset is not None and rows(path) != n_dataset:
        problems.append(f"{rows(path):,} rows (dataset has {n_dataset:,})")
    shown = ", ".join(str(v) for k, v in expected.items() if k.endswith("version"))
    return Result(step, path.name, OUTDATED if problems else OK, "; ".join(problems) or shown)


def check_lookup(processed: Path, rule: str) -> Result:
    step = f"08{rule}"
    path = processed / f"relative_length_lookup_{rule}.json"
    data = read_json(path)
    if data is None:
        return Result(step, path.name, MISSING, "not found")
    if data.get("version") != RELATIVE_LENGTH_VERSION:
        return Result(step, path.name, OUTDATED, f"version {data.get('version')} (expected {RELATIVE_LENGTH_VERSION})")
    return Result(step, path.name, OK, RELATIVE_LENGTH_VERSION)


ORDER_RULES = [
    ("02", "subject_split.parquet", ["dataset.parquet"]),
    ("03R1", "text_clean.parquet", ["dataset.parquet"]),
    ("03R2", "text_clean_R2.parquet", ["dataset.parquet"]),
    ("08R1", "text_features_R1.parquet", ["text_clean.parquet", "subject_split.parquet"]),
    ("08R2", "text_features_R2.parquet", ["text_clean_R2.parquet", "subject_split.parquet"]),
    ("09", "time_features.parquet", ["dataset.parquet", "subject_split.parquet"]),
    ("10R1", "outcome_c3_R1.parquet", ["text_features_R1.parquet", "text_clean.parquet", "subject_split.parquet"]),
    ("10R2", "outcome_c3_R2.parquet", ["text_features_R2.parquet", "text_clean_R2.parquet", "subject_split.parquet"]),
    ("06g", "fairness_groups.parquet", ["dataset.parquet"]),
]


def check_order(processed: Path) -> list:
    out = []
    for step, name, inputs in ORDER_RULES:
        target = processed / name
        if not target.is_file():
            continue
        newer = [i for i in inputs if (processed / i).is_file()
                 and (processed / i).stat().st_mtime > target.stat().st_mtime + 1]
        if newer:
            out.append(Result(step, name, OUTDATED, f"older than its input {', '.join(newer)}"))
    return out


def collect(processed: Path, repo_results: Path) -> list:
    results, n = check_build(processed, repo_results)
    results += check_split(processed, repo_results)
    for rule, name in (("R1", "text_clean.parquet"), ("R2", "text_clean_R2.parquet")):
        results.append(check_parquet(f"03{rule}", processed / name,
                                     {"rules_version": RULES_VERSION, "cleaning_rule": rule}, n))
    for rule in ("R1", "R2"):
        results.append(check_parquet(f"08{rule}", processed / f"text_features_{rule}.parquet", {
            "text_rule": rule, "rules_version": RULES_VERSION, "sections_version": SECTIONS_VERSION,
            "text_features_version": TEXT_FEATURES_VERSION, "relative_length_version": RELATIVE_LENGTH_VERSION,
            "provisional": 0}, n))
        results.append(check_lookup(processed, rule))
    results.append(check_parquet("09", processed / "time_features.parquet", {"features_version": FEATURES_VERSION}, n))
    for rule in ("R1", "R2"):
        results.append(check_parquet(f"10{rule}", processed / f"outcome_c3_{rule}.parquet", {
            "text_rule": rule, "rules_version": RULES_VERSION, "text_features_version": TEXT_FEATURES_VERSION,
            "outcomes_version": OUTCOMES_VERSION, "c3_outcome_version": C3_OUTCOME_VERSION}, n))
    results.append(check_parquet("06g", processed / "fairness_groups.parquet",
                                 {"fairness_groups_version": FAIRNESS_GROUPS_VERSION}, n))
    results += check_order(processed)
    return results


def plan(results: list) -> list:
    failing = {r.step for r in results if r.status != OK}
    if not failing:
        return []
    todo = set(failing)
    changed = True
    while changed:
        changed = False
        for step, (_, _, deps) in STEPS.items():
            if step not in todo and any(d in todo for d in deps):
                todo.add(step)
                changed = True
    if todo & {"03R1", "03R2"}:
        todo.add("04")
    if todo & {"08R1", "08R2"}:
        todo.add("08cmp")
    return [s for s in STEPS if s in todo]


def git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def code_state() -> list:
    lines = []
    head = git("rev-parse", "--short", "HEAD")
    if head is None:
        return ["git not available: code state not checked"]
    branch = git("branch", "--show-current") or "(detached)"
    lines.append(f"branch {branch}, commit {head}")
    status = git("status", "--porcelain", "--untracked-files=no")
    if status is None:
        lines.append("working tree: unknown")
    else:
        lines.append("working tree clean" if status == "" else "working tree has uncommitted changes to tracked files")
    if git("rev-parse", "-q", "--verify", f"refs/tags/{DATA_TAG}") is None:
        lines.append(f"tag {DATA_TAG} not found locally: run git fetch origin --tags")
    elif git("merge-base", "--is-ancestor", DATA_TAG, "HEAD") is None:
        lines.append(f"your checkout does NOT contain {DATA_TAG}: run git pull")
    else:
        lines.append(f"your checkout contains {DATA_TAG}")
    upstream = git("rev-list", "--left-right", "--count", "HEAD...@{u}")
    if upstream:
        ahead, behind = upstream.split()
        lines.append(f"{behind} commits behind and {ahead} ahead of the last fetched remote branch (git fetch first)")
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check whether the local data files match the code and the committed results.")
    parser.add_argument("--processed", type=Path, default=None, help="processed folder (default: config.yaml)")
    args = parser.parse_args(argv)
    if args.processed is None:
        from addenda.config import load_config
        processed = Path(load_config().processed)
    else:
        processed = args.processed
    print("Code")
    for line in code_state():
        print(f"  {line}")
    print(f"\nLocal data in {processed}")
    results = collect(processed, REPO_ROOT / "results")
    for r in results:
        print(f"  {r.status:<9} {r.item:<32} {r.detail}")
    steps = plan(results)
    if not steps:
        print("\nALL LOCAL FILES ARE CURRENT.")
        return 0
    print("\nRe-run in this order (PowerShell, repository root, environment active):")
    for step in steps:
        title, commands, _ = STEPS[step]
        for command in commands:
            print(f"  [{step:<5}] {command}    # {title}")
    if "01" in steps or "02" in steps:
        print("  then copy build_summary.json and split_summary.json from the processed folder to results\\")
    print("Afterwards: git --no-pager diff --stat results/  must show no change, then run this check again.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
