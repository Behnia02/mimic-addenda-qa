"""Provenance and the results writer (protocol section 7).

A results JSON is written only by a full run from a clean working tree (changes under notebooks/ and results/ are
ignored) whose data tag is an ancestor of HEAD and whose local data check passes. Debug runs never write. Every JSON
carries provenance, settings, data versions and the fold hash. Writes are atomic; existing files are only replaced
with ``overwrite=True``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


class RefusedToWrite(RuntimeError):
    pass


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True).stdout.strip()


def changed_outside(porcelain: str, allowed=("notebooks/", "results/")) -> list:
    """Paths of ``git status --porcelain`` lines outside the allowed folders. The status is parsed unstripped: each line
    is "XY path", and stripping the whole output would eat the leading blank of an unstaged first line (" M path")."""
    return [line[3:] for line in porcelain.splitlines() if line.strip() and not line[3:].startswith(allowed)]


def provenance(repo: Path, data_tag: str, protocol_version: str, script: str, script_version: str,
               run_local_check: bool = True) -> dict:
    tag_is_ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", data_tag, "HEAD"], cwd=repo).returncode == 0
    status = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True).stdout
    dirty = changed_outside(status)
    check = (subprocess.run([sys.executable, "tools/check_local_data.py"], cwd=repo, capture_output=True, text=True).returncode
             if run_local_check else None)
    return {
        "script": script, "script_version": script_version, "protocol_version": protocol_version,
        "data_tag": data_tag, "data_tag_is_ancestor": tag_is_ancestor,
        "code_commit": git(repo, "rev-parse", "HEAD"), "branch": git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        "clean_tree": not dirty, "files_changed_outside_notebooks_results": len(dirty),
        "check_local_data_returncode": check,
        "run_started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
    }


def assert_full_run_allowed(prov: dict) -> None:
    problems = []
    if not prov["data_tag_is_ancestor"]:
        problems.append(f"{prov['data_tag']} is not an ancestor of HEAD")
    if not prov["clean_tree"]:
        problems.append("working tree has uncommitted changes outside notebooks/ and results/")
    if prov["check_local_data_returncode"] not in (0, None):
        problems.append("tools/check_local_data.py reports a problem")
    if problems:
        raise RefusedToWrite("full run refused: " + "; ".join(problems))


def to_jsonable(obj):
    return obj.item() if hasattr(obj, "item") else str(obj)


def write_results(path: Path, payload: dict, *, prov: dict, settings: dict, data_versions: dict, fold_hash: str,
                  debug: bool, overwrite: bool, log=print) -> Path | None:
    """Write a results JSON atomically; refuses debug runs, a refused provenance, or an existing file."""
    if debug:
        log(f"debug run: {path.name} not written")
        return None
    assert_full_run_allowed(prov)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use --overwrite after checking it.")
    content = {"provenance": prov, "settings": settings, "data_versions": data_versions,
               "fold_assignment_sha256": fold_hash, **payload}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        partial.write_text(json.dumps(content, indent=2, default=to_jsonable) + "\n", encoding="utf-8")
        json.loads(partial.read_text(encoding="utf-8"))
        partial.replace(path)
    finally:
        if partial.exists():
            partial.unlink()
    log(f"written: {path.name}")
    return path


def compare_with_existing(path: Path, table) -> list:
    """Rows (model, outcome, capacity) whose recall, precision or AUPRC differ from an existing results file."""
    if not path.is_file():
        return []
    import pandas as pd

    old = pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))["summary"])
    merged = old.merge(table, on=["model", "outcome", "capacity_%"], suffixes=("_old", "_new"))
    differ = []
    for _, r in merged.iterrows():
        for col in ("recall_%", "precision_%", "mean_AUPRC"):
            if r[f"{col}_old"] != r[f"{col}_new"]:
                differ.append(f"{r['model']} | {r['outcome']} | {r['capacity_%']} % | {col}: {r[f'{col}_old']} -> {r[f'{col}_new']}")
    missing = len(old) - len(merged)
    if missing:
        differ.append(f"{missing} rows of the existing file have no counterpart in the new table")
    return differ
