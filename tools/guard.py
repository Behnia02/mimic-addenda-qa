#!/usr/bin/env python3
"""Pre-commit guard: block anything that could leak MIMIC data into git.

Checks the STAGED version of each file (what would actually be committed):

  1. Data / model files      -> blocked by extension (aggregate CSVs in results/tables/ allowed)
  2. Large files              -> blocked above MAX_BYTES
  3. Notebooks                -> must have NO outputs (nbstripout filter must be active)
  4. Report-like text         -> radiology section headers, MIMIC de-id placeholders ("___")
  5. MIMIC note IDs           -> e.g. 12345678-RR-12 (strict default until the advisor OKs IDs)
  6. Long free text in results/ tables & JSON (> MAX_CELL_CHARS)

False positive? Add `guard:allow` on that line (or in that notebook cell) and
mention why in the commit message. Stdlib only; runs on Windows/macOS/Linux.
"""
from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import sys
from pathlib import PurePosixPath

MAX_BYTES = 1_000_000
MAX_CELL_CHARS = 200
ALLOW_TOKEN = "guard:allow"
# JSON keys whose long string values are code, not text: regex patterns in the settings of a run
# (protocol 6y A, S12 masks the Reiner triggers with a 1,036-character pattern)
LONG_STRING_KEYS = {"s12_mask_pattern"}

BLOCKED_EXTENSIONS = {
    ".csv", ".tsv", ".gz", ".zip", ".parquet", ".feather", ".arrow",
    ".pkl", ".pickle", ".joblib", ".h5", ".hdf5", ".npy", ".npz",
    ".db", ".sqlite", ".duckdb", ".xlsx", ".xls",
    ".pt", ".pth", ".bin", ".safetensors", ".onnx", ".ckpt",
}
# (directory prefix, extension) pairs that are allowed despite the list above
ALLOWED_EXCEPTIONS = {("results/tables/", ".csv")}

TEXT_EXTENSIONS = {
    ".py", ".ipynb", ".md", ".txt", ".csv", ".tsv", ".json", ".yaml", ".yml",
    ".toml", ".cfg", ".ini", ".tex", ".bib", ".html", ".log", ".r", ".sql",
}

# Radiology report section headers, e.g. "FINDINGS:" / "IMPRESSION :"
REPORT_HEADER_RE = re.compile(
    r"\b(FINDINGS|IMPRESSION|INDICATION|COMPARISON|TECHNIQUE|EXAMINATION|"
    r"CLINICAL HISTORY|HISTORY|RECOMMENDATION\(S\)|ADDENDUM)\s*:",
)
# MIMIC de-identification placeholder inside prose, e.g. "Dr. ___ was", "on ___."
DEID_RE = re.compile(r"[A-Za-z.,:]\s+___(?=[\s.,;:)])")
# MIMIC-IV-Note note_id, e.g. 10000032-RR-14
NOTE_ID_RE = re.compile(r"\b\d{8}-(?:RR|AR|DS)-\d{1,4}\b")


def staged_bytes(path: str) -> bytes | None:
    """Return the staged (index) content of a file, or None if unavailable."""
    try:
        return subprocess.run(
            ["git", "show", f":{path}"], capture_output=True, check=True
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        try:
            with open(path, "rb") as fh:
                return fh.read()
        except OSError:
            return None


def scan_text(text: str, where: str) -> list[str]:
    problems = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if ALLOW_TOKEN in line:
            continue
        if m := REPORT_HEADER_RE.search(line):
            problems.append(f"{where}:{lineno}: looks like report text ('{m.group(0)}')")
        if DEID_RE.search(line):
            problems.append(f"{where}:{lineno}: contains a MIMIC de-id placeholder '___' in prose")
        if m := NOTE_ID_RE.search(line):
            problems.append(f"{where}:{lineno}: contains a MIMIC note_id ('{m.group(0)}')")
    return problems


def check_notebook(path: str, raw: bytes) -> list[str]:
    try:
        nb = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return [f"{path}: could not parse notebook JSON"]
    problems = []
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("outputs") or cell.get("execution_count") is not None:
            problems.append(
                f"{path}: cell {i} has outputs in the STAGED version. The nbstripout "
                "filter is not active in this clone -> run `python tools/setup_dev.py`, "
                "then `git add` the notebook again."
            )
            break
    for i, cell in enumerate(nb.get("cells", [])):
        source = "".join(cell.get("source", []))
        if ALLOW_TOKEN in source:
            continue
        problems += scan_text(source, f"{path} [cell {i}]")
    return problems


def check_results_table(path: str, text: str) -> list[str]:
    problems = []
    if path.endswith(".csv"):
        for r, row in enumerate(csv.reader(io.StringIO(text)), 1):
            for cell in row:
                if len(cell) > MAX_CELL_CHARS and ALLOW_TOKEN not in cell:
                    problems.append(f"{path}: row {r} has a {len(cell)}-char cell (free text?)")
                    return problems
    elif path.endswith(".json"):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return problems
        stack = [(None, obj)]
        while stack:
            key, cur = stack.pop()
            if isinstance(cur, dict):
                stack += list(cur.items())
            elif isinstance(cur, list):
                stack += [(key, v) for v in cur]
            elif isinstance(cur, str) and len(cur) > MAX_CELL_CHARS and key not in LONG_STRING_KEYS:
                problems.append(f"{path}: contains a {len(cur)}-char string (free text?)")
                break
    return problems


def check_file(path: str) -> list[str]:
    path = path.replace("\\", "/")
    suffix = PurePosixPath(path).suffix.lower()
    if path.endswith(".csv.gz"):
        suffix = ".gz"

    if suffix in BLOCKED_EXTENSIONS and not any(
        path.startswith(prefix) and suffix == ext for prefix, ext in ALLOWED_EXCEPTIONS
    ):
        return [f"{path}: '{suffix}' files are blocked (possible data/model file)"]

    raw = staged_bytes(path)
    if raw is None:
        return []
    if len(raw) > MAX_BYTES:
        return [f"{path}: {len(raw) / 1e6:.1f} MB exceeds {MAX_BYTES / 1e6:.0f} MB limit"]

    if suffix == ".ipynb":
        return check_notebook(path, raw)
    if suffix not in TEXT_EXTENSIONS:
        return []

    text = raw.decode("utf-8", errors="replace")
    problems = scan_text(text, path)
    if path.startswith("results/"):
        problems += check_results_table(path, text)
    return problems


def main(argv: list[str]) -> int:
    # Never scan the guard itself or its tests (they contain the patterns by design)
    skip = {"tools/guard.py", "tests/test_guard.py"}
    problems = []
    for path in argv:
        if path.replace("\\", "/") not in skip:
            problems += check_file(path)
    if problems:
        print("\nMIMIC leak guard blocked this commit:\n")
        for p in problems:
            print(f"  - {p}")
        print(
            "\nNothing was committed. Fix the files above, or if it is a genuine false"
            f"\npositive, add '{ALLOW_TOKEN}' on that line and explain why in the commit.\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
