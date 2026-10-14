#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from addenda.text import (
    ADDENDUM_COLON_HEADER_RE,
    ADDENDUM_PARAGRAPH_HEADER_RE,
    EXISTING_ADDENDUM_REFERENCE_RE,
    FUTURE_CONDITIONAL_RE,
    RULES_VERSION,
    find_addendum_cut_position,
    normalize_unicode_whitespace,
)

SCRIPT_VERSION = "0.1.0"
MIN_CELL = 10
SUPPRESSED = f"<{MIN_CELL}"
REPO_ROOT = Path(__file__).resolve().parents[1]
RULES = ("R1", "R2")
ANNOUNCEMENT_WINDOW = 200

ATTENDING_REVIEW_RE = re.compile(r"\battending\s+review\b", re.IGNORECASE)
ADDENDUM_WORD_RE = re.compile(r"\baddendum\b", re.IGNORECASE)
PUNCTUATED_ATTENDING_HEADER_RE = re.compile(
    r"\baddendum\b[ \t]*[(\-–—,/][^\n:]{0,40}attending[^\n:]{0,40}:",
    re.IGNORECASE,
)
LONG_LABEL_HEADER_RE = re.compile(
    r"\baddendum\b[A-Za-z \t]{41,120}:",
    re.IGNORECASE,
)
DECIMAL_BOUNDARY_RE = re.compile(r"\d\.\d")
ABBREVIATION_BEFORE_DOT_RE = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|vs|approx|e\.g|i\.e)$", re.IGNORECASE)

CATEGORIES = (
    "any_attending_review_mention",
    "attending_colon_header_recognised",
    "attending_header_with_punctuation",
    "attending_paragraph_header_without_colon",
    "attending_review_without_addendum_keyword",
    "long_label_header_not_recognised",
    "reference_kept_by_future_word",
    "reference_removed",
    "reference_removal_spans_line_break",
    "reference_removal_splits_decimal_or_abbreviation",
)
CUT_CATEGORIES = (
    "cut",
    "cut_paragraph_header",
    "cut_header_form_announcement",
    "cut_mid_sentence",
)
PUBLISHED = (
    "R1_cut",
    "R1_cut_paragraph_header",
    "R1_cut_header_form_announcement",
    "R1_cut_mid_sentence",
    "R2_cut",
) + CATEGORIES


def suppress(n: int):
    return SUPPRESSED if 0 < n < MIN_CELL else int(n)


def first_sentence(text: str, start: int) -> str:
    window = text[start:start + ANNOUNCEMENT_WINDOW]
    paragraph_end = window.find("\n\n")
    if paragraph_end != -1:
        window = window[:paragraph_end]
    colon = window.find(":")
    body_start = colon + 1 if colon != -1 else 0
    dot = window.find(".", body_start)
    return window if dot == -1 else window[:dot + 1]


def cut_details(text: str, rule: str) -> dict:
    position = find_addendum_cut_position(text, rule=rule)
    if position is None:
        return {}
    colon_positions = {m.start() for m in ADDENDUM_COLON_HEADER_RE.finditer(text)}
    line_start = text.rfind("\n", 0, position) + 1
    prefix = text[line_start:position].strip()
    return {
        "cut": True,
        "cut_paragraph_header": position not in colon_positions,
        "cut_header_form_announcement": bool(
            FUTURE_CONDITIONAL_RE.search(first_sentence(text, position))
        ),
        "cut_mid_sentence": bool(prefix) and not prefix.endswith((".", "!", "?", ":")),
    }


def reference_details(text: str) -> dict:
    flags = {
        "reference_kept_by_future_word": False,
        "reference_removed": False,
        "reference_removal_spans_line_break": False,
        "reference_removal_splits_decimal_or_abbreviation": False,
    }
    for match in EXISTING_ADDENDUM_REFERENCE_RE.finditer(text):
        dot_before = text.rfind(".", 0, match.start())
        start = 0 if dot_before == -1 else dot_before + 1
        dot_after = text.find(".", match.end())
        end = len(text) if dot_after == -1 else dot_after + 1
        sentence = text[start:end]
        if FUTURE_CONDITIONAL_RE.search(sentence):
            flags["reference_kept_by_future_word"] = True
            continue
        flags["reference_removed"] = True
        if "\n" in sentence.strip():
            flags["reference_removal_spans_line_break"] = True
        for dot in (dot_before, dot_after):
            if dot == -1:
                continue
            around = text[max(dot - 1, 0):dot + 2]
            before = text[max(dot - 10, 0):dot]
            if DECIMAL_BOUNDARY_RE.search(around) or ABBREVIATION_BEFORE_DOT_RE.search(before):
                flags["reference_removal_splits_decimal_or_abbreviation"] = True
    return flags


def classify_report(raw_text: str) -> dict:
    text = normalize_unicode_whitespace(raw_text)
    lower = text.lower()
    flags = {name: False for name in CATEGORIES}
    for rule in RULES:
        for name in CUT_CATEGORIES:
            flags[f"{rule}_{name}"] = False

    if "addend" not in lower and "attending" not in lower:
        return flags

    for rule in RULES:
        for name, value in cut_details(text, rule).items():
            flags[f"{rule}_{name}"] = value

    attending_mentions = list(ATTENDING_REVIEW_RE.finditer(text))
    flags["any_attending_review_mention"] = bool(attending_mentions)

    colon_headers = list(ADDENDUM_COLON_HEADER_RE.finditer(text))
    flags["attending_colon_header_recognised"] = any(
        "ATTENDING" in (m.group(1) or "").upper() for m in colon_headers
    )
    flags["attending_header_with_punctuation"] = bool(
        PUNCTUATED_ATTENDING_HEADER_RE.search(text)
    )
    colon_positions = {m.start() for m in colon_headers}
    for m in ADDENDUM_PARAGRAPH_HEADER_RE.finditer(text):
        if m.start(1) in colon_positions:
            continue
        line_end = text.find("\n", m.start(1))
        line = text[m.start(1):line_end if line_end != -1 else len(text)]
        if "ATTENDING" in line.upper():
            flags["attending_paragraph_header_without_colon"] = True
    for m in attending_mentions:
        before = text[max(m.start() - 60, 0):m.start()]
        if not ADDENDUM_WORD_RE.search(before):
            flags["attending_review_without_addendum_keyword"] = True

    flags["long_label_header_not_recognised"] = bool(LONG_LABEL_HEADER_RE.search(text))

    if not flags["R1_cut"]:
        flags.update(reference_details(text))
    return flags


def main() -> None:
    from addenda.config import load_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--split-col", default="split")
    parser.add_argument("--train-value", default="train")
    parser.add_argument("--batch-size", type=int, default=50000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    processed = Path(load_config().processed)
    data_path = processed / "dataset.parquet"
    split_path = processed / "subject_split.parquet"
    out_path = REPO_ROOT / "results" / "c1_evidence_counts.json"
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"ERROR: {out_path} already exists. Use --overwrite after checking it.")

    split = pq.read_table(split_path, columns=["subject_id", args.split_col]).to_pandas()
    split["subject_id"] = split["subject_id"].astype(str)
    train_subjects = set(split.loc[split[args.split_col] == args.train_value, "subject_id"])
    if not train_subjects:
        raise SystemExit("ERROR: no training subjects found.")

    counts = {name: 0 for name in PUBLISHED}
    n_train = 0
    rows_seen = 0

    source = pq.ParquetFile(data_path)
    for batch in source.iter_batches(
        batch_size=args.batch_size,
        columns=["subject_id", "text"],
    ):
        frame = batch.to_pandas()
        rows_seen += len(frame)
        frame = frame[frame["subject_id"].astype(str).isin(train_subjects)]
        for text in frame["text"]:
            n_train += 1
            flags = classify_report(text)
            for name in PUBLISHED:
                if flags[name]:
                    counts[name] += 1
        print(f"  {rows_seen:,} rows read ...", flush=True)

    result = {
        "script_version": SCRIPT_VERSION,
        "rules_version": RULES_VERSION,
        "scope": (
            "training split only; reports counted once per category; totals only, "
            "no split by outcome; reference categories only for reports without an R1 cut"
        ),
        "n_train": n_train,
        "counts": {name: suppress(counts[name]) for name in PUBLISHED},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    print(f"Wrote {out_path}. Aggregates only, cells below {MIN_CELL} shown as {SUPPRESSED!r}.")


if __name__ == "__main__":
    main()
