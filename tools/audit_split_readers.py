#!/usr/bin/env python3
"""Share the reading of the audit between two readers (decision record C7, section 8.1, "Readers and protocol").

Runs on each reader's own machine, after the real draw. Report text is read from the local audit folder only; nothing
here is ever committed.

Reader A labels the odd item numbers, reader B the even ones. Of the random 60 items that are read twice, each reader
reads a second time the items that the other one labelled first. A reader never sees the other's labels.

Three steps:
  sheets   write the sheet of one reader (text of his items and of his second readings, empty labels)
  export   take the labels out of a filled sheet (task, item number, label, ticks) without any report text or comment
           (a comment equal to "pending" becomes the tick "pending"; no other comment leaves the computer),
           the only file that is passed on to the other reader
  merge    put the labels of A and B together into the two files that tools/audit_stage1_analysis.py reads

All three check the seal first: the guideline and the sample must be the sealed ones.

Usage:
  python tools/audit_split_readers.py sheets --reader A --guideline PATH
  python tools/audit_split_readers.py export --reader A --sheet PATH_OF_THE_FILLED_SHEET
  python tools/audit_split_readers.py merge  --guideline PATH --labels-a PATH --labels-b PATH
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import audit_draw_sample as draw  # noqa: E402
import audit_frame_counts as counts  # noqa: E402
import audit_stage1_analysis as stage1  # noqa: E402

from addenda.audit_readers import (  # noqa: E402
    LABEL_COLUMNS, PRIMARY, READERS, SECOND, build_reader_sheet, check_complete_rows, merge_labels, read_labels,
    reader_tasks, to_label_csv,
)
from addenda.config import load_config  # noqa: E402

SHEET_FILE = "audit_sheet_reader_{reader}.csv"
EXPORT_FILE = "audit_labels_reader_{reader}.csv"
FIRST_LABELS = "audit_labels_primary.csv"
SECOND_LABELS = "audit_labels_second.csv"


def load_key(folder: Path) -> pd.DataFrame:
    key = pd.read_parquet(folder / draw.KEY_NAME)
    key["note_id"] = key["note_id"].astype(str)
    return key


def read_text_sheet(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)


def read_filled(path: Path) -> pd.DataFrame:
    wanted = [*LABEL_COLUMNS, "comment", "pending"]
    raw = pd.read_csv(path, usecols=lambda column: column in wanted, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    return read_labels(raw)


def cmd_sheets(args, processed: Path) -> int:
    folder = counts.audit_dir(processed)
    key = load_key(folder)
    stage1.verify_seal(folder, key, args.guideline)
    target = folder / SHEET_FILE.format(reader=args.reader)
    if target.exists():
        print(f"ERROR: {target} exists. It may hold labels already; it is never overwritten. Nothing was done.")
        return 1
    sheet = build_reader_sheet(key, read_text_sheet(folder / draw.SHEET_NAMES[1]),
                               read_text_sheet(folder / draw.SHEET_NAMES[2]), args.reader)
    sheet.to_csv(target, index=False, encoding="utf-8-sig")
    tasks = reader_tasks(key, args.reader)
    print(f"sheet of reader {args.reader}: {target}")
    print(f"  primary items: {int(tasks['task'].eq(PRIMARY).sum())}   second readings: {int(tasks['task'].eq(SECOND).sum())}")
    print("Label only the rows of this sheet. It contains report text: keep it in this folder.")
    return 0


def cmd_export(args, processed: Path) -> int:
    folder = counts.audit_dir(processed)
    key = load_key(folder)
    labels = read_filled(args.sheet)
    check_complete_rows(labels, key, args.reader)
    out = folder / EXPORT_FILE.format(reader=args.reader)
    pd.DataFrame({"task": labels["task"], "item_no": labels["item_no"], "label": labels["label"],
                  "also_A": labels["also_a"].map({True: "x", False: ""}),
                  "pending": labels["pending"].map({True: "x", False: ""})}).to_csv(out, index=False, encoding="utf-8")
    blank = int(labels["label"].eq("").sum())
    print(f"labels of reader {args.reader} (no text, no comments): {out}   rows: {len(labels)}   without a label: {blank}")
    return 0


def cmd_merge(args, processed: Path) -> int:
    folder = counts.audit_dir(processed)
    key = load_key(folder)
    stage1.verify_seal(folder, key, args.guideline)
    first, second = merge_labels(key, read_filled(args.labels_a), read_filled(args.labels_b))
    out1, out2 = folder / FIRST_LABELS, folder / SECOND_LABELS
    to_label_csv(first).to_csv(out1, index=False, encoding="utf-8")
    to_label_csv(second).to_csv(out2, index=False, encoding="utf-8")
    print(f"primary labels: {out1}   rows: {len(first)}   without a label: {int(first['label'].eq('').sum())}")
    print(f"second labels:  {out2}   rows: {len(second)}   without a label: {int(second['label'].eq('').sum())}")
    print("Run tools/audit_stage1_analysis.py with --primary-labels and --second-labels pointing to these two files.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sheets", help="write the sheet of one reader")
    p.add_argument("--reader", required=True, choices=READERS)
    p.add_argument("--guideline", required=True, type=Path)
    p = sub.add_parser("export", help="labels only, to pass on to the other reader")
    p.add_argument("--reader", required=True, choices=READERS)
    p.add_argument("--sheet", required=True, type=Path)
    p = sub.add_parser("merge", help="put the labels of A and B together")
    p.add_argument("--guideline", required=True, type=Path)
    p.add_argument("--labels-a", required=True, type=Path)
    p.add_argument("--labels-b", required=True, type=Path)
    args = parser.parse_args()
    processed = Path(load_config().processed)
    try:
        return {"sheets": cmd_sheets, "export": cmd_export, "merge": cmd_merge}[args.command](args, processed)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f"ERROR: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
