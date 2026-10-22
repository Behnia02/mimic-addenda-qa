#!/usr/bin/env python3
"""Pilot reading of the audit guideline (decision record C7, section 8.1, "Pilot"), before the guideline is frozen.

Both readers read the same 20 training addenda that are not in the audit sample, with the candidate guideline, and
then compare. Runs on each reader's own machine. Report text is read from the local data only and written to the local
audit folder; nothing here is ever committed.

Steps:
  sheet    write the pilot sheet (text of the 20 items, empty labels) and print a hash of the items: both readers must get
           the same hash. Needs the census file (tools/audit_frame_counts.py has written it).
  export   take the labels out of the filled sheet (item number, label, tick, pending: no text, no comments; a comment equal
           to "pending" becomes the tick "pending"). This is the only file that is passed on to the other reader.
  compare  read the labels of both readers and print the agreement and the item numbers where they differ.

Usage:
  python tools/audit_pilot.py sheet
  python tools/audit_pilot.py export --reader A --sheet PATH_OF_THE_FILLED_SHEET
  python tools/audit_pilot.py compare --labels-a PATH --labels-b PATH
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

from addenda.audit_analysis import normalise_sheet  # noqa: E402
from addenda.audit_readers import read_label_csv  # noqa: E402
from addenda.audit_pilot import PILOT_SIZES, check_labels, compare_labels, pilot_hash, pilot_selection  # noqa: E402
from addenda.config import load_config  # noqa: E402

SHEET_FILE = "pilot_sheet.csv"
KEY_FILE = "pilot_key.parquet"
EXPORT_FILE = "pilot_labels_reader_{reader}.csv"
READERS = ("A", "B")


def read_filled(path: Path) -> pd.DataFrame:
    wanted = ["item_no", "label", "also_A", "comment", "pending"]
    return normalise_sheet(read_label_csv(path, wanted))


def expected_items(folder: Path) -> set[int]:
    key = pd.read_parquet(folder / KEY_FILE)
    return {int(n) for n in key["item_no"]}


def cmd_sheet(args, processed: Path) -> int:
    folder = counts.audit_dir(processed)
    target = folder / SHEET_FILE
    if target.exists():
        print(f"ERROR: {target} exists. It may hold labels already; it is never overwritten. Nothing was done.")
        return 1
    result = draw.draw_all(processed, "pilot")
    selection = pilot_selection(result["staged"], result["sample"][["note_id", "subject_id"]])
    build = counts.load_build_module()
    build.set_large_csv_limit()
    exam_name, report_text, addendum_text = draw.read_texts(build, processed, selection)
    sheet = pd.DataFrame({
        "item_no": selection["item_no"].to_numpy(),
        "exam_name": exam_name.reindex(selection["note_id"]).to_numpy(),
        "report_text": report_text.reindex(selection["note_id"]).to_numpy(),
        "addendum_text": addendum_text.reindex(selection["note_id"]).to_numpy(),
        "label": "", "also_A": "", "comment": "",
    })
    folder.mkdir(parents=True, exist_ok=True)
    selection.to_parquet(folder / KEY_FILE, index=False)
    sheet.to_csv(target, index=False, encoding="utf-8-sig")
    print(f"pilot sheet: {target}   items: {len(sheet)}  (design: {PILOT_SIZES})")
    print(f"pilot sha256: {pilot_hash(selection)}")
    print("Both readers must get the same pilot sha256. The sheet contains report text: keep it in this folder.")
    return 0


def cmd_export(args, processed: Path) -> int:
    folder = counts.audit_dir(processed)
    labels = read_filled(args.sheet)
    check_labels(labels, expected_items(folder), f"reader {args.reader}")
    out = folder / EXPORT_FILE.format(reader=args.reader)
    pd.DataFrame({"item_no": labels["item_no"], "label": labels["label"],
                  "also_A": labels["also_a"].map({True: "x", False: ""}),
                  "pending": labels["pending"].map({True: "x", False: ""})}).to_csv(out, index=False, encoding="utf-8")
    print(f"labels of reader {args.reader} (no text, no comments): {out}   rows: {len(labels)}")
    return 0


def cmd_compare(args, processed: Path) -> int:
    folder = counts.audit_dir(processed)
    items = expected_items(folder)
    labels_a, labels_b = read_filled(args.labels_a), read_filled(args.labels_b)
    check_labels(labels_a, items, "reader A")
    check_labels(labels_b, items, "reader B")
    result = compare_labels(labels_a, labels_b)
    print(f"items: {result['items']}")
    print(f"same label and tick: {result['same_label_and_tick']} of {result['items']}")
    print(f"same type A (A or tick): {result['same_type_a']} of {result['usable_for_type_a']}")
    print(f"kappa A vs not A: {result['kappa_a_vs_not_a']}  (20 items: indicative only)")
    print(f"unclear: A {result['unclear']['A']}, B {result['unclear']['B']};  pending: A {result['pending']['A']}, B {result['pending']['B']}")
    print("items where the readers differ (item number: reader A / reader B):")
    for row in result["disagreements"]:
        print(f"  {row['item_no']}: {row['reader_a']} / {row['reader_b']}")
    if not result["disagreements"]:
        print("  none")
    print("Discuss these items by looking at them on your own screens. Do not send text, do not use any AI tool.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sheet", help="write the pilot sheet")
    p = sub.add_parser("export", help="labels only, to pass on to the other reader")
    p.add_argument("--reader", required=True, choices=READERS)
    p.add_argument("--sheet", required=True, type=Path)
    p = sub.add_parser("compare", help="compare the labels of both readers")
    p.add_argument("--labels-a", required=True, type=Path)
    p.add_argument("--labels-b", required=True, type=Path)
    args = parser.parse_args()
    processed = Path(load_config().processed)
    try:
        return {"sheet": cmd_sheet, "export": cmd_export, "compare": cmd_compare}[args.command](args, processed)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f"ERROR: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
