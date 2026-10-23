#!/usr/bin/env python3
"""Pilot reading of the stage-2 guideline (decision record C7, section 8.1, "Stage 2").

Before the stage-2 guideline is frozen, two readers answer the same 20 training reports that are NOT in the stage-2
sample (8 announced, 4 mention not announced, 4 pending, 4 BI-RADS 0 / retrieval; own seed; no report and no patient
of the sample) with the draft guideline and compare. The aim is to find rules that are ambiguous in real text; 20
reports give no usable kappa and nothing from the pilot enters the audit estimates. The stage-2 sample does not depend
on the guideline, so it is known before the freeze and nothing has to be drawn for this.

Report text stays in <processed>/audit_stage2/pilot/; only item numbers and answers are passed on.

The reading has two parts, as in the main audit: part q1 has the report only (the first question is answered without
the addendum); part q2 is written only when every q1 answer is saved, it has the addendum and the q1 answers, which
can no longer be changed.

Usage:
  python tools/audit_stage2_pilot.py sheet --part q1                    (same items and same hash for both readers)
  python tools/audit_stage2_pilot.py sheet --part q2                    (after all q1 answers are saved)
  python tools/audit_stage2_pilot.py export --reader NAME --sheet PATH  (answers only, no text, no comment)
  python tools/audit_stage2_pilot.py compare --first PATH --second PATH
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import audit_frame_counts as counts  # noqa: E402
import audit_stage2 as stage2  # noqa: E402

from addenda.audit_markers import (  # noqa: E402
    assign_strata2, check_pilot_answers, check_q1_complete, check_q1_locked, compare_pilot2, draw_stage2,
    normalise_answers, normalise_q1, pilot2_hash, pilot2_selection, pilot2_sheet, q1_sheet, unblind_sheet,
)
from addenda.audit_readers import read_label_csv  # noqa: E402
from addenda.config import load_config  # noqa: E402

PILOT_DIR = "pilot"
SELECTION_NAME = "audit_stage2_pilot_items.parquet"
SHEET_NAME = "audit_stage2_pilot_sheet.csv"
SHEET_Q1_NAME = "audit_stage2_pilot_sheet_q1.csv"
EXPORT_FILE = "audit_stage2_pilot_answers_{reader}.csv"
RESULT_NAME = "audit_stage2_pilot_result_local.json"


def pilot_dir(processed: Path) -> Path:
    return stage2.stage2_dir(processed) / PILOT_DIR


def selection_for(processed: Path) -> pd.DataFrame:
    staged = assign_strata2(stage2.load_frame(processed))
    sample, _ = draw_stage2(staged)
    return pilot2_selection(staged, sample)


def stored_selection(processed: Path) -> pd.DataFrame:
    path = pilot_dir(processed) / SELECTION_NAME
    if not path.is_file():
        raise RuntimeError(f"no pilot items at {path}: run the 'sheet' step first.")
    selection = pd.read_parquet(path)
    selection["note_id"] = selection["note_id"].astype(str)
    return selection


def cmd_sheet(args, processed: Path) -> int:
    folder = pilot_dir(processed)
    q1_path = folder / SHEET_Q1_NAME
    full_path = folder / SHEET_NAME
    if args.part == "q1":
        for target in (q1_path, full_path):
            if target.exists():
                print(f"ERROR: {target} exists. It may hold answers already; it is never overwritten. Nothing was done.")
                return 1
        selection = selection_for(processed)
    else:
        if not q1_path.is_file():
            print(f"ERROR: {q1_path} not found: write part 1 first (--part q1). Nothing was done.")
            return 1
        if full_path.exists():
            print(f"ERROR: {full_path} exists. It may hold answers already; it is never overwritten. Nothing was done.")
            return 1
        selection = stored_selection(processed)
        q1 = normalise_q1(read_label_csv(q1_path, ["item_no", "q1_announced", "comment"]))
        check_q1_complete(q1, selection["item_no"])
    build = counts.load_build_module()
    build.set_large_csv_limit()
    texts = stage2.read_texts2(build, processed, selection).set_index("note_id")
    full = pilot2_sheet(selection, texts["exam_name"], texts["report_text"], texts["addendum_text"])
    if args.part == "q1":
        folder.mkdir(parents=True, exist_ok=True)
        selection.to_parquet(folder / SELECTION_NAME, index=False)
        q1_sheet(full).to_csv(q1_path, index=False, encoding="utf-8-sig")
        print(f"pilot sheet, part 1: {q1_path}   items: {len(selection)}")
        print(f"pilot hash:  {pilot2_hash(selection)}   (both readers must see the same hash)")
        print("Answer q1_announced for EVERY row from the report alone; the addenda are not in this file. Save as CSV UTF-8, "
              "same name. Then write part 2 (--part q2).")
        return 0
    unblind_sheet(full, q1).to_csv(full_path, index=False, encoding="utf-8-sig")
    q1_path.chmod(0o444)
    print(f"pilot sheet, part 2: {full_path}   items: {len(selection)}")
    print("The q1 answers are written in and are not changed any more. Answer q2_planned for the rows that have an addendum. "
          "The sheet contains report text: keep it in this folder.")
    return 0


def cmd_export(args, processed: Path) -> int:
    selection = stored_selection(processed)
    answers = normalise_answers(read_label_csv(args.sheet, ["item_no", "q1_announced", "q2_planned", "comment"]))
    check_pilot_answers(answers, selection, args.reader)
    q1_path = pilot_dir(processed) / SHEET_Q1_NAME
    if not q1_path.is_file():
        raise RuntimeError(f"no record of the q1 answers at {q1_path}: the sheet has to come from the two-part reading.")
    check_q1_locked(answers, normalise_q1(read_label_csv(q1_path, ["item_no", "q1_announced", "comment"])))
    out = pilot_dir(processed) / EXPORT_FILE.format(reader=args.reader)
    answers[["item_no", "q1_announced", "q2_planned"]].to_csv(out, index=False, encoding="utf-8")
    print(f"answers of {args.reader} (no text, no comments): {out}   items: {len(answers)}")
    return 0


def cmd_compare(args, processed: Path) -> int:
    selection = stored_selection(processed)
    first = normalise_answers(read_label_csv(args.first, ["item_no", "q1_announced", "q2_planned"]))
    second = normalise_answers(read_label_csv(args.second, ["item_no", "q1_announced", "q2_planned"]))
    result = compare_pilot2(first, second, selection)
    (pilot_dir(processed) / RESULT_NAME).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"pilot items: {result['items']}   with an addendum: {result['with_addendum']}")
    for question in ("q1_announced", "q2_planned"):
        part = result[question]
        print(f"  {question}: same answer {part['same_answer']} of {part['answered_by_both']}   "
              f"kappa (indicative) {part['kappa_indicative']}   unclear {part['unclear']}")
    print("disagreements (item numbers and answers only; discuss them with the sheet in front of you):")
    for row in result["disagreements"] or [{"item_no": "-", "reader_1": "none", "reader_2": ""}]:
        print(f"  item {row['item_no']}: {row['reader_1']}  |  {row['reader_2']}")
    print(f"local result: {pilot_dir(processed) / RESULT_NAME}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sheet", help="the 20 pilot reports, same for both readers, in two parts (q1 without the addendum, then q2)")
    p.add_argument("--part", required=True, choices=("q1", "q2"))
    p = sub.add_parser("export", help="answers only")
    p.add_argument("--reader", required=True)
    p.add_argument("--sheet", required=True, type=Path)
    p = sub.add_parser("compare", help="compare two readers")
    p.add_argument("--first", required=True, type=Path)
    p.add_argument("--second", required=True, type=Path)
    args = parser.parse_args()
    processed = Path(load_config().processed)
    commands = {"sheet": cmd_sheet, "export": cmd_export, "compare": cmd_compare}
    try:
        return commands[args.command](args, processed)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f"ERROR: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
