"""Two readers share the reading of the audit sample (decision record C7, section 8.1, "Readers and protocol").

The draw writes one sheet for a first reader (all items, in the reading order) and one for a second reader (a random 60).
When two people share the work, the items are split by the parity of the item number, which is allowed because the
reading order is a stratified random order in every initial part, so both halves are random samples of every cell:

- reader A labels the odd item numbers, reader B the even ones (the *primary* labels; they play the part of "reader 1");
- of the random 60, the items whose primary reader is B are read a second time by A and vice versa (the *second*
  labels; they play the part of "reader 2"), each without seeing the other's label.

This module holds the parts that need no report text: who reads what, and how the two label files are put together
into the two files that ``tools/audit_stage1_analysis.py`` reads. The tools ``tools/audit_split_readers.py`` do the
reading and writing of the local files.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from addenda.audit_analysis import normalise_sheet

READERS = ("A", "B")
PRIMARY, SECOND = "primary", "second"
TASKS = (PRIMARY, SECOND)
SHEET_TEXT_COLUMNS = ["exam_name", "report_text", "addendum_text"]
LABEL_COLUMNS = ["task", "item_no", "label", "also_A"]      # "comment" is read too, only to find the comments equal to "pending"


def read_label_csv(path, wanted) -> pd.DataFrame:
    """Read the label columns of a sheet that a reader filled in and saved with a spreadsheet program.

    Spreadsheet programs with a Portuguese or other European setting save a CSV with ``;`` instead of ``,``; the
    separator is taken from the header line. Only the columns in ``wanted`` are read, and bytes that cannot be decoded in the
    report text columns (a different encoding) are replaced, because those columns are never used.

    Three things that spreadsheet programs do are handled: a workbook saved under the name of a CSV (a ZIP file) stops with
    a clear message instead of an obscure parser error; a file saved as UTF-16 is decoded; and rows that are empty in every
    wanted column (some programs write a million empty rows after the last one) are dropped. A row with an empty item
    number but with a label or a tick is not dropped: the sheet is then not valid and ``normalise_sheet`` says so.
    """
    raw = Path(path).read_bytes()
    if raw[:2] == b"PK":
        raise ValueError(f"{Path(path).name} is an Excel workbook (a ZIP file), not a CSV. Save it again as CSV UTF-8 "
                         "(Save As, format 'CSV UTF-8 (comma delimited)').")
    encoding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    text = raw.decode(encoding, errors="replace")
    lines = text.splitlines()
    header = lines[0] if lines else ""
    separator = ";" if header.count(";") > header.count(",") else ","
    frame = pd.read_csv(io.StringIO(text, newline=""), sep=separator, usecols=lambda column: column in wanted, dtype=str,
                        keep_default_na=False)
    blank = frame.apply(lambda column: column.str.strip().eq("")).all(axis=1)
    return frame.loc[~blank].reset_index(drop=True)


def primary_reader(read_order: pd.Series) -> pd.Series:
    """``A`` for odd item numbers, ``B`` for even ones."""
    return pd.Series(["A" if int(n) % 2 == 1 else "B" for n in read_order], index=read_order.index)


def other_reader(reader: str) -> str:
    _check_reader(reader)
    return "B" if reader == "A" else "A"


def _check_reader(reader: str) -> None:
    if reader not in READERS:
        raise ValueError(f"reader must be one of {READERS}, got {reader!r}.")


def reader_tasks(key: pd.DataFrame, reader: str) -> pd.DataFrame:
    """The rows one reader has to label: ``task``, ``item_no`` (the item number of the first sheet) and ``reader2_order``.

    Primary rows come first, in the reading order. Then the second readings: the double-read items whose primary
    reader is the other person, in the order of the second sheet.
    """
    _check_reader(reader)
    missing = [c for c in ("read_order", "second_reader", "reader2_order") if c not in key.columns]
    if missing:
        raise ValueError(f"the key lacks columns: {missing}")
    owner = primary_reader(key["read_order"])
    primary = key.loc[owner.eq(reader)].sort_values("read_order")
    second = key.loc[key["second_reader"].eq(1) & owner.ne(reader)].sort_values("reader2_order")
    out = pd.concat([
        pd.DataFrame({"task": PRIMARY, "item_no": primary["read_order"].to_numpy(), "reader2_order": 0}),
        pd.DataFrame({"task": SECOND, "item_no": second["read_order"].to_numpy(),
                      "reader2_order": second["reader2_order"].to_numpy()}),
    ], ignore_index=True)
    return out


def build_reader_sheet(key: pd.DataFrame, sheet1: pd.DataFrame, sheet2: pd.DataFrame, reader: str) -> pd.DataFrame:
    """The sheet of one reader: the text of the primary items (from sheet 1) and of the second readings (from sheet 2)."""
    tasks = reader_tasks(key, reader)
    first = sheet1.set_index(sheet1["item_no"].astype(int))
    second = sheet2.set_index(sheet2["item_no"].astype(int))
    rows = []
    for row in tasks.itertuples(index=False):
        source = first.loc[int(row.item_no)] if row.task == PRIMARY else second.loc[int(row.reader2_order)]
        rows.append({"task": row.task, "item_no": int(row.item_no), **{c: source[c] for c in SHEET_TEXT_COLUMNS},
                     "label": "", "also_A": "", "comment": ""})
    return pd.DataFrame(rows)


def read_labels(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise a sheet with the columns ``task``, ``item_no``, ``label``, ``also_A``."""
    missing = [c for c in LABEL_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"the sheet lacks columns: {missing}")
    bad = ~raw["task"].isin(TASKS)
    if bad.any():
        raise ValueError(f"unknown task in {int(bad.sum())} rows; allowed: {', '.join(TASKS)}.")
    out = normalise_sheet(raw[["item_no", "label", "also_A", *[c for c in ("comment", "pending") if c in raw.columns]]])
    out.insert(0, "task", raw["task"].to_numpy())
    return out


def check_complete_rows(labels: pd.DataFrame, key: pd.DataFrame, reader: str) -> None:
    """The sheet must hold exactly the rows of this reader: nothing missing, nothing extra, nothing twice."""
    expected = reader_tasks(key, reader)
    want = set(zip(expected["task"], expected["item_no"]))
    have = list(zip(labels["task"], labels["item_no"]))
    if len(have) != len(set(have)):
        raise ValueError(f"reader {reader}: a row appears twice.")
    if set(have) != want:
        extra = sorted(set(have) - want)[:5]
        lacking = sorted(want - set(have))[:5]
        raise ValueError(f"reader {reader}: the rows of the sheet are not the rows of this reader "
                         f"(extra: {extra or 'none'}; missing: {lacking or 'none'}).")


def merge_labels(key: pd.DataFrame, labels_a: pd.DataFrame, labels_b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two files the stage-1 analysis reads: ``first`` (item_no = item number) and ``second`` (item_no = number in the second sheet).

    Blank labels stay blank (an unfinished reading is the business of the analysis, which stops on it).
    """
    check_complete_rows(labels_a, key, "A")
    check_complete_rows(labels_b, key, "B")
    both = pd.concat([labels_a.assign(reader="A"), labels_b.assign(reader="B")], ignore_index=True)
    primary = both.loc[both["task"].eq(PRIMARY)]
    first = primary[["item_no", "label", "also_a", "pending"]].sort_values("item_no").reset_index(drop=True)
    second_rows = both.loc[both["task"].eq(SECOND)].merge(
        key.loc[key["second_reader"].eq(1), ["read_order", "reader2_order"]], left_on="item_no", right_on="read_order",
        how="left", validate="one_to_one")
    second = second_rows.assign(item_no=second_rows["reader2_order"].astype(int))[["item_no", "label", "also_a", "pending"]]
    second = second.sort_values("item_no").reset_index(drop=True)
    return first, second


def to_label_csv(frame: pd.DataFrame) -> pd.DataFrame:
    """Back to the columns of a sheet (``also_A`` is ``x`` or empty)."""
    out = frame.copy()
    out["also_A"] = out["also_a"].map({True: "x", False: ""})
    out["pending"] = out["pending"].map({True: "x", False: ""})
    return out[["item_no", "label", "also_A", "pending"]]
