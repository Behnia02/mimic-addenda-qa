"""Label sheets as spreadsheet programs really save them (decision record C7, section 8.1, pilot and readers)."""
import zipfile

import pytest

from addenda.audit_analysis import normalise_sheet
from addenda.audit_readers import read_label_csv

WANTED = ["item_no", "label", "also_A", "comment", "pending"]
HEADER = "item_no,exam_name,report_text,addendum_text,label,also_A,comment"


def sheet(tmp_path, text, name="sheet.csv", encoding="utf-8-sig"):
    path = tmp_path / name
    path.write_bytes(text.encode(encoding))
    return path


def test_empty_rows_after_the_last_item_are_dropped(tmp_path):
    body = "\n".join(["1,EX,r1,a1,A,,", "2,EX,r2,a2,C,x,pending"] + [",,,,,," for _ in range(3000)])
    out = normalise_sheet(read_label_csv(sheet(tmp_path, HEADER + "\n" + body + "\n"), WANTED))
    assert out["item_no"].tolist() == [1, 2] and out["label"].tolist() == ["A", "C"]
    assert out["also_a"].tolist() == [False, True] and out["pending"].tolist() == [False, True]


def test_empty_rows_with_semicolons_and_carriage_returns_are_dropped(tmp_path):
    rows = ["item_no;exam_name;report_text;addendum_text;label;also_A;comment", "1;EX;r1;a1;A;;", ";;;;;;", ";;;;;;"]
    out = read_label_csv(sheet(tmp_path, "\r".join(rows) + "\r"), WANTED)
    assert out["item_no"].tolist() == ["1"]


def test_a_row_without_item_number_but_with_a_label_is_not_silently_dropped(tmp_path):
    text = HEADER + "\n1,EX,r,a,A,,\n,EX,r,a,C,,\n"
    frame = read_label_csv(sheet(tmp_path, text), WANTED)
    assert len(frame) == 2
    with pytest.raises(ValueError, match="no valid item number"):
        normalise_sheet(frame)


def test_a_workbook_saved_under_the_name_of_a_csv_gets_a_clear_message(tmp_path):
    path = tmp_path / "pilot_sheet.csv"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/workbook.xml", "<workbook/>")
    with pytest.raises(ValueError, match="Excel workbook"):
        read_label_csv(path, WANTED)


def test_a_utf16_file_is_read_and_not_returned_empty(tmp_path):
    text = HEADER + "\n1,EX,r1,a1,A,,\n2,EX,r2,a2,B,x,\n"
    out = read_label_csv(sheet(tmp_path, text, encoding="utf-16"), WANTED)
    assert out["item_no"].tolist() == ["1", "2"] and out["label"].tolist() == ["A", "B"]


def test_quoted_text_with_line_breaks_does_not_create_rows(tmp_path):
    text = HEADER + '\n1,EX,"line one\nline two, with ""quotes""","add\r\ntext",A,,\n2,EX,r,a,C,,\n' + ",,,,,,\n" * 5
    out = read_label_csv(sheet(tmp_path, text), WANTED)
    assert out["item_no"].tolist() == ["1", "2"]
