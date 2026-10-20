import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from addenda.audit_readers import (
    PRIMARY, SECOND, build_reader_sheet, check_complete_rows, merge_labels, other_reader, primary_reader, read_label_csv,
    read_labels, reader_tasks,
)

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"


def load_tool(name):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


counts = load_tool("audit_frame_counts")
draw = load_tool("audit_draw_sample")
stage1 = load_tool("audit_stage1_analysis")
split = load_tool("audit_split_readers")


def write_processed(folder: Path, n=4000, seed=3):
    rng = np.random.default_rng(seed)
    kinds = rng.choice(["flagged", "biopsy", "other"], p=[0.2, 0.1, 0.7], size=n)
    names = {"flagged": "US BREAST BIOPSY", "biopsy": "CT GUIDED LUNG BX", "other": "CHEST (PA AND LAT)"}
    data = pd.DataFrame({
        "note_id": [f"n{i}" for i in range(n)],
        "subject_id": [f"s{rng.integers(0, n)}" for _ in range(n)],
        "has_addendum": 1,
        "addendum_pathology_correlation": (kinds == "flagged").astype(int),
        "main_exam_name": [names[k] for k in kinds],
        "approx_exam_year": rng.integers(2008, 2021, size=n).astype(float),
        "text": [f"report {i}" for i in range(n)],
    })
    data.to_parquet(folder / "dataset.parquet", index=False)
    pd.DataFrame({"subject_id": sorted(set(data["subject_id"])), "split": "train"}).to_parquet(
        folder / "subject_split.parquet", index=False)
    counts.save_census(folder, list(data.loc[kinds == "other", "note_id"].iloc[:25]))


def drawn_study(tmp_path):
    write_processed(tmp_path)
    guideline = tmp_path / "guideline.md"
    guideline.write_text("A: pathology correlation\n", encoding="utf-8")
    guideline_hash = draw.file_sha256(guideline)
    result = draw.draw_all(tmp_path, guideline_hash)
    ids = result["sample"]["note_id"]
    texts = (pd.Series("EXAM", index=ids), pd.Series("REPORT", index=ids), pd.Series("ADDENDUM", index=ids))
    folder = tmp_path / "audit"
    draw.write_outputs(folder, result, draw.repo_seal(result, guideline_hash), texts)
    return guideline, folder, result


def truth_label(note_id, stratum):
    return "A" if stratum == "flagged" else ("B" if int(note_id[1:]) % 5 == 0 else "C")


def fill_sheet(path, key, labeller):
    """Label every row of a reader's sheet from the key (the key is only used by the test to know the truth)."""
    sheet = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    by_first = key.set_index("read_order")
    sheet["label"] = [labeller(by_first.loc[int(i), "note_id"], by_first.loc[int(i), "stratum"]) for i in sheet["item_no"]]
    sheet.to_csv(path, index=False, encoding="utf-8-sig")


def run_tool(monkeypatch, tmp_path, *argv):
    monkeypatch.setattr(split, "load_config", lambda: SimpleNamespace(processed=tmp_path))
    monkeypatch.setattr(sys, "argv", ["audit_split_readers.py", *argv])
    return split.main()


def test_odd_items_are_a_and_even_items_are_b():
    out = primary_reader(pd.Series([1, 2, 3, 474, 475]))
    assert list(out) == ["A", "B", "A", "B", "A"]
    assert other_reader("A") == "B" and other_reader("B") == "A"
    with pytest.raises(ValueError):
        other_reader("C")


def test_the_tasks_split_the_work_and_nobody_reads_his_own_item_twice(tmp_path):
    guideline, folder, result = drawn_study(tmp_path)
    key = pd.read_parquet(folder / draw.KEY_NAME)
    a, b = reader_tasks(key, "A"), reader_tasks(key, "B")
    primary_a, primary_b = a.loc[a["task"].eq(PRIMARY), "item_no"], b.loc[b["task"].eq(PRIMARY), "item_no"]
    assert len(primary_a) + len(primary_b) == len(key) and not set(primary_a) & set(primary_b)
    second_a, second_b = a.loc[a["task"].eq(SECOND), "item_no"], b.loc[b["task"].eq(SECOND), "item_no"]
    assert len(second_a) + len(second_b) == 60 and not set(second_a) & set(second_b)
    assert not set(second_a) & set(primary_a) and not set(second_b) & set(primary_b)
    assert set(second_a) | set(second_b) == set(key.loc[key["second_reader"].eq(1), "read_order"])
    assert all(n % 2 == 0 for n in second_a) and all(n % 2 == 1 for n in second_b)


def test_both_halves_contain_every_stratum_and_period(tmp_path):
    guideline, folder, result = drawn_study(tmp_path)
    key = pd.read_parquet(folder / draw.KEY_NAME)
    key["reader"] = primary_reader(key["read_order"])
    table = key.groupby(["stratum", "period"])["reader"].value_counts().unstack(fill_value=0)
    big = table.loc[table.sum(axis=1) >= 20]
    assert (big.min(axis=1) >= 0.35 * big.sum(axis=1)).all()


def test_sheets_export_and_merge_give_the_same_labels_as_one_reader(tmp_path, monkeypatch, capsys):
    guideline, folder, result = drawn_study(tmp_path)
    key = pd.read_parquet(folder / draw.KEY_NAME)
    for reader in ("A", "B"):
        assert run_tool(monkeypatch, tmp_path, "sheets", "--reader", reader, "--guideline", str(guideline)) == 0
        fill_sheet(folder / split.SHEET_FILE.format(reader=reader), key, truth_label)
        assert run_tool(monkeypatch, tmp_path, "export", "--reader", reader,
                        "--sheet", str(folder / split.SHEET_FILE.format(reader=reader))) == 0
    exported = pd.read_csv(folder / split.EXPORT_FILE.format(reader="A"), dtype=str, keep_default_na=False)
    assert list(exported.columns) == ["task", "item_no", "label", "also_A", "pending"]
    assert run_tool(monkeypatch, tmp_path, "merge", "--guideline", str(guideline),
                    "--labels-a", str(folder / split.EXPORT_FILE.format(reader="A")),
                    "--labels-b", str(folder / split.EXPORT_FILE.format(reader="B"))) == 0
    first = pd.read_csv(folder / split.FIRST_LABELS, dtype=str, keep_default_na=False)
    second = pd.read_csv(folder / split.SECOND_LABELS, dtype=str, keep_default_na=False)
    assert len(first) == len(key) and len(second) == 60 and first["label"].ne("").all() and second["label"].ne("").all()
    by_first = key.set_index("read_order")
    assert all(row.label == truth_label(by_first.loc[int(row.item_no), "note_id"], by_first.loc[int(row.item_no), "stratum"])
               for row in first.itertuples())
    by_second = key.loc[key["second_reader"].eq(1)].set_index("reader2_order")
    assert all(row.label == truth_label(by_second.loc[int(row.item_no), "note_id"], by_second.loc[int(row.item_no), "stratum"])
               for row in second.itertuples())
    summary_path = tmp_path / "summary.json"
    monkeypatch.setattr(stage1, "load_config", lambda: SimpleNamespace(processed=tmp_path))
    monkeypatch.setattr(sys, "argv", ["audit_stage1_analysis.py", "--guideline", str(guideline), "--reps", "50",
                                      "--repo-summary", str(summary_path),
                                      "--primary-labels", str(folder / split.FIRST_LABELS),
                                      "--second-labels", str(folder / split.SECOND_LABELS)])
    assert stage1.main() == 0
    out = capsys.readouterr().out
    assert "ALL TARGETS MET: True" in out
    assert "shared" in summary_path.read_text(encoding="utf-8") or "two readers share" in summary_path.read_text(encoding="utf-8")


def test_a_sheet_is_never_overwritten(tmp_path, monkeypatch, capsys):
    guideline, folder, result = drawn_study(tmp_path)
    assert run_tool(monkeypatch, tmp_path, "sheets", "--reader", "A", "--guideline", str(guideline)) == 0
    path = folder / split.SHEET_FILE.format(reader="A")
    path.write_text(path.read_text(encoding="utf-8-sig") + "\n", encoding="utf-8")
    before = path.read_bytes()
    assert run_tool(monkeypatch, tmp_path, "sheets", "--reader", "A", "--guideline", str(guideline)) == 1
    assert "never overwritten" in capsys.readouterr().out and path.read_bytes() == before


def test_another_guideline_or_a_changed_key_is_refused(tmp_path, monkeypatch, capsys):
    guideline, folder, result = drawn_study(tmp_path)
    other = tmp_path / "other.md"
    other.write_text("a revised guideline\n", encoding="utf-8")
    assert run_tool(monkeypatch, tmp_path, "sheets", "--reader", "B", "--guideline", str(other)) == 1
    assert "differs from the sealed guideline" in capsys.readouterr().out
    assert not (folder / split.SHEET_FILE.format(reader="B")).exists()


def test_exported_labels_hold_no_text_and_no_comment(tmp_path, monkeypatch):
    guideline, folder, result = drawn_study(tmp_path)
    key = pd.read_parquet(folder / draw.KEY_NAME)
    run_tool(monkeypatch, tmp_path, "sheets", "--reader", "A", "--guideline", str(guideline))
    path = folder / split.SHEET_FILE.format(reader="A")
    fill_sheet(path, key, truth_label)
    sheet = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    sheet["comment"] = "SECRET REPORT WORDS"
    sheet.to_csv(path, index=False, encoding="utf-8-sig")
    run_tool(monkeypatch, tmp_path, "export", "--reader", "A", "--sheet", str(path))
    text = (folder / split.EXPORT_FILE.format(reader="A")).read_text(encoding="utf-8")
    assert "SECRET" not in text and "REPORT" not in text and "ADDENDUM" not in text and "EXAM" not in text


def test_the_rows_of_a_sheet_must_be_exactly_the_rows_of_the_reader(tmp_path):
    guideline, folder, result = drawn_study(tmp_path)
    key = pd.read_parquet(folder / draw.KEY_NAME)
    rows = reader_tasks(key, "A")
    good = read_labels(pd.DataFrame({"task": rows["task"], "item_no": rows["item_no"].astype(str), "label": "C", "also_A": ""}))
    check_complete_rows(good, key, "A")
    with pytest.raises(ValueError, match="missing"):
        check_complete_rows(good.iloc[1:], key, "A")
    other_rows = reader_tasks(key, "B")
    swapped = read_labels(pd.DataFrame({"task": other_rows["task"], "item_no": other_rows["item_no"].astype(str),
                                         "label": "C", "also_A": ""}))
    with pytest.raises(ValueError, match="not the rows of this reader"):
        check_complete_rows(swapped, key, "A")
    with pytest.raises(ValueError, match="unknown task"):
        read_labels(pd.DataFrame({"task": ["third"], "item_no": ["1"], "label": ["A"], "also_A": [""]}))


def test_merge_refuses_labels_of_the_wrong_reader(tmp_path):
    guideline, folder, result = drawn_study(tmp_path)
    key = pd.read_parquet(folder / draw.KEY_NAME)

    def labels(reader):
        rows = reader_tasks(key, reader)
        return read_labels(pd.DataFrame({"task": rows["task"], "item_no": rows["item_no"].astype(str), "label": "C",
                                          "also_A": ""}))
    first, second = merge_labels(key, labels("A"), labels("B"))
    assert len(first) == len(key) and len(second) == 60
    with pytest.raises(ValueError):
        merge_labels(key, labels("B"), labels("B"))


def test_the_sheet_of_a_reader_shows_no_note_id_stratum_or_period(tmp_path, monkeypatch):
    guideline, folder, result = drawn_study(tmp_path)
    run_tool(monkeypatch, tmp_path, "sheets", "--reader", "A", "--guideline", str(guideline))
    sheet = pd.read_csv(folder / split.SHEET_FILE.format(reader="A"), dtype=str, encoding="utf-8-sig", keep_default_na=False)
    assert list(sheet.columns) == ["task", "item_no", "exam_name", "report_text", "addendum_text", "label", "also_A", "comment"]
    assert set(sheet["task"]) == {PRIMARY, SECOND}


def test_only_the_exact_comment_pending_leaves_the_computer_as_a_tick(tmp_path, monkeypatch):
    guideline, folder, result = drawn_study(tmp_path)
    key = pd.read_parquet(folder / draw.KEY_NAME)
    run_tool(monkeypatch, tmp_path, "sheets", "--reader", "A", "--guideline", str(guideline))
    path = folder / split.SHEET_FILE.format(reader="A")
    fill_sheet(path, key, truth_label)
    sheet = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    sheet.loc[0, "comment"] = "pending"
    sheet.loc[1, "comment"] = " Pending "
    sheet.loc[2, "comment"] = "pending, see the biopsy of March"
    sheet.to_csv(path, index=False, encoding="utf-8-sig")
    run_tool(monkeypatch, tmp_path, "export", "--reader", "A", "--sheet", str(path))
    exported = pd.read_csv(folder / split.EXPORT_FILE.format(reader="A"), dtype=str, keep_default_na=False)
    assert list(exported["pending"].iloc[:4]) == ["x", "x", "", ""]
    assert "March" not in (folder / split.EXPORT_FILE.format(reader="A")).read_text(encoding="utf-8")


def test_a_sheet_saved_with_semicolons_and_another_encoding_is_still_read(tmp_path):
    rows = ["item_no;exam_name;report_text;addendum_text;label;also_A;comment",
            'a;"CT, chest";"text with, commas; and semicolons";"addendum";A;;',
            "b;MR;\u00e7\u00e3o;ok;C;x;pending"]
    rows[1] = rows[1].replace("a;", "1;", 1)
    rows[2] = rows[2].replace("b;", "2;", 1)
    path = tmp_path / "saved.csv"
    path.write_bytes(("\ufeff" + "\n".join(rows)).encode("utf-8").replace("ção".encode("utf-8"), "ção".encode("latin-1")))
    out = read_label_csv(path, ["item_no", "label", "also_A", "comment"])
    assert out["item_no"].tolist() == ["1", "2"] and out["label"].tolist() == ["A", "C"]
    assert out["also_A"].tolist() == ["", "x"] and out["comment"].tolist() == ["", "pending"]


def test_a_sheet_with_commas_is_read_as_before(tmp_path):
    path = tmp_path / "plain.csv"
    path.write_text("item_no,label,also_A\n1,A,\n2,B,x\n", encoding="utf-8")
    out = read_label_csv(path, ["item_no", "label", "also_A"])
    assert out["label"].tolist() == ["A", "B"] and out["also_A"].tolist() == ["", "x"]
