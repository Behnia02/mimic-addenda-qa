import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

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
    census = list(data.loc[kinds == "other", "note_id"].iloc[:25])
    counts.save_census(folder, census)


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


def fill(folder, result, reader, labels):
    path = folder / draw.SHEET_NAMES[reader]
    sheet = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    sample = result["sample"]
    order = "read_order" if reader == 1 else "reader2_order"
    by_number = dict(zip(sample[order], sample["note_id"]))
    sheet["label"] = [labels(by_number[int(i)], sample.set_index("note_id").loc[by_number[int(i)], "stratum"])
                      for i in sheet["item_no"]]
    sheet.to_csv(path, index=False, encoding="utf-8-sig")


def rule_is_right(note_id, stratum):
    return "A" if stratum == "flagged" else ("B" if int(note_id[1:]) % 5 == 0 else "C")


def run_main(monkeypatch, tmp_path, *argv):
    monkeypatch.setattr(stage1, "load_config", lambda: SimpleNamespace(processed=tmp_path))
    monkeypatch.setattr(sys, "argv", ["audit_stage1_analysis.py", *argv])
    return stage1.main()


def test_the_full_analysis_writes_a_safe_repository_summary(tmp_path, monkeypatch, capsys):
    guideline, folder, result = drawn_study(tmp_path)
    fill(folder, result, 1, rule_is_right)
    fill(folder, result, 2, rule_is_right)
    summary_path = tmp_path / "summary.json"
    assert run_main(monkeypatch, tmp_path, "--guideline", str(guideline), "--reps", "50",
                    "--repo-summary", str(summary_path)) == 0
    assert "ALL TARGETS MET: True" in capsys.readouterr().out
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["precision"]["estimate"] == 1.0 and summary["recall_overall"]["estimate"] == 1.0
    assert summary["sample_sha256"] == result["seal"]
    text = summary_path.read_text(encoding="utf-8")
    assert not any(f'"{note}"' in text for note in result["sample"]["note_id"])

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)
        else:
            yield x
    assert not any(isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 9 for v in walk(summary))
    assert (folder / stage1.LOCAL_RESULT_NAME).is_file()


def test_a_different_guideline_or_a_changed_key_is_refused(tmp_path, monkeypatch, capsys):
    guideline, folder, result = drawn_study(tmp_path)
    fill(folder, result, 1, rule_is_right)
    fill(folder, result, 2, rule_is_right)
    other = tmp_path / "other.md"
    other.write_text("a revised guideline\n", encoding="utf-8")
    assert run_main(monkeypatch, tmp_path, "--guideline", str(other), "--reps", "0") == 1
    assert "differs from the sealed guideline" in capsys.readouterr().out
    key = pd.read_parquet(folder / draw.KEY_NAME)
    key.loc[0, "read_order"], key.loc[1, "read_order"] = key.loc[1, "read_order"], key.loc[0, "read_order"]
    key.to_parquet(folder / draw.KEY_NAME, index=False)
    assert run_main(monkeypatch, tmp_path, "--guideline", str(guideline), "--reps", "0") == 1
    assert "differs from the sealed sample" in capsys.readouterr().out


def test_an_unfinished_reading_stops_unless_a_prefix_is_asked_for(tmp_path, monkeypatch, capsys):
    guideline, folder, result = drawn_study(tmp_path)
    fill(folder, result, 1, rule_is_right)
    fill(folder, result, 2, rule_is_right)
    path = folder / draw.SHEET_NAMES[1]
    sheet = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    sheet.loc[sheet["item_no"].astype(int) > 300, "label"] = ""
    sheet.to_csv(path, index=False, encoding="utf-8-sig")
    summary_path = tmp_path / "summary.json"
    assert run_main(monkeypatch, tmp_path, "--guideline", str(guideline), "--reps", "0",
                    "--repo-summary", str(summary_path)) == 1
    assert "no label" in capsys.readouterr().out
    assert run_main(monkeypatch, tmp_path, "--guideline", str(guideline), "--reps", "0", "--allow-partial",
                    "--repo-summary", str(summary_path)) == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["items_read"] == 300 and summary["reading_complete"] is False


def test_the_sheets_are_read_without_the_text_columns(tmp_path):
    guideline, folder, result = drawn_study(tmp_path)
    fill(folder, result, 1, rule_is_right)
    sheet = stage1.read_sheet(folder / draw.SHEET_NAMES[1])
    assert list(sheet.columns) == ["item_no", "label", "also_a", "pending"]


def test_pending_comments_are_found_and_counted_both_ways(tmp_path, monkeypatch):
    guideline, folder, result = drawn_study(tmp_path)
    fill(folder, result, 1, rule_is_right)
    fill(folder, result, 2, rule_is_right)
    path = folder / draw.SHEET_NAMES[1]
    sheet = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    sample = result["sample"].set_index("read_order")
    flagged_numbers = [int(i) for i in sheet["item_no"] if sample.loc[int(i), "stratum"] == "flagged"][:6]
    for number in flagged_numbers:
        row = sheet["item_no"].astype(int).eq(number)
        sheet.loc[row, "label"] = "C"
        sheet.loc[row, "comment"] = "pending"
    sheet.to_csv(path, index=False, encoding="utf-8-sig")
    # the same six items in the second sheet, so that the two readers agree
    second_path = folder / draw.SHEET_NAMES[2]
    second = pd.read_csv(second_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    numbers = result["sample"].set_index("reader2_order")["read_order"]
    for i, row in second.iterrows():
        if int(numbers[int(row["item_no"])]) in flagged_numbers:
            second.loc[i, "label"] = "C"
    second.to_csv(second_path, index=False, encoding="utf-8-sig")
    summary_path = tmp_path / "summary.json"
    assert run_main(monkeypatch, tmp_path, "--guideline", str(guideline), "--reps", "50",
                    "--repo-summary", str(summary_path)) == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["pending_items"] == "<10"          # six items: hidden by the small-cell rule
    sens = summary["sensitivity_unclear"]
    assert sens["pending_as_a"]["precision"] > summary["precision"]["estimate"]
    assert sens["pending_as_a"]["precision"] == 1.0
