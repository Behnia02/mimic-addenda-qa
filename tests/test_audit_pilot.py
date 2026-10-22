import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from addenda.audit_analysis import normalise_sheet
from addenda.audit_frame import assign_strata
from addenda.audit_pilot import PILOT_SIZES, check_labels, compare_labels, pilot_hash, pilot_selection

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
pilot = load_tool("audit_pilot")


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


def study(tmp_path):
    write_processed(tmp_path)
    result = draw.draw_all(tmp_path, "pilot")
    return result["staged"], result["sample"]


def fake_texts(build, processed, sample):
    ids = sample["note_id"]
    return pd.Series("EXAM", index=ids), pd.Series("REPORT", index=ids), pd.Series("ADDENDUM", index=ids)


def run_tool(monkeypatch, tmp_path, *argv):
    monkeypatch.setattr(pilot, "load_config", lambda: SimpleNamespace(processed=tmp_path))
    monkeypatch.setattr(pilot.draw, "read_texts", fake_texts)
    monkeypatch.setattr(pilot.counts, "load_build_module", lambda: SimpleNamespace(set_large_csv_limit=lambda: None))
    monkeypatch.setattr(sys, "argv", ["audit_pilot.py", *argv])
    return pilot.main()


def labels(values, also=None, pending=None):
    n = len(values)
    return normalise_sheet(pd.DataFrame({
        "item_no": range(1, n + 1), "label": values,
        "also_A": ["x" if (also and i + 1 in also) else "" for i in range(n)],
        "pending": ["x" if (pending and i + 1 in pending) else "" for i in range(n)]}))


def test_the_pilot_has_the_designed_size_and_no_audit_item_or_patient(tmp_path):
    staged, sample = study(tmp_path)
    selection = pilot_selection(staged, sample[["note_id", "subject_id"]])
    assert len(selection) == 20 and selection["item_no"].tolist() == list(range(1, 21))
    assert selection["stratum"].value_counts().to_dict() == PILOT_SIZES
    assert selection["subject_id"].is_unique
    assert not set(selection["note_id"]) & set(sample["note_id"])
    assert not set(selection["subject_id"]) & set(sample["subject_id"].astype(str))
    assert "census" not in set(selection["stratum"])


def test_the_pilot_is_reproducible_whatever_the_row_order_and_changes_with_the_seed(tmp_path):
    staged, sample = study(tmp_path)
    one = pilot_selection(staged, sample[["note_id", "subject_id"]])
    shuffled = staged.sample(frac=1, random_state=1).reset_index(drop=True)
    two = pilot_selection(shuffled, sample[["note_id", "subject_id"]])
    assert one.equals(two) and pilot_hash(one) == pilot_hash(two)
    three = pilot_selection(staged, sample[["note_id", "subject_id"]], seed=1)
    assert pilot_hash(three) != pilot_hash(one)


def test_the_order_does_not_follow_the_strata(tmp_path):
    staged, sample = study(tmp_path)
    selection = pilot_selection(staged, sample[["note_id", "subject_id"]])
    runs = (selection["stratum"] != selection["stratum"].shift()).sum()
    assert runs > 3


def test_the_hash_changes_when_one_item_changes(tmp_path):
    staged, sample = study(tmp_path)
    selection = pilot_selection(staged, sample[["note_id", "subject_id"]])
    other = selection.copy()
    other.loc[0, "note_id"] = "different"
    assert pilot_hash(other) != pilot_hash(selection)


def test_a_stratum_without_enough_patients_is_refused(tmp_path):
    staged, sample = study(tmp_path)
    with pytest.raises(ValueError, match="needs"):
        pilot_selection(staged, sample[["note_id", "subject_id"]], sizes={"flagged": 10_000})


def test_compare_counts_agreement_and_lists_the_items_that_differ():
    a = labels(["A", "B", "C", "C", "unclear"], pending=[3])
    b = labels(["A", "B", "A", "C", "C"], also=[4])
    result = compare_labels(a, b)
    assert result["items"] == 5 and result["same_label_and_tick"] == 2
    assert [d["item_no"] for d in result["disagreements"]] == [3, 4, 5]
    assert result["disagreements"][1] == {"item_no": 4, "reader_a": "C", "reader_b": "C + A"}
    assert result["unclear"] == {"A": 1, "B": 0} and result["pending"] == {"A": 1, "B": 0}
    assert result["usable_for_type_a"] == 4


def test_compare_of_identical_labels_has_no_disagreement_and_kappa_one():
    a = labels(["A", "B", "C", "A", "C", "B"])
    result = compare_labels(a, a.copy())
    assert result["disagreements"] == [] and result["kappa_a_vs_not_a"] == 1.0


def test_labels_must_be_complete_and_for_exactly_the_pilot_items():
    items = set(range(1, 6))
    check_labels(labels(["A", "B", "C", "C", "A"]), items, "reader A")
    with pytest.raises(ValueError, match="no label"):
        check_labels(labels(["A", "B", "", "C", "A"]), items, "reader A")
    with pytest.raises(ValueError, match="exactly"):
        check_labels(labels(["A", "B", "C", "C"]), items, "reader A")


def test_sheet_export_and_compare_end_to_end(tmp_path, monkeypatch, capsys):
    staged, sample = study(tmp_path)
    assert run_tool(monkeypatch, tmp_path, "sheet") == 0
    out = capsys.readouterr().out
    assert "pilot sha256:" in out and "items: 20" in out
    folder = tmp_path / "audit"
    sheet = pd.read_csv(folder / pilot.SHEET_FILE, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    assert list(sheet.columns) == ["item_no", "exam_name", "report_text", "addendum_text", "label", "also_A", "comment"]
    assert len(sheet) == 20
    key = pd.read_parquet(folder / pilot.KEY_FILE)
    assert not set(key["note_id"]) & set(sample["note_id"])
    assert run_tool(monkeypatch, tmp_path, "sheet") == 1                       # never overwritten
    assert "never overwritten" in capsys.readouterr().out
    for reader, values in (("A", ["A"] * 10 + ["C"] * 10), ("B", ["A"] * 9 + ["C"] * 11)):
        filled = sheet.copy()
        filled["label"] = values
        filled["comment"] = ["pending" if i == 12 else "a private note" for i in range(20)]
        path = tmp_path / f"filled_{reader}.csv"
        filled.to_csv(path, index=False, encoding="utf-8-sig")
        assert run_tool(monkeypatch, tmp_path, "export", "--reader", reader, "--sheet", str(path)) == 0
        exported = pd.read_csv(folder / pilot.EXPORT_FILE.format(reader=reader), dtype=str, keep_default_na=False)
        assert list(exported.columns) == ["item_no", "label", "also_A", "pending"]
        assert "private" not in exported.to_csv() and "ADDENDUM" not in exported.to_csv()
        assert exported["pending"].eq("x").sum() == 1
    capsys.readouterr()
    assert run_tool(monkeypatch, tmp_path, "compare", "--labels-a", str(folder / pilot.EXPORT_FILE.format(reader="A")),
                    "--labels-b", str(folder / pilot.EXPORT_FILE.format(reader="B"))) == 0
    out = capsys.readouterr().out
    assert "same label and tick: 19 of 20" in out and "10: A / C" in out


def test_export_refuses_an_unfinished_sheet(tmp_path, monkeypatch, capsys):
    study(tmp_path)
    assert run_tool(monkeypatch, tmp_path, "sheet") == 0
    capsys.readouterr()
    path = tmp_path / "audit" / pilot.SHEET_FILE
    assert run_tool(monkeypatch, tmp_path, "export", "--reader", "A", "--sheet", str(path)) == 1
    assert "no label" in capsys.readouterr().out
