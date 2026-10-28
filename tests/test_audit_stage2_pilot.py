import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from addenda.audit_markers import (
    NO_ADDENDUM,
    PILOT2_SIZES,
    assign_strata2,
    check_pilot_answers,
    compare_pilot2,
    draw_stage2,
    normalise_answers,
    pilot2_hash,
    pilot2_selection,
)
from addenda.text import RULES_VERSION
from addenda.text_features import TEXT_FEATURES_VERSION

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"


def load_tool(name):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pilot_tool = load_tool("audit_stage2_pilot")

TEXTS = {"announced": "An addendum will follow when the outside films arrive.", "mention": "See the addendum.",
         "plain": "No acute process."}


def make_frame(n=20_000, seed=5):
    rng = np.random.default_rng(seed)
    has_addendum = (rng.random(n) < 0.3).astype(int)
    announced = (rng.random(n) < 0.02).astype(int)
    return pd.DataFrame({
        "note_id": [f"n{i}" for i in range(n)],
        "subject_id": [f"s{rng.integers(0, n // 3)}" for _ in range(n)],
        "has_addendum": has_addendum,
        "has_unplanned_addendum": (has_addendum * (rng.random(n) < 0.8)).astype(int),
        "marker_announced": announced,
        "marker_comparison_pending": (rng.random(n) < 0.03).astype(int),
        "marker_birads0": (rng.random(n) < 0.02).astype(int),
        "marker_prior_retrieval": (rng.random(n) < 0.01).astype(int),
        "mention": np.maximum(announced, (rng.random(n) < 0.02).astype(int)),
    })


def selection():
    staged = assign_strata2(make_frame())
    sample, _ = draw_stage2(staged)
    return staged, sample, pilot2_selection(staged, sample)


def answers(chosen, q1="yes", q2="yes"):
    return normalise_answers(pd.DataFrame({"item_no": chosen["item_no"], "q1_announced": q1,
                                           "q2_planned": np.where(chosen["has_addendum"].eq(1), q2, "")}))


def test_pilot_items_are_outside_the_sample_and_one_per_patient():
    staged, sample, chosen = selection()
    assert len(chosen) == sum(PILOT2_SIZES.values())
    assert chosen["stratum"].value_counts().to_dict() == PILOT2_SIZES
    assert not chosen["note_id"].isin(sample["note_id"]).any()
    assert not chosen["subject_id"].isin(sample["subject_id"]).any()
    assert chosen["subject_id"].is_unique
    assert chosen["item_no"].tolist() == list(range(1, len(chosen) + 1))


def test_pilot_is_reproducible_and_the_hash_checks_it():
    staged, sample, first = selection()
    second = pilot2_selection(staged.sample(frac=1, random_state=2).reset_index(drop=True), sample)
    pd.testing.assert_frame_equal(first, second)
    assert pilot2_hash(first) == pilot2_hash(second)
    assert pilot2_hash(first) != pilot2_hash(first.assign(item_no=first["item_no"][::-1].to_numpy()))


def test_a_pilot_that_cannot_be_filled_stops():
    staged, sample, _ = selection()
    with pytest.raises(ValueError, match="patients are left"):
        pilot2_selection(staged, sample, sizes={"announced": 10_000})


def test_compare_counts_agreement_and_lists_disagreements():
    staged, sample, chosen = selection()
    a = answers(chosen)
    b = answers(chosen)
    b.loc[0, "q1_announced"] = "no"
    result = compare_pilot2(a, b, chosen)
    assert result["q1_announced"]["same_answer"] == len(chosen) - 1
    assert [d["item_no"] for d in result["disagreements"]] == [int(a.loc[0, "item_no"])]
    assert result["q2_planned"]["answered_by_both"] == int(chosen["has_addendum"].sum())


def test_unfinished_or_wrong_pilot_answers_are_refused():
    staged, sample, chosen = selection()
    a = answers(chosen)
    blank = a.copy()
    blank.loc[0, "q1_announced"] = ""
    with pytest.raises(ValueError, match="not answered"):
        check_pilot_answers(blank, chosen, "reader 1")
    with pytest.raises(ValueError, match="exactly the pilot items"):
        check_pilot_answers(a.iloc[1:], chosen, "reader 1")
    stray = a.copy()
    without = chosen.loc[chosen["has_addendum"].eq(0), "item_no"]
    if len(without):
        stray.loc[stray["item_no"].eq(without.iloc[0]), "q2_planned"] = "yes"
        with pytest.raises(ValueError, match="without an addendum"):
            check_pilot_answers(stray, chosen, "reader 1")


def write_processed(folder: Path, n=6000, seed=4) -> None:
    rng = np.random.default_rng(seed)
    kind = rng.choice(["announced", "mention", "plain"], p=[0.08, 0.05, 0.87], size=n)
    has_addendum = (rng.random(n) < 0.35).astype(int)
    note_ids = [f"n{i}" for i in range(n)]
    subjects = [f"s{rng.integers(0, n // 2)}" for _ in range(n)]
    pd.DataFrame({"note_id": note_ids, "subject_id": subjects, "has_addendum": has_addendum,
                  "has_unplanned_addendum": (has_addendum * (rng.random(n) < 0.85)).astype(int),
                  "main_exam_name": "CHEST (PA AND LAT)"}).to_parquet(folder / "dataset.parquet", index=False)
    pd.DataFrame({"subject_id": sorted(set(subjects)), "split": "train"}).to_parquet(folder / "subject_split.parquet", index=False)
    pd.DataFrame({"note_id": note_ids, "text_rule": "R1", "rules_version": RULES_VERSION,
                  "text_features_version": TEXT_FEATURES_VERSION, "provisional": 0,
                  "marker_announced": (kind == "announced").astype(int),
                  "marker_comparison_pending": (rng.random(n) < 0.06).astype(int),
                  "marker_birads0": (rng.random(n) < 0.04).astype(int),
                  "marker_prior_retrieval": (rng.random(n) < 0.02).astype(int)}
                 ).to_parquet(folder / "text_features_R1.parquet", index=False)
    pd.DataFrame({"note_id": note_ids, "text_clean": [TEXTS[k] for k in kind], "addendum_only_report": False,
                  "cleaning_rule": "R1"}).to_parquet(folder / "text_clean.parquet", index=False)
    parents = [i for i, h in zip(note_ids, has_addendum) if h]
    pd.DataFrame([{"note_id": "a" + p, "note_type": "AR", "text": "Outside films reviewed."} for p in parents]
                 ).to_csv(folder / "radiology.csv", index=False)
    pd.DataFrame({"parent_id": parents, "addendum_id": ["a" + p for p in parents]}).to_parquet(folder / "links.parquet", index=False)


def run(monkeypatch, folder, *argv):
    links = pd.read_parquet(folder / "links.parquet")
    build = SimpleNamespace(RADIOLOGY=folder / "radiology.csv", read_detail=lambda: (None, None, None),
                            validate_links=lambda pairs: (links, None, None), set_large_csv_limit=lambda: None)
    monkeypatch.setattr(pilot_tool, "load_config", lambda: SimpleNamespace(processed=folder))
    monkeypatch.setattr(pilot_tool.counts, "load_build_module", lambda: build)
    monkeypatch.setattr(sys, "argv", ["audit_stage2_pilot.py", *argv])
    return pilot_tool.main()


def read_sheet(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)


def fill_q1(folder: Path, q1="yes") -> Path:
    path = folder / pilot_tool.SHEET_Q1_NAME
    sheet = read_sheet(path)
    sheet["q1_announced"] = q1
    sheet.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def fill(path: Path):
    sheet = read_sheet(path)
    sheet["q2_planned"] = np.where(sheet["addendum_text"].eq(NO_ADDENDUM), "", "yes")
    sheet.to_csv(path, index=False, encoding="utf-8-sig")


def test_pilot_tool_round(tmp_path, monkeypatch, capsys):
    write_processed(tmp_path)
    assert run(monkeypatch, tmp_path, "sheet", "--part", "q1") == 0
    out = capsys.readouterr().out
    assert "pilot hash" in out
    assert run(monkeypatch, tmp_path, "sheet", "--part", "q1") == 1
    folder = tmp_path / "audit_stage2" / "pilot"
    q1_sheet = read_sheet(folder / pilot_tool.SHEET_Q1_NAME)
    assert list(q1_sheet.columns) == ["task", "item_no", "exam_name", "report_text", "q1_announced", "comment"]
    assert run(monkeypatch, tmp_path, "sheet", "--part", "q2") == 1
    assert "no q1 answer yet" in capsys.readouterr().out
    fill_q1(folder)
    assert run(monkeypatch, tmp_path, "sheet", "--part", "q2") == 0
    sheet = folder / pilot_tool.SHEET_NAME
    assert (read_sheet(sheet)["q1_announced"] == "yes").all()
    fill(sheet)
    assert run(monkeypatch, tmp_path, "export", "--reader", "joao", "--sheet", str(sheet)) == 0
    exported_first = folder / pilot_tool.EXPORT_FILE.format(reader="joao")
    # the second reader works on another computer: the same two parts with other answers
    other = tmp_path / "other"
    other.mkdir()
    for name in ("dataset.parquet", "subject_split.parquet", "text_features_R1.parquet", "text_clean.parquet", "radiology.csv",
                 "links.parquet"):
        (other / name).write_bytes((tmp_path / name).read_bytes())
    assert run(monkeypatch, other, "sheet", "--part", "q1") == 0
    other_folder = other / "audit_stage2" / "pilot"
    fill_q1(other_folder, q1="no")
    assert run(monkeypatch, other, "sheet", "--part", "q2") == 0
    second = other_folder / pilot_tool.SHEET_NAME
    fill(second)
    assert run(monkeypatch, other, "export", "--reader", "ben", "--sheet", str(second)) == 0
    exported_second = other_folder / pilot_tool.EXPORT_FILE.format(reader="ben")
    assert list(pd.read_csv(exported_second).columns) == ["item_no", "q1_announced", "q2_planned"]
    capsys.readouterr()
    assert run(monkeypatch, tmp_path, "compare", "--first", str(exported_first), "--second", str(exported_second)) == 0
    out = capsys.readouterr().out
    assert "q1_announced: same answer 0 of 20" in out
    result = json.loads((folder / pilot_tool.RESULT_NAME).read_text(encoding="utf-8"))
    assert len(result["disagreements"]) == 20
    items = pd.read_parquet(folder / pilot_tool.SELECTION_NAME)
    assert not any(n in out for n in items["note_id"])


def test_pilot_q1_cannot_change_once_the_addendum_was_shown(tmp_path, monkeypatch, capsys):
    write_processed(tmp_path)
    assert run(monkeypatch, tmp_path, "sheet", "--part", "q1") == 0
    folder = tmp_path / "audit_stage2" / "pilot"
    q1_path = fill_q1(folder, q1="no")
    assert run(monkeypatch, tmp_path, "sheet", "--part", "q2") == 0
    assert (q1_path.stat().st_mode & 0o222) == 0
    sheet = folder / pilot_tool.SHEET_NAME
    fill(sheet)
    changed = read_sheet(sheet)
    changed.loc[0, "q1_announced"] = "yes"
    changed.to_csv(sheet, index=False, encoding="utf-8-sig")
    capsys.readouterr()
    assert run(monkeypatch, tmp_path, "export", "--reader", "joao", "--sheet", str(sheet)) == 1
    assert "changed after the addendum was shown" in capsys.readouterr().out
