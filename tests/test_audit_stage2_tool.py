import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from addenda.audit_markers import NO_ADDENDUM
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


tool = load_tool("audit_stage2")

TEXTS = {
    "announced": "Findings stable. An addendum will follow when the outside films arrive.",
    "mention": "Findings stable. See the addendum.",
    "plain": "Findings stable. No acute process.",
}


def write_processed(folder: Path, n=6000, seed=4) -> None:
    rng = np.random.default_rng(seed)
    kind = rng.choice(["announced", "mention", "plain"], p=[0.08, 0.05, 0.87], size=n)
    has_addendum = (rng.random(n) < 0.35).astype(int)
    c1 = has_addendum * (rng.random(n) < 0.85)
    note_ids = [f"n{i}" for i in range(n)]
    subjects = [f"s{rng.integers(0, n // 2)}" for _ in range(n)]
    pd.DataFrame({"note_id": note_ids, "subject_id": subjects, "has_addendum": has_addendum,
                  "has_unplanned_addendum": c1.astype(int), "main_exam_name": "CHEST (PA AND LAT)",
                  "text": "raw report"}).to_parquet(folder / "dataset.parquet", index=False)
    pd.DataFrame({"subject_id": sorted(set(subjects)), "split": "train"}).to_parquet(folder / "subject_split.parquet", index=False)
    pd.DataFrame({
        "note_id": note_ids, "text_rule": "R1", "rules_version": RULES_VERSION,
        "text_features_version": TEXT_FEATURES_VERSION, "provisional": 0,
        "marker_announced": (kind == "announced").astype(int),
        "marker_comparison_pending": (rng.random(n) < 0.06).astype(int),
        "marker_birads0": (rng.random(n) < 0.04).astype(int),
        "marker_prior_retrieval": (rng.random(n) < 0.02).astype(int),
    }).to_parquet(folder / "text_features_R1.parquet", index=False)
    pd.DataFrame({"note_id": note_ids, "text_clean": [TEXTS[k] for k in kind], "addendum_only_report": False,
                  "text_n_words_clean": 6, "rules_version": RULES_VERSION, "cleaning_rule": "R1"}
                 ).to_parquet(folder / "text_clean.parquet", index=False)
    parents = [i for i, h in zip(note_ids, has_addendum) if h]
    rows = [{"note_id": "a" + p, "note_type": "AR", "text": "Comparison with the outside films: stable."} for p in parents]
    pd.DataFrame(rows).to_csv(folder / "radiology.csv", index=False)
    pd.DataFrame({"parent_id": parents, "addendum_id": ["a" + p for p in parents]}).to_parquet(folder / "links.parquet", index=False)


def fake_build(folder: Path):
    links = pd.read_parquet(folder / "links.parquet")
    return SimpleNamespace(RADIOLOGY=folder / "radiology.csv", read_detail=lambda: (None, None, None),
                           validate_links=lambda pairs: (links, None, None), set_large_csv_limit=lambda: None)


def run(monkeypatch, folder, *argv):
    monkeypatch.setattr(tool, "load_config", lambda: SimpleNamespace(processed=folder))
    monkeypatch.setattr(tool.counts, "load_build_module", lambda: fake_build(folder))
    monkeypatch.setattr(sys, "argv", ["audit_stage2.py", *argv])
    return tool.main()


@pytest.fixture
def study(tmp_path, monkeypatch):
    write_processed(tmp_path)
    guideline = tmp_path / "guideline_stage2.md"
    guideline.write_text("stage 2 guideline\n", encoding="utf-8")
    seal = tmp_path / "repo_seal.json"
    assert run(monkeypatch, tmp_path, "draw", "--guideline", str(guideline), "--repo-seal", str(seal)) == 0
    return tmp_path, guideline, seal


def fill(path: Path, answer_q1="yes", answer_q2="yes", stop=None):
    sheet = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    for i in sheet.index:
        if stop is not None and i >= stop:
            break
        sheet.loc[i, "q1_announced"] = answer_q1
        if sheet.loc[i, "addendum_text"] != NO_ADDENDUM:
            sheet.loc[i, "q2_planned"] = answer_q2
    sheet.to_csv(path, index=False, encoding="utf-8-sig")


def test_counts_finds_the_mentions_once_and_passes(tmp_path, monkeypatch, capsys):
    write_processed(tmp_path)
    assert run(monkeypatch, tmp_path, "counts") == 0
    assert "PASS" in capsys.readouterr().out
    cached = pd.read_parquet(tmp_path / tool.FOLDER / tool.MENTION_FILE)
    assert set(cached.columns) == {"note_id", "kind"}
    frame = tool.load_frame(tmp_path)
    mention = set(frame.loc[frame["mention"].eq(1), "note_id"])
    announced = set(frame.loc[frame["marker_announced"].eq(1), "note_id"])
    assert announced <= mention


def test_dry_run_reproduces_the_seal_and_a_second_draw_is_refused(study, monkeypatch, capsys):
    folder, guideline, seal = study
    sealed = json.loads(seal.read_text(encoding="utf-8"))
    capsys.readouterr()
    assert run(monkeypatch, folder, "draw", "--guideline", str(guideline), "--dry-run") == 0
    assert sealed["sample_sha256"] in capsys.readouterr().out
    assert run(monkeypatch, folder, "draw", "--guideline", str(guideline), "--repo-seal", str(seal)) == 1
    assert sealed["items_in_sample"] == 180 and sealed["second_readings"] == 60
    text = seal.read_text(encoding="utf-8")
    assert '"n' not in text.replace('"note"', "")


def test_full_round_with_three_readers(study, monkeypatch, capsys):
    folder, guideline, seal = study
    for role in ("P", "A", "B"):
        assert run(monkeypatch, folder, "sheets", "--role", role, "--guideline", str(guideline)) == 0
    assert run(monkeypatch, folder, "sheets", "--role", "P", "--guideline", str(guideline)) == 1
    sheets = {r: folder / tool.FOLDER / tool.SHEET_FILE.format(role=r) for r in ("P", "A", "B")}
    for path in sheets.values():
        fill(path)
    for role, path in sheets.items():
        assert run(monkeypatch, folder, "export", "--role", role, "--sheet", str(path)) == 0
    exported = {r: folder / tool.FOLDER / tool.EXPORT_FILE.format(role=r) for r in ("P", "A", "B")}
    for path in exported.values():
        assert list(pd.read_csv(path).columns) == ["task", "item_no", "q1_announced", "q2_planned"]
    summary = folder / "summary.json"
    capsys.readouterr()
    assert run(monkeypatch, folder, "analyse", "--guideline", str(guideline), "--primary", str(exported["P"]),
               "--second-a", str(exported["A"]), "--second-b", str(exported["B"]), "--reps", "100",
               "--repo-summary", str(summary)) == 0
    data = json.loads(summary.read_text(encoding="utf-8"))
    assert data["announcement_precision"]["estimate"] == 1.0 and data["announcement_target_met"] is True
    assert data["agreement"]["q1"]["kappa"] is None or data["agreement"]["q1"]["percent_agreement"] == 1.0

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)
        else:
            yield x
    assert not any(isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 9 for v in walk(data))
    key = pd.read_parquet(folder / tool.FOLDER / tool.KEY_NAME)
    text = summary.read_text(encoding="utf-8")
    assert not any(f'"{n}"' in text for n in key["note_id"])


def test_a_changed_guideline_or_key_is_refused(study, monkeypatch, capsys):
    folder, guideline, seal = study
    other = folder / "other.md"
    other.write_text("changed\n", encoding="utf-8")
    assert run(monkeypatch, folder, "sheets", "--role", "P", "--guideline", str(other)) == 1
    assert "differs from the sealed" in capsys.readouterr().out
    key_path = folder / tool.FOLDER / tool.KEY_NAME
    key = pd.read_parquet(key_path)
    key.loc[0, "read_order"], key.loc[1, "read_order"] = key.loc[1, "read_order"], key.loc[0, "read_order"]
    key.to_parquet(key_path, index=False)
    assert run(monkeypatch, folder, "sheets", "--role", "P", "--guideline", str(guideline)) == 1
    assert "differs from the sealed sample" in capsys.readouterr().out


def test_an_unfinished_primary_reading_needs_allow_partial(study, monkeypatch, capsys):
    folder, guideline, seal = study
    assert run(monkeypatch, folder, "sheets", "--role", "P", "--guideline", str(guideline)) == 0
    sheet = folder / tool.FOLDER / tool.SHEET_FILE.format(role="P")
    fill(sheet, stop=90)
    assert run(monkeypatch, folder, "export", "--role", "P", "--sheet", str(sheet)) == 0
    exported = folder / tool.FOLDER / tool.EXPORT_FILE.format(role="P")
    summary = folder / "summary.json"
    assert run(monkeypatch, folder, "analyse", "--guideline", str(guideline), "--primary", str(exported), "--reps", "0",
               "--repo-summary", str(summary)) == 1
    assert "not answered" in capsys.readouterr().out
    assert run(monkeypatch, folder, "analyse", "--guideline", str(guideline), "--primary", str(exported), "--reps", "0",
               "--allow-partial", "--repo-summary", str(summary)) == 0
    data = json.loads(summary.read_text(encoding="utf-8"))
    assert data["items_read"] == 90 and data["reading_complete"] is False


def test_the_sheet_shows_the_cleaned_text_and_marks_missing_addenda(study, monkeypatch):
    folder, guideline, seal = study
    assert run(monkeypatch, folder, "sheets", "--role", "P", "--guideline", str(guideline)) == 0
    sheet = pd.read_csv(folder / tool.FOLDER / tool.SHEET_FILE.format(role="P"), dtype=str, encoding="utf-8-sig",
                        keep_default_na=False)
    assert set(sheet["report_text"]) <= set(TEXTS.values())
    key = pd.read_parquet(folder / tool.FOLDER / tool.KEY_NAME).sort_values("read_order")
    without = key["has_addendum"].eq(0).to_numpy()
    assert (sheet.loc[without, "addendum_text"] == "(no linked addendum)").all()
    assert not sheet.columns.isin(["stratum", "note_id", "subject_id"]).any()
