"""Synthetic tests for the audit tools (frame count and draw). No MIMIC data is used; the reading of the raw
notes is not exercised here (it reuses the code of tools/c7_rule_counts.py)."""

import importlib.util
import json
import re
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


def write_processed(folder: Path, n=4000, n_census=25, seed=3) -> list[str]:
    """dataset.parquet, subject_split.parquet and the census file of a synthetic study."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        kind = rng.choice(["flagged", "biopsy", "other"], p=[0.2, 0.1, 0.7])
        rows.append({
            "note_id": f"n{i}",
            "subject_id": f"s{rng.integers(0, n)}",
            "has_addendum": 1,
            "addendum_pathology_correlation": 1 if kind == "flagged" else 0,
            "main_exam_name": {"flagged": "US BREAST BIOPSY", "biopsy": "CT GUIDED LUNG BX", "other": "CHEST (PA AND LAT)"}[kind],
            "approx_exam_year": float(rng.integers(2008, 2021)),
            "text": f"report {i}",
        })
    data = pd.DataFrame(rows)
    # reports that must not be in the frame: no addendum, and not in the training split
    extra = data.iloc[:50].copy()
    extra["note_id"] = [f"x{i}" for i in range(50)]
    extra["subject_id"] = [f"t{i}" for i in range(50)]
    extra["has_addendum"] = 0
    outside = data.iloc[:50].copy()
    outside["note_id"] = [f"y{i}" for i in range(50)]
    outside["subject_id"] = [f"v{i}" for i in range(50)]
    data = pd.concat([data, extra, outside], ignore_index=True)
    data.to_parquet(folder / "dataset.parquet", index=False)
    split = pd.DataFrame({"subject_id": sorted(set(data["subject_id"]))})
    split["split"] = np.where(split["subject_id"].str.startswith("v"), "validation", "train")
    split.to_parquet(folder / "subject_split.parquet", index=False)
    census = list(data.loc[(data["main_exam_name"] == "CHEST (PA AND LAT)") & (data["has_addendum"] == 1)
                           & data["note_id"].str.startswith("n"), "note_id"].iloc[:n_census])
    counts.save_census(folder, census)
    return census


def test_load_train_frame_keeps_only_training_addenda(tmp_path):
    write_processed(tmp_path)
    frame = counts.load_train_frame(tmp_path)
    assert len(frame) == 4000
    assert list(frame.columns) == ["note_id", "subject_id", "type_a", "main_exam_name", "approx_exam_year"]
    assert frame["type_a"].isin([0, 1]).all()
    assert not frame["note_id"].str.startswith(("x", "y")).any()


def test_a_report_without_split_stops_the_frame(tmp_path):
    write_processed(tmp_path)
    split = pd.read_parquet(tmp_path / "subject_split.parquet")
    split.iloc[1:].to_parquet(tmp_path / "subject_split.parquet", index=False)
    with pytest.raises(RuntimeError, match="no split"):
        counts.load_train_frame(tmp_path)


def test_row_display_never_shows_a_count_of_1_to_9():
    rng = np.random.default_rng(1)
    for _ in range(300):
        values = {"early": int(rng.integers(0, 40)), "late": int(rng.integers(0, 40)), "unknown": int(rng.integers(0, 12))}
        shown = counts.row_display(values)
        for v in shown.values():
            assert isinstance(v, str) or not (1 <= v <= 9)
        if any(1 <= v <= 9 for v in values.values()):
            assert all(shown[k] == "hidden" for k in values)     # the hidden cell cannot be calculated from the others
        else:
            assert all(shown[k] == (v if v else 0) for k, v in values.items())


def test_printed_tables_contain_no_small_number():
    table = pd.DataFrame({"early": [30, 5, 120, 12], "late": [40, 60, 130, 13], "unknown": [0, 0, 0, 0]},
                         index=["flagged", "unflagged_biopsy", "unflagged_other", "census"])
    text = counts.table_text(table)
    assert "hidden" in text
    assert not re.search(r"(?<![\d.])[1-9](?![\d.])", text.replace("unflagged", "").replace("hidden", ""))


def test_plan_text_does_not_reveal_a_small_cell():
    from addenda.audit_frame import plan_allocation
    available = {(s, p): 500 for s in ("flagged", "unflagged_biopsy", "unflagged_other") for p in ("early", "late")}
    available[("unflagged_biopsy", "early")] = 7
    plan = plan_allocation(available)["plan"]
    text = counts.plan_text(plan, available)
    assert "reallocated" in text and "93" not in text and not re.search(r"(?<!\d)7(?!\d)", text)


def test_draw_all_is_deterministic_and_the_seal_depends_on_the_guideline(tmp_path):
    write_processed(tmp_path)
    a = draw.draw_all(tmp_path, "g1")
    b = draw.draw_all(tmp_path, "g1")
    pd.testing.assert_frame_equal(a["sample"], b["sample"])
    assert a["seal"] == b["seal"] != draw.draw_all(tmp_path, "g2")["seal"]
    sample = a["sample"]
    main = sample.loc[~sample["stratum"].eq("census")]
    assert not main.duplicated(["stratum", "period", "subject_id"]).any()
    assert len(sample) == 450 + 25 and int(sample["second_reader"].sum()) == 60


def test_draw_all_needs_the_census_file_and_stops_if_a_target_cannot_be_reached(tmp_path):
    write_processed(tmp_path, n=4000)
    (tmp_path / "audit" / counts.CENSUS_FILE).unlink()
    with pytest.raises(RuntimeError, match="census"):
        draw.draw_all(tmp_path, "g")
    folder = tmp_path / "small"
    folder.mkdir()
    write_processed(folder, n=300, n_census=5)
    with pytest.raises(RuntimeError, match="targets"):
        draw.draw_all(folder, "g")


def test_repo_seal_has_no_id_and_no_small_integer(tmp_path):
    write_processed(tmp_path)
    result = draw.draw_all(tmp_path, "g")
    seal = draw.repo_seal(result, "g")
    text = json.dumps(seal)
    assert not any(note in text for note in result["sample"]["note_id"].head(50))
    assert seal["sample_sha256"] == result["seal"] and seal["second_reader_items"] == 60
    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)
        else:
            yield x
    assert not any(isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 9 for v in walk(seal))


def test_written_files_hide_identifiers_from_the_readers(tmp_path):
    write_processed(tmp_path)
    result = draw.draw_all(tmp_path, "g")
    ids = result["sample"]["note_id"]
    texts = (pd.Series("EXAM", index=ids), pd.Series("REPORT", index=ids), pd.Series("ADDENDUM", index=ids))
    folder = tmp_path / "audit"
    draw.write_outputs(folder, result, draw.repo_seal(result, "g"), texts)
    first = pd.read_csv(folder / draw.SHEET_NAMES[1], encoding="utf-8-sig")
    second = pd.read_csv(folder / draw.SHEET_NAMES[2], encoding="utf-8-sig")
    assert len(first) == 475 and len(second) == 60
    for sheet in (first, second):
        assert list(sheet.columns) == ["item_no", "exam_name", "report_text", "addendum_text", "label", "also_A", "comment"]
        assert not sheet.astype(str).apply(lambda col: col.str.contains(r"^n\d+$")).any().any()
    key = pd.read_parquet(folder / draw.KEY_NAME)
    assert {"note_id", "stratum", "period", "weight", "read_order", "second_reader"} <= set(key.columns)
    assert json.loads((folder / draw.SEAL_NAME).read_text())["sample_sha256"] == result["seal"]


def run_main(monkeypatch, tmp_path, *argv):
    monkeypatch.setattr(draw, "load_config", lambda: SimpleNamespace(processed=tmp_path))
    monkeypatch.setattr(sys, "argv", ["audit_draw_sample.py", *argv])
    return draw.main()


def test_dry_run_writes_nothing_and_a_sealed_sample_is_never_drawn_again(tmp_path, monkeypatch, capsys):
    write_processed(tmp_path)
    guideline = tmp_path / "guideline.md"
    guideline.write_text("the guideline", encoding="utf-8")
    seal_file = tmp_path / "audit" / draw.SEAL_NAME
    before = sorted(p.name for p in (tmp_path / "audit").iterdir())
    assert run_main(monkeypatch, tmp_path, "--guideline", str(guideline), "--dry-run") == 0
    assert "nothing was read or written" in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "audit").iterdir()) == before
    seal_file.write_text("{}", encoding="utf-8")
    assert run_main(monkeypatch, tmp_path, "--guideline", str(guideline)) == 1
    assert "already drawn and sealed" in capsys.readouterr().out
    assert run_main(monkeypatch, tmp_path, "--guideline", str(tmp_path / "missing.md")) == 1


def test_the_audit_seed_is_a_project_constant_not_the_per_person_seed():
    text = (ROOT / "src" / "addenda" / "audit_frame.py").read_text(encoding="utf-8")
    assert "AUDIT_SEED = " in text and "cfg.seed" not in text and "load_config" not in text


def fake_build(tmp_path, frame, discordan_ids):
    """A stand-in for the build module: a small radiology file and the links of the synthetic study."""
    rows = []
    for note_id in frame["note_id"]:
        text = "pathology is concordant" if note_id in discordan_ids else "comparison made with the prior study"
        rows.append({"note_id": "a" + note_id, "note_type": "AR", "text": text if note_id not in discordan_ids else "result discordant, see note"})
        rows.append({"note_id": note_id, "note_type": "RR", "text": "the original report"})
    path = tmp_path / "radiology.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    valid = pd.DataFrame({"parent_id": frame["note_id"], "addendum_id": "a" + frame["note_id"]})
    return SimpleNamespace(RADIOLOGY=path, read_detail=lambda: (None, None, None), validate_links=lambda pairs: (valid, None, None))


def test_the_census_is_found_from_the_addendum_text_and_only_ids_are_kept(tmp_path):
    census = write_processed(tmp_path)
    frame = counts.load_train_frame(tmp_path)
    build = fake_build(tmp_path, frame, set(census))
    # a flagged addendum with the word must not enter the census (the census is 'not matched by the rule')
    found = counts.find_census(build, frame)
    assert found == sorted(census)


def test_texts_of_the_sample_come_from_the_dataset_and_the_addendum_notes(tmp_path):
    census = write_processed(tmp_path)
    frame = counts.load_train_frame(tmp_path)
    build = fake_build(tmp_path, frame, set(census))
    result = draw.draw_all(tmp_path, "g")
    exam, report, addendum = draw.read_texts(build, tmp_path, result["sample"])
    assert len(exam) == len(report) == len(addendum) == 475
    assert (report.str.startswith("report ")).all()
    assert addendum.isin(["comparison made with the prior study", "result discordant, see note"]).all()
    assert (addendum[list(census)] == "result discordant, see note").all()


def test_a_sampled_item_without_addendum_text_stops_the_run(tmp_path):
    census = write_processed(tmp_path)
    frame = counts.load_train_frame(tmp_path)
    build = fake_build(tmp_path, frame.iloc[:-1000], set(census))     # the addenda of 1000 reports are missing
    build.validate_links = lambda pairs: (pd.DataFrame({"parent_id": frame["note_id"], "addendum_id": "a" + frame["note_id"]}), None, None)
    result = draw.draw_all(tmp_path, "g")
    with pytest.raises(RuntimeError, match="no report or no addendum"):
        draw.read_texts(build, tmp_path, result["sample"])


def test_a_sampled_report_with_two_addenda_stops_the_run(tmp_path):
    census = write_processed(tmp_path)
    frame = counts.load_train_frame(tmp_path)
    build = fake_build(tmp_path, frame, set(census))
    result = draw.draw_all(tmp_path, "g")
    first = result["sample"]["note_id"].iloc[0]
    links = pd.DataFrame({"parent_id": [*frame["note_id"], first],
                          "addendum_id": [*("a" + frame["note_id"]), "a-extra"]})
    build.validate_links = lambda pairs: (links, None, None)
    with pytest.raises(RuntimeError, match="more than one addendum"):
        draw.read_texts(build, tmp_path, result["sample"])


def test_the_guideline_hash_ignores_windows_line_endings(tmp_path):
    unix = tmp_path / "unix.md"
    windows = tmp_path / "windows.md"
    other = tmp_path / "other.md"
    unix.write_bytes(b"line one\nline two\n")
    windows.write_bytes(b"line one\r\nline two\r\n")
    other.write_bytes(b"line one\nline 2\n")
    assert draw.file_sha256(unix) == draw.file_sha256(windows)
    assert draw.file_sha256(other) != draw.file_sha256(unix)