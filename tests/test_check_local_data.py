import importlib.util
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from addenda.fairness_groups import FAIRNESS_GROUPS_VERSION
from addenda.features import FEATURES_VERSION
from addenda.outcomes import C3_OUTCOME_VERSION, OUTCOMES_VERSION
from addenda.relative_length import RELATIVE_LENGTH_VERSION
from addenda.sections import SECTIONS_VERSION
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


tool = load_tool("check_local_data")

N = 50
SPLITS = {"train": 35, "validation": 8, "test": 7}
ROLES = {"key": ["note_id", "subject_id"], "outcome": ["has_addendum"], "excluded": ["text"]}


def write(path: Path, frame: pd.DataFrame) -> None:
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)


def summaries(version="1.1.7-B-reviewed"):
    build = {"script_version": version, "dataset": {"eligible_rows": N}, "column_roles": ROLES}
    split = {"script_version": version, "status": "passed", "overall": {"manifest_subjects": N},
             "partitions": {k: {"reports": v} for k, v in SPLITS.items()}}
    return build, split


def make_world(tmp_path: Path):
    processed, results = tmp_path / "processed", tmp_path / "results"
    processed.mkdir()
    results.mkdir()
    ids = [f"n{i}" for i in range(N)]
    write(processed / "dataset.parquet", pd.DataFrame({"note_id": ids, "subject_id": [f"s{i}" for i in range(N)],
                                                       "has_addendum": 0, "text": "x"}))
    write(processed / "subject_split.parquet", pd.DataFrame({"subject_id": [f"s{i}" for i in range(N)], "split": "train"}))
    build, split = summaries()
    for folder in (processed, results):
        (folder / "build_summary.json").write_text(json.dumps(build), encoding="utf-8")
        (folder / "split_summary.json").write_text(json.dumps(split), encoding="utf-8")
    for rule, name in (("R1", "text_clean.parquet"), ("R2", "text_clean_R2.parquet")):
        write(processed / name, pd.DataFrame({"note_id": ids, "text_clean": "x", "rules_version": RULES_VERSION,
                                              "cleaning_rule": rule}))
        write(processed / f"text_features_{rule}.parquet", pd.DataFrame({
            "note_id": ids, "text_rule": rule, "rules_version": RULES_VERSION, "sections_version": SECTIONS_VERSION,
            "text_features_version": TEXT_FEATURES_VERSION, "relative_length_version": RELATIVE_LENGTH_VERSION,
            "provisional": pd.Series([0] * N, dtype="int8")}))
        (processed / f"relative_length_lookup_{rule}.json").write_text(
            json.dumps({"version": RELATIVE_LENGTH_VERSION}), encoding="utf-8")
        write(processed / f"outcome_c3_{rule}.parquet", pd.DataFrame({
            "note_id": ids, "text_rule": rule, "rules_version": RULES_VERSION,
            "text_features_version": TEXT_FEATURES_VERSION, "outcomes_version": OUTCOMES_VERSION,
            "c3_outcome_version": C3_OUTCOME_VERSION}))
    write(processed / "time_features.parquet", pd.DataFrame({"note_id": ids, "features_version": FEATURES_VERSION}))
    write(processed / "fairness_groups.parquet", pd.DataFrame({"note_id": ids, "fairness_groups_version": FAIRNESS_GROUPS_VERSION}))
    base = 1_700_000_000
    order = ["dataset.parquet", "subject_split.parquet", "text_clean.parquet", "text_clean_R2.parquet",
             "text_features_R1.parquet", "text_features_R2.parquet", "time_features.parquet",
             "outcome_c3_R1.parquet", "outcome_c3_R2.parquet", "fairness_groups.parquet"]
    for i, name in enumerate(order):
        os.utime(processed / name, (base + 100 * i, base + 100 * i))
    return processed, results


def statuses(processed, results):
    return {(r.step, r.item): r.status for r in tool.collect(processed, results)}


def test_a_current_folder_passes_and_needs_no_rerun(tmp_path):
    processed, results = make_world(tmp_path)
    found = tool.collect(processed, results)
    assert all(r.status == tool.OK for r in found), [(r.item, r.detail) for r in found if r.status != tool.OK]
    assert tool.plan(found) == []


def test_an_old_cleaning_version_reruns_its_chain_only(tmp_path):
    processed, results = make_world(tmp_path)
    write(processed / "text_clean.parquet", pd.DataFrame({"note_id": [f"n{i}" for i in range(N)], "text_clean": "x",
                                                          "rules_version": "C1-v2.2", "cleaning_rule": "R1"}))
    os.utime(processed / "text_clean.parquet", (1_700_000_150, 1_700_000_150))
    found = tool.collect(processed, results)
    bad = [r for r in found if r.status != tool.OK]
    assert any(r.item == "text_clean.parquet" and "C1-v2.2" in r.detail for r in bad)
    assert tool.plan(found) == ["03R1", "04", "08R1", "08cmp", "10R1"]


def test_an_old_build_reruns_everything(tmp_path):
    processed, results = make_world(tmp_path)
    build, _ = summaries("1.1.6-B-reviewed")
    (processed / "build_summary.json").write_text(json.dumps(build), encoding="utf-8")
    found = tool.collect(processed, results)
    assert statuses(processed, results)[("01", "dataset.parquet")] == tool.OUTDATED
    assert tool.plan(found) == list(tool.STEPS)


def test_missing_files_are_reported_and_planned(tmp_path):
    processed, results = make_world(tmp_path)
    (processed / "time_features.parquet").unlink()
    (processed / "outcome_c3_R2.parquet").unlink()
    found = tool.collect(processed, results)
    s = {(r.step, r.item): r.status for r in found}
    assert s[("09", "time_features.parquet")] == tool.MISSING
    assert s[("10R2", "outcome_c3_R2.parquet")] == tool.MISSING
    assert tool.plan(found) == ["09", "10R2"]


def test_provisional_features_and_wrong_row_count_are_outdated(tmp_path):
    processed, results = make_world(tmp_path)
    frame = pd.read_parquet(processed / "text_features_R2.parquet").iloc[:-1]
    frame["provisional"] = frame["provisional"].astype("int8") + 1
    write(processed / "text_features_R2.parquet", frame)
    os.utime(processed / "text_features_R2.parquet", (1_700_000_500, 1_700_000_500))
    r = [x for x in tool.collect(processed, results) if x.item == "text_features_R2.parquet"][0]
    assert r.status == tool.OUTDATED
    assert "provisional = 1" in r.detail and "rows" in r.detail


def test_a_file_older_than_its_input_is_outdated(tmp_path):
    processed, results = make_world(tmp_path)
    os.utime(processed / "dataset.parquet", (1_800_000_000, 1_800_000_000))
    found = tool.collect(processed, results)
    older = [r for r in found if "older than its input" in r.detail]
    assert {r.item for r in older} >= {"subject_split.parquet", "text_clean.parquet", "time_features.parquet"}
    assert tool.plan(found)[0] == "02"


def test_main_returns_the_status_and_prints_the_plan(tmp_path, capsys, monkeypatch):
    processed, results = make_world(tmp_path)
    monkeypatch.setattr(tool, "REPO_ROOT", tmp_path)
    assert tool.main(["--processed", str(processed)]) == 0
    assert "ALL LOCAL FILES ARE CURRENT" in capsys.readouterr().out
    (processed / "text_clean_R2.parquet").unlink()
    assert tool.main(["--processed", str(processed)]) == 1
    out = capsys.readouterr().out
    assert "03_clean_text.py" in out and "git --no-pager diff --stat results/" in out


def test_missing_fairness_groups_need_only_the_groups_step(tmp_path):
    processed, results = make_world(tmp_path)
    (processed / "fairness_groups.parquet").unlink()
    found = tool.collect(processed, results)
    assert tool.plan(found) == ["06g"]
