"""WP6 audit (protocol 6o): queue groups, draw, seal, label checks and analysis on synthetic data; no MIMIC text."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _models_synthetic import make_reports, write_processed
from addenda import audit_wp6 as W

ROOT = Path(__file__).resolve().parents[1]
QUIET = lambda *_args, **_kwargs: None      # noqa: E731
PROV_OK = {"data_tag": "data-v1.1", "data_tag_is_ancestor": True, "clean_tree": True, "check_local_data_returncode": 0}


def test_groups_are_top_three_percent_and_below_twenty_percent_negatives_only():
    rng = np.random.default_rng(0)
    n = 2000
    score, folds = rng.random(n), np.repeat([0, 1], n // 2)
    y = (rng.random(n) < 0.05).astype(int)
    group = W.queue_groups(score, y, folds)
    for f in (0, 1):
        rows = np.flatnonzero(folds == f)
        rank = pd.Series(score[rows]).rank(ascending=False, method="first").to_numpy()
        assert set(group[rows][rank <= 30]) <= {"T", ""} and set(group[rows][(rank > 30) & (rank <= 200)]) == {""}
        assert set(group[rows][rank > 200]) <= {"C", ""}
    assert not set(group[y == 1]) - {""}


def frame_for_draw(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"note_id": [f"n{i}" for i in range(n)], "subject_id": rng.integers(0, n // 2, n),
                         "group": rng.choice(["T", "C", ""], n, p=[0.1, 0.5, 0.4])})


def test_draw_one_report_per_patient_pilot_outside_sample_and_deterministic():
    frame = frame_for_draw()
    pilot, sample = W.draw(frame)
    assert pilot["group"].value_counts().to_dict() == W.PILOT_SIZES
    assert sample["group"].value_counts().to_dict() == W.SIZES and int(sample["second"].sum()) == W.SECOND_SIZE
    everyone = pd.concat([pilot, sample])
    assert everyone["subject_id"].is_unique
    assert list(sample["item_no"]) == list(range(1, len(sample) + 1))
    again = W.draw(frame.sample(frac=1, random_state=5))[1]
    assert again.equals(sample)
    assert W.seal(sample, "g1", "q") == W.seal(sample, "g1", "q") != W.seal(sample, "g2", "q")


def test_sheet_has_no_group_and_labels_are_checked():
    items = pd.DataFrame({"item_no": [2, 1], "note_id": ["b", "a"], "group": ["T", "C"]})
    sheet = W.reading_sheet(items, pd.Series({"a": "EXAM A", "b": "EXAM B"}), pd.Series({"a": "text a", "b": "text b"}))
    assert list(sheet.columns) == W.SHEET_COLUMNS and list(sheet["item_no"]) == [1, 2]
    good = pd.DataFrame({"item_no": ["1", "2"], "label": ["a", "N"], "type": ["Laterality", ""]})
    assert list(W.normalise_labels(good, [1, 2])["label"]) == ["A", "N"]
    with pytest.raises(ValueError):
        W.normalise_labels(pd.DataFrame({"item_no": ["1", "2"], "label": ["X", "N"], "type": ["", ""]}), [1, 2])
    with pytest.raises(ValueError):                                   # A needs a type
        W.normalise_labels(pd.DataFrame({"item_no": ["1", "2"], "label": ["A", "N"], "type": ["", ""]}), [1, 2])
    with pytest.raises(ValueError):                                   # incomplete
        W.normalise_labels(pd.DataFrame({"item_no": ["1"], "label": ["N"], "type": [""]}), [1, 2])


def test_newcombe_reproduces_the_published_example():
    assert W.newcombe(56, 70, 48, 80) == [20.0, 5.2, 33.4]      # Newcombe 1998, method 10: 0.0524 to 0.3339


def test_analysis_and_corrected_precision():
    key = pd.DataFrame({"item_no": range(1, 151), "group": ["T"] * 100 + ["C"] * 50, "second": [True] * 30 + [False] * 120})
    labels = ["A"] * 30 + ["N"] * 70 + ["A"] * 5 + ["N"] * 45
    primary = pd.DataFrame({"item_no": range(1, 151), "label": labels,
                            "type": ["laterality" if lab == "A" else "" for lab in labels]})
    out = W.analyse(key, primary, primary[primary["item_no"] <= 30], 16.2)
    assert out["primary_A"]["share_T"]["estimate_%"] == 30.0 and out["primary_A"]["share_C"]["count"] == "<10"
    assert out["primary_A"]["queue_finds_problems_beyond_background"]
    assert out["primary_A"]["corrected_precision_at_3_%"][0] == round(16.2 + 83.8 * 0.30, 1)
    assert out["agreement_A_vs_not_A"]["raw_agreement_%"] == 100.0


@pytest.fixture(scope="module")
def tool(tmp_path_factory):
    s11 = importlib.util.spec_from_file_location("baselines_wp6_test", ROOT / "scripts" / "11_baselines.py")
    base = importlib.util.module_from_spec(s11)
    s11.loader.exec_module(base)
    spec = importlib.util.spec_from_file_location("audit_wp6_tool_test", ROOT / "tools" / "audit_wp6.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    saved = base.S.EXPECTED_FOLD_HASH_PREFIX
    base.S.EXPECTED_FOLD_HASH_PREFIX = ""
    root = tmp_path_factory.mktemp("wp6")
    processed = write_processed(root / "processed", make_reports(n=6000, n_subjects=2500, seed=31))
    base.run(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    yield module, root, processed
    base.S.EXPECTED_FOLD_HASH_PREFIX = saved


def test_tool_runs_in_order_and_writes_aggregates_only(tool, monkeypatch):
    module, root, processed = tool
    monkeypatch.setattr(module, "REPO_ROOT", root)
    monkeypatch.setattr(module, "SEAL", root / "results" / "audit_wp6_seal.json")
    monkeypatch.setattr(module, "SUMMARY", root / "results" / "audit_wp6_summary.json")
    monkeypatch.setattr(module, "guideline_committed", lambda path: None)
    monkeypatch.setitem(W.SIZES, "T", 40)
    monkeypatch.setitem(W.SIZES, "C", 20)
    monkeypatch.setitem(W.PILOT_SIZES, "T", 2)
    monkeypatch.setitem(W.PILOT_SIZES, "C", 2)
    with pytest.raises(module.Refused):
        module.cmd_sheets(processed, log=QUIET)                   # no seal yet
    module.cmd_pilot(processed, log=QUIET)
    pilot = pd.read_csv(processed / "audit_wp6" / "pilot_sheet.csv")
    assert list(pilot.columns) == W.SHEET_COLUMNS and len(pilot) == 4
    guideline = root / "guideline.md"
    guideline.write_text("made-up guideline\n", encoding="utf-8")
    seal = module.cmd_draw(processed, guideline, prov=PROV_OK, log=QUIET)
    assert seal["items_per_group"] == {"T": 40, "C": 20}
    with pytest.raises(module.Refused):
        module.cmd_draw(processed, guideline, prov=PROV_OK, log=QUIET)   # drawn once
    module.cmd_sheets(processed, log=QUIET)
    sheet = pd.read_csv(processed / "audit_wp6" / "primary_sheet.csv", dtype=str, keep_default_na=False)
    sheet["label"] = np.where(sheet["item_no"].astype(int) % 4 == 0, "A", "N")
    sheet["type"] = np.where(sheet["label"] == "A", "omission", "")
    filled = processed / "audit_wp6" / "primary_filled.csv"
    sheet.to_csv(filled, index=False, encoding="utf-8-sig")
    summary = module.cmd_analyse(processed, filled, None, prov=PROV_OK, log=QUIET)
    assert "primary_A" in summary and summary["sample_sha256"] == seal["sample_sha256"]
    small = importlib.util.spec_from_file_location("small_wp6", ROOT / "tests" / "test_results_no_small_cells.py")
    cells = importlib.util.module_from_spec(small)
    small.loader.exec_module(cells)
    for content in (seal, summary):
        flagged = [p for p in cells.small_integers(content) if cells.field_name(p) not in cells.ALLOWED_FIELDS]
        assert not flagged, flagged
    assert "report_text" not in json.dumps(summary)
