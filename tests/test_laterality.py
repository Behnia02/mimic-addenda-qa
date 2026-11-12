"""Laterality-conflict data check (WP8): fixed rules on made-up texts, and the check on synthetic data."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from _models_synthetic import COLON, make_reports, write_processed
from addenda import laterality as L

ROOT = Path(__file__).resolve().parents[1]
QUIET = lambda *_args, **_kwargs: None      # noqa: E731
PROV_OK = {"data_tag": "data-v1.1", "data_tag_is_ancestor": True, "clean_tree": True, "check_local_data_returncode": 0}


def report(findings, impression):
    return f"FINDINGS{COLON} {findings}\n\nIMPRESSION{COLON} {impression}"     # headers built at run time


def test_exam_side_uses_whole_words_only():
    assert L.exam_side("ANKLE (2 VIEWS) LEFT") == "left"
    assert L.exam_side("CT UP EXT W/O C RIGHT") == "right"
    assert L.exam_side("DIG SCREENING BILAT") == "bilateral"
    assert L.exam_side("ANKLE AP & LAT STANDING BILATERAL") == "bilateral"
    assert L.exam_side("CT L-SPINE W/O CONTRAST") == "none"
    assert L.exam_side(None) == "none"


def test_tiers_on_made_up_reports():
    strong = L.conflict_flags("MR KNEE LEFT", report("left knee effusion", "right knee effusion"))
    assert strong["X1"] and strong["X2"] and strong["S1"]
    weak = L.conflict_flags("MR KNEE LEFT", report("effusion", "left effusion, right knee normal"))
    assert not weak["X1"] and weak["X2"] and not weak["S1"]
    same = L.conflict_flags("MR KNEE LEFT", report("left effusion", "left effusion"))
    assert not any(same[t] for t in L.TIERS)
    bilateral = L.conflict_flags("CHEST PA AND LAT", report("left base opacity", "right base opacity"))
    assert not bilateral["X1"] and not bilateral["X2"] and bilateral["S1"] and not bilateral["unilateral_exam"]
    assert not L.conflict_flags("MR KNEE LEFT", "no headers, right side")["X2"]        # no impression section


def test_byar_interval_contains_the_ratio():
    low, high = L.byar_interval(50, 25)
    assert low < 2 < high and 1 < low
    assert L.byar_interval(0, 10)[0] == 0


@pytest.fixture(scope="module")
def check(tmp_path_factory):
    tool = importlib.util.spec_from_file_location("laterality_check_test", ROOT / "tools" / "laterality_check.py")
    module = importlib.util.module_from_spec(tool)
    tool.loader.exec_module(module)
    saved = module.S.EXPECTED_FOLD_HASH_PREFIX
    module.S.EXPECTED_FOLD_HASH_PREFIX = ""
    frame = make_reports(n=4000, n_subjects=1200, seed=21)
    rng = np.random.default_rng(3)
    knee = rng.random(len(frame)) < 0.5
    conflict = knee & (rng.random(len(frame)) < 0.25)
    frame.loc[knee, "main_exam_name"] = "MR KNEE LEFT"
    frame.loc[knee, "text_clean"] = [report("left knee", "right knee effusion" if c else "left knee effusion")
                                     for c in conflict[knee]]
    lift = conflict & (rng.random(len(frame)) < 0.35)                 # conflicts get addenda more often
    for column in ("has_addendum", "has_unplanned_addendum", "has_unannounced_unplanned_addendum"):
        frame.loc[lift, column] = 1
    root = tmp_path_factory.mktemp("lat")
    processed = write_processed(root / "processed", frame)
    yield module, root, processed
    module.S.EXPECTED_FOLD_HASH_PREFIX = saved


def test_check_finds_the_planted_signal_and_writes_aggregates_only(check):
    module, root, processed = check
    out = module.run(processed, root / "results", root, prov=PROV_OK, n_jobs=1, log=QUIET)
    content = json.loads((root / "results" / "laterality_check.json").read_text())
    x1 = [r for r in content["tiers"] if r["tier"] == "X1" and r["outcome"] == "reference"][0]
    assert x1["O/E"][0] > 1.5 and x1["rate_flagged_%"] > x1["rate_unflagged_%"]
    small = importlib.util.spec_from_file_location("small_lat", ROOT / "tests" / "test_results_no_small_cells.py")
    cells = importlib.util.module_from_spec(small)
    small.loader.exec_module(cells)
    assert not [p for p in cells.small_integers(content) if cells.field_name(p) not in cells.ALLOWED_FIELDS]
    assert set(out["flags"].columns) == {"X1", "X2", "S1", "unilateral_exam"}


def test_debug_check_writes_nothing(check):
    module, root, processed = check
    module.run(processed, root / "results_debug", root, debug_frac=0.5, prov=PROV_OK, n_jobs=1, log=QUIET)
    assert not (root / "results_debug" / "laterality_check.json").exists()
