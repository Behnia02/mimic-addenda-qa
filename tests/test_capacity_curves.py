"""Capacity curves and reporting metrics (protocol 6n) on synthetic data: same queue and bootstrap as the results."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from _models_synthetic import make_reports, write_processed
from addenda.models import bootstrap as BT
from addenda.models import curves as C
from addenda.models import metrics as M

ROOT = Path(__file__).resolve().parents[1]
QUIET = lambda *_args, **_kwargs: None      # noqa: E731
PROV_OK = {"data_tag": "data-v1.1", "data_tag_is_ancestor": True, "clean_tree": True, "check_local_data_returncode": 0}


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(float)
    score = y * rng.random(n) + rng.random(n)
    folds = rng.integers(0, 5, n)
    subjects = rng.integers(0, n // 3, n)
    return y, score, folds, subjects


def test_vectorised_counts_equal_the_evaluation_definition():
    rng = np.random.default_rng(1)
    y, w = (rng.random(500) < 0.1).astype(float), rng.integers(0, 3, 500).astype(float)
    tp, k, p, n = C.curve_counts(y, w, np.array([0.03, 0.05, 0.10]))
    tp0, k0, p0, n0 = M.topk_counts(y, w, (0.03, 0.05, 0.10))
    assert np.allclose(tp, tp0) and np.allclose(k, k0) and p == p0 and n == n0


def test_point_and_interval_at_3_percent_equal_the_paired_bootstrap():
    y, score, folds, subjects = toy()
    codes, n_subjects = BT.subject_codes(subjects)
    result = C.curve_with_intervals(score, y, folds, codes, n_subjects, 50, 7)
    rows = BT.paired_table({"m": score}, y, folds, codes, n_subjects, "x", ["m"], [], 50, 7, with_levels=True)
    recall3 = [r for r in rows if r["capacity_%"] == 3 and r["metric"] == "recall_%"][0]["m"]
    i = 29                                                                # 3 % on the 0.1 % grid
    assert (round(result["point"]["recall"][i], 2), round(result["low"]["recall"][i], 2),
            round(result["high"]["recall"][i], 2)) == recall3
    summary = M.summarise(M.fold_rows("m", "x", y, score, folds, 7))
    assert round(result["point"]["recall"][i], 2) == summary.loc[summary["capacity_%"] == 3, "recall_%"].item()


def test_curve_rises_and_review_share_needed_is_consistent():
    y, score, folds, subjects = toy(seed=2)
    codes, n_subjects = BT.subject_codes(subjects)
    point = C.curve_with_intervals(score, y, folds, codes, n_subjects, 5, 3)["point"]
    assert np.all(np.diff(point["recall"]) >= -1e-9) and abs(point["recall"][-1] - 100) < 1e-9
    for j, target in enumerate(C.RECALL_TARGETS):
        i = int(round(point["needed"][j] * 10)) - 1
        assert point["recall"][i] >= target - 1e-9 and (i == 0 or point["recall"][i - 1] < target)
    assert np.allclose(point["nnr"], 100 / point["precision"])


def test_random_queue_has_lift_near_one():
    rng = np.random.default_rng(4)
    y, folds = (rng.random(20000) < 0.05).astype(float), rng.integers(0, 5, 20000)
    codes, n_subjects = BT.subject_codes(rng.integers(0, 6000, 20000))
    lift = C.curve_with_intervals(rng.random(20000), y, folds, codes, n_subjects, 5, 3)["point"]["lift"]
    assert abs(lift[199] - 1) < 0.15                                      # 20 %


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    s11 = load("baselines_curves_test", "scripts/11_baselines.py")
    tool = load("capacity_curves_test", "tools/capacity_curves.py")
    saved = s11.S.EXPECTED_FOLD_HASH_PREFIX
    s11.S.EXPECTED_FOLD_HASH_PREFIX = ""
    root = tmp_path_factory.mktemp("curves")
    processed = write_processed(root / "processed", make_reports(n=3000, n_subjects=900, seed=13))
    s11.run(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    yield tool, root, processed
    s11.S.EXPECTED_FOLD_HASH_PREFIX = saved


def test_tool_reproduces_the_baselines_and_writes_rates_only(setup):
    tool, root, processed = setup
    out = tool.run(["b0", "b1"], "capacity_curves", processed, root / "results", root, n_boot=20, prov=PROV_OK,
                   check_order=False, log=QUIET)
    path = root / "results" / "models" / "capacity_curves.json"
    content = json.loads(path.read_text())
    assert {r["capacity_%"] for r in content["curve"]} == set(range(1, 21))
    assert set(content["review_share_needed"]) == {f"{m} | {o}" for m in ("B0 random", "B1 exam-name")
                                                   for o in ("reference", "c1", "c3")}
    small = load("small_cells_test", "tests/test_results_no_small_cells.py")
    flagged = [p for p in small.small_integers(content) if small.field_name(p) not in small.ALLOWED_FIELDS]
    assert not flagged
    assert set(out["table"]["model"]) == {"B0 random", "B1 exam-name"}
    with pytest.raises(FileExistsError):
        tool.run(["b1"], "capacity_curves", processed, root / "results", root, n_boot=20, prov=PROV_OK,
                 check_order=False, log=QUIET)


def test_scores_that_do_not_reproduce_are_refused(setup):
    tool, root, processed = setup
    with pytest.raises(tool.Refused):           # B0 scores checked against the B1 rows: must not match
        tool.run(["b0"], "wrong", processed, root / "results", root, n_boot=5, prov=PROV_OK, check_order=False,
                 expect_overrides={"B0 random": ("B1 exam-name", "results/models/baselines_cv.json")}, log=QUIET)
    assert not (root / "results" / "models" / "wrong.json").exists()


def test_debug_run_writes_nothing_and_refuses_file_models(setup):
    tool, root, processed = setup
    tool.run(["b0", "b1"], "debug_curves", processed, root / "results", root, debug_frac=0.5, n_boot=5, prov=PROV_OK,
             log=QUIET)
    assert not (root / "results" / "models" / "debug_curves.json").exists()
    with pytest.raises(tool.Refused):
        tool.run(["b3"], "debug_curves", processed, root / "results", root, debug_frac=0.5, n_boot=5, prov=PROV_OK,
                 log=QUIET)
