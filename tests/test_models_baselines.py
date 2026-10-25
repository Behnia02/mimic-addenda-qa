"""Baselines and scripts/11_baselines.py on synthetic data: no label leakage, ablation rule, writing rules, resume."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _models_synthetic import make_reports, write_processed
from addenda.models import baselines as BL
from addenda.models import design as DS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "11_baselines.py"
QUIET = lambda *_args, **_kwargs: None      # noqa: E731
PROV_OK = {"data_tag": "data-v1.1", "data_tag_is_ancestor": True, "clean_tree": True, "check_local_data_returncode": 0}


def load_script():
    spec = importlib.util.spec_from_file_location("baselines_script_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frame_with_folds(n=1500, seed=0):
    f = make_reports(n=n, n_subjects=500, seed=seed)
    f["fold"] = f["subject_id"] % 5
    return f


def test_b1_never_uses_test_labels():
    f = frame_with_folds()
    train, test = f[f["fold"] != 0], f[f["fold"] == 0].copy()
    before = BL.score_b1(train, test, "has_addendum", 0)
    test["has_addendum"] = 1 - test["has_addendum"]
    assert np.array_equal(before, BL.score_b1(train, test, "has_addendum", 0))


def test_nested_exam_rate_never_uses_a_rows_own_label():
    f = frame_with_folds()
    train, test = f[f["fold"] != 0].copy(), f[f["fold"] == 0]
    inner, _ = DS.exam_rate_nested(train, test, "has_addendum")
    i = 5
    train.iloc[i, train.columns.get_loc("has_addendum")] = 1 - train.iloc[i]["has_addendum"]
    inner2, _ = DS.exam_rate_nested(train, test, "has_addendum")
    assert inner[i] == inner2[i]


def test_held_out_exam_rate_equals_b1():
    f = frame_with_folds()
    train, test = f[f["fold"] != 2], f[f["fold"] == 2]
    _, held_out = DS.exam_rate_nested(train, test, "has_unplanned_addendum")
    assert np.allclose(held_out, DS.logit(BL.score_b1(train, test, "has_unplanned_addendum", 0)))


def fold_row(auprc, tp):
    return {"auprc": auprc, **{f"tp@{c}": tp for c in (0.03, 0.05, 0.1)}}


def test_ablation_rule_needs_four_of_five_folds_and_a_positive_mean():
    full = [fold_row(0.30, 10)] * 5
    better_4 = [fold_row(0.29, 9)] * 4 + [fold_row(0.31, 11)]
    assert BL.ablation_decision("F7", "c1", full, better_4)["keep"] is True
    only_3 = [fold_row(0.29, 9)] * 3 + [fold_row(0.31, 11)] * 2
    assert BL.ablation_decision("F7", "c1", full, only_3)["keep"] is False


def small_integers(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from small_integers(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from small_integers(v, f"{path}[{i}]")
    elif isinstance(node, int) and not isinstance(node, bool) and 1 <= node <= 9:
        yield path


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    s11 = load_script()
    saved_prefix = s11.S.EXPECTED_FOLD_HASH_PREFIX
    s11.S.EXPECTED_FOLD_HASH_PREFIX = ""                 # synthetic subjects have another fold hash
    root = tmp_path_factory.mktemp("s11")
    processed = write_processed(root / "processed", make_reports(n=3000, n_subjects=900, seed=5))
    out = s11.run(processed, root / "results", root, None, False, n_boot=20, prov=PROV_OK, log=QUIET)
    yield s11, root, processed, out
    s11.S.EXPECTED_FOLD_HASH_PREFIX = saved_prefix


def test_full_run_writes_three_files_without_small_counts(full_run):
    s11, root, _, out = full_run
    files = [root / "results" / "ablation_b2.json", root / "results" / "models" / "baselines_cv.json",
             root / "results" / "models" / "baselines_bootstrap.json"]
    assert all(p.is_file() for p in files)
    allowed = {"capacity_%", "n_folds", "b3_min_df", "fold", "subsample_freq", "max_cat_to_onehot", "folds_AUPRC_up",
               "folds_prec@3_not_lower", "folds_prec@5_not_lower", "folds_prec@10_not_lower", "folds_recall@3_not_below_B1"}
    for p in files:
        found = [path for path in small_integers(json.loads(p.read_text())) if path.rsplit(".", 1)[-1].split("[")[0] not in allowed]
        assert not found, f"{p.name}: {found}"
    assert set(out["table"]["model"]) == {"B0 random", "B1 exam-name", "B2 core", "B2 selected", "B2-rate", "B3 TF-IDF LR"}
    assert json.loads(files[1].read_text())["provenance"]["clean_tree"] is True


def test_existing_files_need_overwrite_and_a_rerun_resumes_identically(full_run):
    s11, root, processed, out = full_run
    with pytest.raises(FileExistsError):
        s11.run(processed, root / "results", root, None, False, n_boot=20, prov=PROV_OK, log=QUIET)
    again = s11.run(processed, root / "results", root, None, True, n_boot=20, prov=PROV_OK, log=QUIET)
    assert again["differences"] == []                     # checkpoints reproduce the first run exactly
    pd.testing.assert_frame_equal(again["table"], out["table"])


def test_debug_run_writes_nothing_and_dirty_tree_is_refused_before_computing(tmp_path):
    s11 = load_script()
    processed = write_processed(tmp_path / "processed", make_reports(n=1500, n_subjects=500, seed=6))
    s11.run(processed, tmp_path / "results", tmp_path, 0.5, False, n_boot=10, prov=PROV_OK, log=QUIET)
    assert not (tmp_path / "results").exists()
    with pytest.raises(s11.R.RefusedToWrite):
        s11.run(processed, tmp_path / "results", tmp_path, None, False, n_boot=10, prov=dict(PROV_OK, clean_tree=False), log=QUIET)
