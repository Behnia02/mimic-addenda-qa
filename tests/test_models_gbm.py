"""GBM module and scripts/12_gbm.py on synthetic data: configurations, no label leakage in the text inputs,
interaction constraints, run order, writing rules and resume."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _models_synthetic import make_reports, write_processed
from addenda.models import design as DS
from addenda.models import gbm as G
from addenda.models import settings as S

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
QUIET = lambda *_args, **_kwargs: None      # noqa: E731
PROV_OK = {"data_tag": "data-v1.1", "data_tag_is_ancestor": True, "clean_tree": True, "check_local_data_returncode": 0}
NOT_COUNTS = {"capacity_%", "n_folds", "b3_min_df", "fold", "subsample_freq", "max_cat_to_onehot", "config",
              "trees_full", "trees_additive", "trees_text_separate", "folds_recall@3_not_below_B1", "inner_recall@3_best"}


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_configurations_are_a_fixed_draw_from_the_grid():
    first, second = G.draw_configs(), G.draw_configs()
    assert first == second and len(first) == S.GBM_N_CONFIGS
    assert len({json.dumps(c, sort_keys=True) for c in first}) == S.GBM_N_CONFIGS
    assert all(c[k] in S.GBM_GRID[k] for c in first for k in S.GBM_GRID)


def frame_with_folds(n=1500, seed=0):
    f = make_reports(n=n, n_subjects=500, seed=seed)
    f["fold"] = f["subject_id"] % 5
    return f


def fake_cross(f, folds):
    """Pair-model scores that depend only on the fold, as stand-ins for the B3 pair models."""
    return {(k, j): {o: np.full((folds == j).sum(), 0.1 + 0.01 * (k + j)) for o in S.OUTCOMES}
            for k in range(5) for j in range(5) if k != j}


def test_cross_fitted_exam_rate_never_uses_the_labels_of_the_rows_it_scores():
    f = frame_with_folds()
    folds = f["fold"].to_numpy()
    heldout = np.full(len(f), 0.2)
    _, rate = G.text_inputs(0, "has_addendum", f, folds, heldout, fake_cross(f, folds))
    flipped = f.copy()
    rows = folds == 3                                      # a training fold of outer fold 0
    flipped.loc[rows, "has_addendum"] = 1 - flipped.loc[rows, "has_addendum"]
    _, rate2 = G.text_inputs(0, "has_addendum", flipped, folds, heldout, fake_cross(f, folds))
    assert np.array_equal(rate[rows], rate2[rows])         # fold 3 is scored from folds 1, 2, 4 only
    assert not np.array_equal(rate[folds == 1], rate2[folds == 1])


def test_outer_fold_labels_never_enter_the_text_inputs():
    f = frame_with_folds()
    folds = f["fold"].to_numpy()
    heldout = np.full(len(f), 0.2)
    b3, rate = G.text_inputs(2, "has_unplanned_addendum", f, folds, heldout, fake_cross(f, folds))
    flipped = f.copy()
    flipped.loc[folds == 2, "has_unplanned_addendum"] = 1 - flipped.loc[folds == 2, "has_unplanned_addendum"]
    b3b, rate2 = G.text_inputs(2, "has_unplanned_addendum", flipped, folds, heldout, fake_cross(f, folds))
    assert np.array_equal(rate, rate2) and np.array_equal(b3, b3b)
    expected = DS.smoothed_rate(DS.as_category(f.loc[folds != 2, "main_exam_name"]), f.loc[folds != 2, "has_unplanned_addendum"],
                                DS.as_category(f.loc[folds == 2, "main_exam_name"]))
    assert np.allclose(rate[folds == 2], DS.logit(expected))   # held-out fold: rate from all four training folds


def test_interaction_constraints():
    X = pd.DataFrame(columns=["a", "b3_logit", "c", "exam_rate_logit"])
    assert G.additive_constraints(X) == [[0], [1], [2], [3]]
    assert G.text_separate_constraints(X) == [[1], [0, 2, 3]]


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
def runs(tmp_path_factory):
    s11, s12 = load_script("11_baselines"), load_script("12_gbm")
    saved_prefix = s11.S.EXPECTED_FOLD_HASH_PREFIX
    s11.S.EXPECTED_FOLD_HASH_PREFIX = ""                  # synthetic subjects have another fold hash
    root = tmp_path_factory.mktemp("s12")
    processed = write_processed(root / "processed", make_reports(n=3000, n_subjects=900, seed=7))
    s11.run(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    with pytest.raises(s12.D.CheckFailed):                # text needs the structured run first
        s12.run(processed, root / "results", root, "text", None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    structured = s12.run(processed, root / "results", root, "structured", None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    text = s12.run(processed, root / "results", root, "text", None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    yield s11, s12, root, processed, structured, text
    s11.S.EXPECTED_FOLD_HASH_PREFIX = saved_prefix


def test_both_variants_write_their_files_without_small_counts(runs):
    *_, root, _, structured, text = runs
    names = ["gbm_structured_cv", "gbm_structured_bootstrap", "gbm_input_groups",
             "gbm_text_cv", "gbm_text_bootstrap", "gbm_text_input_groups"]
    for name in names:
        content = json.loads((root / "results" / "models" / f"{name}.json").read_text())
        found = [p for p in small_integers(content) if p.rsplit(".", 1)[-1].split("[")[0] not in NOT_COUNTS]
        assert not found, f"{name}: {found}"
    assert {"GBM full", "GBM additive", "B3 TF-IDF LR"} <= set(structured["table"]["model"])
    assert {"GBM+text", "GBM+text (text separate)", "B3", "GBM full"} <= set(text["table"]["model"])
    assert {r["group"] for r in text["groups"] if r["outcome"] == "c3"} == set(G.TEXT_GROUPS) - {"planned markers (F5)"}


def test_existing_files_need_overwrite_and_a_rerun_resumes_identically(runs):
    _, s12, root, processed, structured, _ = runs
    with pytest.raises(FileExistsError):
        s12.run(processed, root / "results", root, "structured", None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    again = s12.run(processed, root / "results", root, "structured", None, True, n_boot=10, prov=PROV_OK, log=QUIET)
    assert again["differences"] == []
    pd.testing.assert_frame_equal(again["table"], structured["table"])
    assert again["groups"] == structured["groups"]


def test_debug_run_writes_nothing(runs):
    s11, s12, root, processed, *_ = runs
    before = sorted(p.name for p in (root / "results" / "models").iterdir())
    s11.run(processed, root / "results", root, 0.5, False, n_boot=10, prov=PROV_OK, log=QUIET)
    s12.run(processed, root / "results", root, "structured", 0.5, False, n_boot=10, groups=False, prov=PROV_OK, log=QUIET)
    assert sorted(p.name for p in (root / "results" / "models").iterdir()) == before
