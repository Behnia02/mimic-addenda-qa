"""Synthetic tests for tools/fusion_stacking.py (no MIMIC data; run from the repository root with pytest)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tools():
    spec = importlib.util.spec_from_file_location("fusion_stacking", REPO_ROOT / "tools" / "fusion_stacking.py")
    stack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stack)
    diag = stack.load_diag()
    bc, ft = diag.load_tools()
    ft.N_BOOT = 200                    # module constant read by components(); smaller for speed
    return stack, diag, bc, ft


def fake_cohort(n_subjects=6000, reports_per_subject=4, prevalence=0.05, seed=1):
    rng = np.random.default_rng(seed)
    code = np.repeat(np.arange(n_subjects), reports_per_subject)
    n = len(code)
    fold = (code % 5).astype(np.int8)
    y = (rng.random((n, 3)) < [prevalence, prevalence * 0.6, prevalence * 0.4]).astype(np.float32)
    return SimpleNamespace(n=n, fold=fold, y=y, subject_code=code.astype(np.int64), n_subjects=n_subjects,
                           fold_hash="f" * 64, order_hash="o" * 64, subject_hash="s" * 64)


def by_fold(cohort, scores):
    return {f: scores[cohort.fold == f].astype(np.float64) for f in range(5)}


def complementary_models(cohort, seed=2):
    """B3 is strong on truncated reports and weak elsewhere; ENC the other way round."""
    rng = np.random.default_rng(seed)
    long = rng.random(cohort.n) < 0.3
    b3 = np.where(long[:, None], 3.0, 1.0) * cohort.y + rng.normal(size=cohort.y.shape)
    enc = np.where(long[:, None], 1.0, 3.0) * cohort.y + rng.normal(size=cohort.y.shape)
    return long, by_fold(cohort, b3), by_fold(cohort, enc)


def test_rank_feature_is_monotone_and_ignores_the_score_scale(tools):
    stack, *_ = tools
    rng = np.random.default_rng(3)
    s = rng.normal(size=(1000, 3))
    x = stack.rank_feature(s)
    assert np.isfinite(x).all() and (x > 0).all()
    assert np.allclose(x, stack.rank_feature(np.exp(s)))            # only the order within the fold matters
    for j in range(3):
        assert np.array_equal(np.argsort(s[:, j]), np.argsort(x[:, j]))
    n = 1000                                                         # the top is spread out: -ln(0.5 / n) at rank n
    assert np.isclose(x.max(), -np.log(0.5 / n))
    tied = stack.rank_feature(np.array([[1.0], [1.0], [2.0]]))       # ties share the average rank
    assert tied[0, 0] == tied[1, 0] < tied[2, 0]


def test_design_has_the_five_inputs_of_the_protocol(tools):
    stack, *_ = tools
    X = stack.design(np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([False, True]))
    assert X.shape == (2, len(stack.FEATURES)) == (2, 5)
    assert np.array_equal(X, [[1, 3, 0, 0, 0], [2, 4, 1, 2, 4]])


def test_logistic_fit_matches_scikit_learn(tools):
    stack, *_ = tools
    linear_model = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20000, 5)) * [1, 3, 0.5, 2, 1] + [0, 5, 0, -2, 1]
    p = 1 / (1 + np.exp(-(-3 + X @ np.array([0.8, 0.3, -1.0, 0.2, 0.5]))))
    y = (rng.random(20000) < p).astype(float)
    intercept, w = stack.fit_logistic(X, y)
    ref = linear_model.LogisticRegression(C=stack.C_VALUE, solver="lbfgs", max_iter=10000, tol=1e-10).fit(X, y)
    assert np.allclose(w, ref.coef_[0], atol=2e-3)
    assert np.isclose(intercept, ref.intercept_[0], atol=5e-3)


def test_logistic_fit_stops_on_one_class(tools):
    stack, *_ = tools
    with pytest.raises(SystemExit):
        stack.fit_logistic(np.ones((10, 2)), np.zeros(10))


def test_no_label_of_the_held_out_fold_enters_its_scores(tools):
    """Flipping every label of fold 0 must leave the scores of fold 0 unchanged and change those of the other folds."""
    stack, *_ = tools
    cohort = fake_cohort(n_subjects=2000)
    long, b3, enc = complementary_models(cohort)
    base, _ = stack.stacked_scores(cohort, b3, enc, long)
    changed = fake_cohort(n_subjects=2000)
    changed.y[changed.fold == 0] = 1 - changed.y[changed.fold == 0]
    other, _ = stack.stacked_scores(changed, b3, enc, long)
    assert np.array_equal(base[0], other[0])
    assert not np.allclose(base[1], other[1])


def test_coefficient_rows_cover_every_fold_and_outcome(tools):
    stack, *_ = tools
    cohort = fake_cohort(n_subjects=2000)
    long, b3, enc = complementary_models(cohort)
    scores, rows = stack.stacked_scores(cohort, b3, enc, long)
    assert sorted((k, j) for k, j, _, _ in rows) == [(k, j) for k in range(5) for j in range(3)]
    assert all(len(w) == len(stack.FEATURES) and np.isfinite(w).all() for *_, w in rows)
    for f in range(5):
        assert scores[f].shape == (int((cohort.fold == f).sum()), 3) and np.isfinite(scores[f]).all()


def test_stacking_learns_to_trust_each_model_where_it_is_strong(tools):
    """With complementary models the weights shift with truncation and recall beats each model and the 50/50 fusion."""
    stack, diag, bc, ft = tools
    cohort = fake_cohort()
    long, b3, enc = complementary_models(cohort)
    scores, rows = stack.stacked_scores(cohort, b3, enc, long)
    for _, _, _, w in rows:
        x_b3, x_enc, _, t_b3, t_enc = w
        assert x_enc > x_b3                    # not truncated: ENC counts more
        assert x_b3 + t_b3 > x_enc + t_enc     # truncated: B3 counts more
    models = {"Stacking": scores, "ENC": enc, "B3": b3,
              "Fusion 50/50": {f: diag.rank_fusion(b3[f], enc[f]) for f in range(5)}}
    comps = {name: diag.fold_components(ft, cohort, s) for name, s in models.items()}
    assert bc.line_up_problems(comps) == []
    _, paired = bc.compare_rows(comps)
    for pair in ("Stacking - ENC", "Stacking - B3", "Stacking - Fusion 50/50"):
        cell, above = stack.decision_cell(paired, pair)
        assert above and cell[0] > 0, pair


def test_stacking_of_a_model_with_noise_does_not_hurt(tools):
    """If B3 carries no signal, stacking ranks (almost) as ENC alone: the weight of B3 is near 0."""
    stack, diag, bc, ft = tools
    cohort = fake_cohort()
    rng = np.random.default_rng(5)
    long = rng.random(cohort.n) < 0.3
    enc = by_fold(cohort, 3.0 * cohort.y + rng.normal(size=cohort.y.shape))
    b3 = by_fold(cohort, rng.normal(size=cohort.y.shape))
    scores, rows = stack.stacked_scores(cohort, b3, enc, long)
    for *_, w in rows:                      # B3 weight small next to the ENC weight, truncated or not
        assert abs(w[0]) < 0.25 * w[1] and abs(w[0] + w[3]) < 0.25 * (w[1] + w[4])
    comps = {"Stacking": diag.fold_components(ft, cohort, scores), "ENC": diag.fold_components(ft, cohort, enc)}
    _, paired = bc.compare_rows(comps)
    cell, _ = stack.decision_cell(paired, "Stacking - ENC")
    assert abs(cell[0]) < 1.5


def test_decision_cell_reads_the_reference_cell_at_3_percent(tools):
    stack, *_ = tools
    paired = [{"pair": "Stacking - ENC", "outcome": "reference", "capacity_%": 3, "recall_%_difference": [0.5, 0.1, 0.9]},
              {"pair": "Stacking - ENC", "outcome": "reference", "capacity_%": 10, "recall_%_difference": [-1, -2, -0.5]},
              {"pair": "Stacking - Fusion 50/50", "outcome": "reference", "capacity_%": 3,
               "recall_%_difference": [0.2, -0.1, 0.5]},
              {"pair": "Stacking - B3", "outcome": "reference", "capacity_%": 3, "recall_%_difference": "<10"}]
    assert stack.decision_cell(paired, "Stacking - ENC") == ([0.5, 0.1, 0.9], True)
    assert stack.decision_cell(paired, "Stacking - Fusion 50/50") == ([0.2, -0.1, 0.5], False)
    assert stack.decision_cell(paired, "Stacking - B3") == ("<10", False)
