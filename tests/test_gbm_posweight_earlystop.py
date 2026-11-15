"""Early stopping of tools/gbm_text_posweight.py: weighted like the training loss. Synthetic data only."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from addenda.models import gbm as G

REPO_ROOT = Path(__file__).resolve().parents[1]
PARAMS = {"num_leaves": 31, "min_child_samples": 100, "colsample_bytree": 0.8, "subsample": 1.0, "reg_lambda": 1.0}


def load_tool():
    spec = importlib.util.spec_from_file_location("gbm_text_posweight", REPO_ROOT / "tools" / "gbm_text_posweight.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic(n, seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"x{i}" for i in range(6)])
    z = -5.6 + 1.2 * X["x0"] + 0.8 * X["x1"] * X["x2"] + 0.6 * X["x3"]
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).to_numpy().astype(int)
    return X, y


def test_weighted_early_stopping_goes_past_the_first_tree():
    tool = load_tool()
    (X, y), (Xv, yv) = synthetic(120_000, 1), synthetic(60_000, 2)
    params = {**PARAMS, "scale_pos_weight": tool.POS_WEIGHT}
    unweighted = G.fit_gbm(X, y, Xv, yv, params)                    # the failure of v0.1.0
    weighted = tool.weighted_fit(G, G.fit_gbm)(X, y, Xv, yv, params)
    assert unweighted.best_iteration_ <= 2
    assert weighted.best_iteration_ >= 10


def test_fits_without_the_weight_are_unchanged():
    tool = load_tool()
    (X, y), (Xv, yv) = synthetic(40_000, 3), synthetic(20_000, 4)
    fit = tool.weighted_fit(G, G.fit_gbm)
    a, b = G.fit_gbm(X, y, Xv, yv, PARAMS), fit(X, y, Xv, yv, PARAMS)
    assert a.best_iteration_ == b.best_iteration_
    assert np.array_equal(a.predict_proba(Xv)[:, 1], b.predict_proba(Xv)[:, 1])


def test_final_fit_without_validation_is_unchanged():
    tool = load_tool()
    X, y = synthetic(40_000, 5)
    params = {**PARAMS, "scale_pos_weight": tool.POS_WEIGHT}
    fit = tool.weighted_fit(G, G.fit_gbm)
    a = G.fit_gbm(X, y, None, None, params, n_estimators=20)
    b = fit(X, y, None, None, params, n_estimators=20)
    assert np.array_equal(a.predict_proba(X)[:, 1], b.predict_proba(X)[:, 1])
