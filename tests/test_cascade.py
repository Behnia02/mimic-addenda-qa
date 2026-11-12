"""Cascade (protocol 6p): zone selection and the composition of the final ranking."""

import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location("gbm_script", Path(__file__).resolve().parents[1] / "scripts" / "12_gbm.py")
G12 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G12)


def test_zone_takes_the_top_share_of_every_fold():
    folds = np.repeat([0, 1], 100)
    score = np.concatenate([np.arange(100), np.arange(100) * 10.0])
    zone = G12.zone_of(score, folds, 0.2)
    assert zone[folds == 0].sum() == 20 and zone[folds == 1].sum() == 20
    assert zone[:100][80:].all() and not zone[:100][:80].any()


def test_zone_reports_rank_above_all_others():
    rng = np.random.default_rng(0)
    folds = np.repeat([0, 1], 50)
    zone = np.zeros(100, dtype=bool)
    zone[rng.choice(100, 20, replace=False)] = True
    inside, outside = rng.random(100), rng.random(100)
    final = G12.cascade_score(zone, inside, outside, folds)
    for f in (0, 1):
        m = folds == f
        assert final[m & zone].min() > final[m & ~zone].max()
    z0 = zone & (folds == 0)
    assert (np.argsort(final[z0]) == np.argsort(inside[z0])).all()
    r0 = ~zone & (folds == 0)
    assert (np.argsort(final[r0]) == np.argsort(outside[r0])).all()


def test_control_keeps_the_reference_order_within_the_zone():
    rng = np.random.default_rng(1)
    folds = np.zeros(200, dtype=int)
    gbm = rng.random(200)
    zone = gbm >= np.quantile(gbm, 0.8)
    final = G12.cascade_score(zone, gbm, gbm, folds)
    assert (np.argsort(final) == np.argsort(gbm)).all()


def test_percentile_rank_is_missing_outside_the_mask():
    folds = np.array([0, 0, 1, 1])
    pct = G12.within_fold_pct(np.array([1.0, 2.0, 3.0, 4.0]), folds, np.array([True, True, True, False]))
    assert np.isnan(pct[3]) and pct[1] == 1.0 and pct[0] == 0.5
