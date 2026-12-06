"""Protocol 6y B additions to tools/fusion_stacking.py (stacking in force + out-of-fold exam rate), plus the small
helpers of 6y A (S12 masking) and 6y D (threshold rule). Synthetic data only."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("fusion_stacking_6y_test", ROOT / "tools" / "fusion_stacking.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    fold = np.arange(n) % 5
    exam = rng.choice(np.array(["CT HEAD", "CHEST XR", "MR SPINE", "US ABD"], dtype=object), size=n)
    base = {"CT HEAD": 0.25, "CHEST XR": 0.05, "MR SPINE": 0.15, "US ABD": 0.10}
    p = np.array([base[e] for e in exam])
    y = np.column_stack([rng.random(n) < p, rng.random(n) < p * 0.8, rng.random(n) < p * 0.6]).astype(float)
    return fold, exam, y, rng


def test_design_b1_order_and_no_b1_interaction():
    m = load()
    xb, xe, x1, t = np.array([1.0, 1.0]), np.array([2.0, 2.0]), np.array([3.0, 3.0]), np.array([1, 0])
    X = m.design_b1(xb, xe, x1, t)
    assert X.tolist() == [[1.0, 2.0, 3.0, 1.0, 1.0, 2.0], [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]]
    assert X.shape[1] == len(m.FEATURES_6Y)
    assert "truncated * x_B1" not in m.FEATURES_6Y


def test_b1_out_of_fold_uses_only_the_other_folds():
    pytest.importorskip("addenda.models.design")
    m = load()
    fold, exam, y, _ = synthetic()
    first = m.b1_out_of_fold(exam, y, fold)
    changed = y.copy()
    changed[fold == 2] = 1 - changed[fold == 2]                     # flip every label of fold 2
    second = m.b1_out_of_fold(exam, changed, fold)
    assert np.allclose(first[2], second[2])                          # fold 2 scores do not see fold 2 labels
    assert not np.allclose(first[0], second[0])                      # the other folds do learn from fold 2
    assert all(first[k].shape == ((fold == k).sum(), 3) for k in range(5))


def test_b1_out_of_fold_ranks_exams_by_their_rate():
    pytest.importorskip("addenda.models.design")
    m = load()
    fold, exam, y, _ = synthetic(n=5000, seed=1)
    b1 = m.b1_out_of_fold(exam, y, fold)
    f0 = fold == 0
    ct = b1[0][exam[f0] == "CT HEAD", 0].mean()
    xr = b1[0][exam[f0] == "CHEST XR", 0].mean()
    assert ct > xr


def test_stacked_scores_b1_is_cross_fitted():
    m = load()
    fold, exam, y, rng = synthetic(n=1000, seed=2)
    members = {f: np.flatnonzero(fold == f) for f in range(5)}
    b3 = {f: y[members[f]] + rng.random((len(members[f]), 3)) for f in range(5)}
    enc = {f: y[members[f]] + rng.random((len(members[f]), 3)) for f in range(5)}
    b1 = {f: rng.random((len(members[f]), 3)) for f in range(5)}
    trunc = rng.random(len(fold)) > 0.8
    cohort = SimpleNamespace(y=y, fold=fold)
    out, rows = m.stacked_scores_b1(cohort, b3, enc, b1, trunc)
    assert len(rows) == 15 and all(len(w) == len(m.FEATURES_6Y) for _, _, _, w in rows)
    changed = y.copy()
    changed[members[3]] = 1 - changed[members[3]]
    out2, _ = m.stacked_scores_b1(SimpleNamespace(y=changed, fold=fold), b3, enc, b1, trunc)
    assert np.allclose(out[3], out2[3])                              # fold 3 scored by weights fitted without it
    assert not np.allclose(out[0], out2[0])


def test_stacked_scores_b1_with_noise_b1_is_close_to_the_stacking_in_force():
    m = load()
    fold, exam, y, rng = synthetic(n=4000, seed=3)
    members = {f: np.flatnonzero(fold == f) for f in range(5)}
    b3 = {f: y[members[f]] + rng.normal(0, 1, (len(members[f]), 3)) for f in range(5)}
    enc = {f: y[members[f]] + rng.normal(0, 1, (len(members[f]), 3)) for f in range(5)}
    noise = {f: rng.random((len(members[f]), 3)) for f in range(5)}   # B1 unrelated to the labels
    trunc = rng.random(len(fold)) > 0.8
    cohort = SimpleNamespace(y=y, fold=fold)
    with_b1, rows = m.stacked_scores_b1(cohort, b3, enc, noise, trunc)
    without, _ = m.stacked_scores(cohort, b3, enc, trunc)
    for f in range(5):
        for j in range(3):
            assert np.corrcoef(with_b1[f][:, j], without[f][:, j])[0, 1] > 0.99
    assert max(abs(w[2]) for _, _, _, w in rows) < max(abs(w[0]) for _, _, _, w in rows)   # x_B1 weight small


def test_with_b1_and_stack3_are_not_combined(monkeypatch):
    m = load()
    monkeypatch.setattr("sys.argv", ["fusion_stacking.py", "--with-b1", "--stack3", "--debug"])
    with pytest.raises(SystemExit):
        m.main()


def test_s12_masks_reiner_triggers_only():
    SN = pytest.importorskip("addenda.models.sensitivity")
    assert "S12" in SN.TEXT_SENSITIVITIES and "S12" in SN.TRANSFORMS
    assert SN.mask_reiner_triggers("") == ""
    plain = "Lungs are clear. Heart size normal."
    assert SN.mask_reiner_triggers(plain) == plain                     # no trigger, text unchanged
    assert SN.sensitivity_settings("S12")["s12_mask_pattern"] == SN.S12_MASK_PATTERN


def test_threshold_rates_simple_case():
    A = pytest.importorskip("addenda.models.validation_analyses")
    pred = np.array([0.20, 0.06, 0.04, 0.02, 0.005])
    y = np.array([1, 1, 0, 0, 0])
    out = A.threshold_rates(pred, y, np.ones(5), (0.01, 0.05, 0.5))
    assert out["share_reviewed"].tolist() == [80.0, 40.0, 0.0]
    assert out["recall"].tolist() == [100.0, 100.0, 0.0]
    assert out["precision"][:2].tolist() == [50.0, 100.0] and np.isnan(out["precision"][2])
