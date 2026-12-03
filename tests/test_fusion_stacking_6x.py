"""Protocol 6x A additions to tools/fusion_stacking.py: the three-input design, its cross-fitting and the unchanged
two-input path."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("fusion_stacking_6x_test", ROOT / "tools" / "fusion_stacking.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_design_multi_with_two_inputs_equals_design():
    m = load()
    rng = np.random.default_rng(0)
    xb, xe, t = rng.random(50), rng.random(50), rng.random(50) > 0.7
    assert np.array_equal(m.design_multi([xb, xe], t), m.design(xb, xe, t))


def test_design_multi_three_inputs_order():
    m = load()
    xb, xr, xe, t = np.array([1.0]), np.array([2.0]), np.array([3.0]), np.array([1])
    assert m.design_multi([xb, xr, xe], t).tolist() == [[1.0, 2.0, 3.0, 1.0, 1.0, 2.0, 3.0]]
    assert len(m.FEATURES_6X) == 7 and m.FEATURES_6X[:3] == ("x_B3", "x_RadBERT", "x_ENC")


def synthetic(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, 3)) < 0.05).astype(np.float32)
    fold = rng.integers(0, 5, n)
    cohort = SimpleNamespace(y=y, fold=fold)
    noisy = lambda s: {f: (y[fold == f] + s * rng.standard_normal(((fold == f).sum(), 3))) for f in range(5)}
    return cohort, noisy(1.0), noisy(1.2), noisy(1.5), rng.random(n) > 0.8


def test_multi_with_two_inputs_reproduces_stacked_scores():
    m = load()
    cohort, b3, rad, _, t = synthetic()
    a, _ = m.stacked_scores(cohort, b3, rad, t)
    b, _ = m.stacked_scores_multi(cohort, [b3, rad], t)
    assert all(np.allclose(a[f], b[f], atol=1e-8) for f in range(5))


def test_multi_three_inputs_shapes_and_cross_fitting():
    m = load()
    cohort, b3, rad, enc, t = synthetic()
    out, rows = m.stacked_scores_multi(cohort, [b3, rad, enc], t)
    assert len(rows) == 15 and all(len(w) == 7 for _, _, _, w in rows)
    for f in range(5):
        assert out[f].shape == ((cohort.fold == f).sum(), 3) and np.isfinite(out[f]).all()
    # the model of fold k does not use labels of fold k: changing them leaves fold k's scores unchanged
    cohort.y[cohort.fold == 0] = 1 - cohort.y[cohort.fold == 0]
    out2, _ = m.stacked_scores_multi(cohort, [b3, rad, enc], t)
    assert np.allclose(out[0], out2[0])


def test_6x_constants():
    m = load()
    assert m.RADBERT_KEY == "db82039a5c32" and m.STACKING_RADBERT_REFERENCE == {3: 47.00, 5: 52.82, 10: 62.34}


def test_reference_run_defaults():
    m = load()
    ns = lambda **k: SimpleNamespace(**{"ref_base_model": m.DEFAULT_BASE, "ref_enc_key": None, **k})
    assert m.reference_run(ns()) == (m.DEFAULT_BASE, "76a8a3eee794", "ENC")
    assert m.reference_run(ns(ref_base_model="radbert")) == ("radbert", "db82039a5c32", "RadBERT")
    assert m.BASE_LABELS["modernbert"] == "ModernBERT"


def test_three_input_options():
    m = load()
    assert m.features_6x() == m.FEATURES_6X
    assert m.features_6x("ModernBERT") == ("x_B3", "x_RadBERT", "x_ModernBERT", "truncated", "truncated * x_B3",
                                           "truncated * x_RadBERT", "truncated * x_ModernBERT")
    assert m.THIRD_INPUTS["enc"][2] == "76a8a3eee794" and m.THIRD_INPUTS["enc"][3] == "6x A"
    assert m.THIRD_INPUTS["modernbert"][1:] == ("modernbert", "1a068e2da9e4", "6x E")
