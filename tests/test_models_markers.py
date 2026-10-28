"""BM (marker-only baseline) and S11 (scores against c3b) of protocol section 6h on synthetic data."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _models_synthetic import make_reports, write_processed
from addenda.models import markers as MK

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
QUIET = lambda *_args, **_kwargs: None      # noqa: E731
PROV_OK = {"data_tag": "data-v1.1", "data_tag_is_ancestor": True, "clean_tree": True, "check_local_data_returncode": 0}


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_markers_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_c3b_keeps_birads_and_retrieval_but_drops_announced_and_pending():
    df = pd.DataFrame({"has_unplanned_addendum": [1, 1, 1, 1, 0], "marker_announced": [0, 1, 0, 0, 0],
                       "marker_comparison_pending": [0, 0, 1, 0, 0], "marker_birads0": [0, 0, 0, 1, 0],
                       "marker_prior_retrieval": [1, 0, 0, 0, 0], "has_unannounced_unplanned_addendum": [0, 0, 0, 0, 0]})
    assert MK.c3b_labels(df).tolist() == [1, 0, 0, 1, 0]
    assert MK.nesting(df, MK.c3b_labels(df)) == {"c3b_not_in_c1": 0, "c3_not_in_c3b": 0}


def test_bm_uses_only_the_markers():
    f = make_reports(n=1500, n_subjects=500, seed=3)
    train, test = f.iloc[:1000], f.iloc[1000:].copy()
    before = MK.score_bm(train, test, "has_addendum", 0)
    test["main_exam_name"], test["has_addendum"] = "EXAM 99", 1 - test["has_addendum"]
    assert np.array_equal(before, MK.score_bm(train, test, "has_addendum", 0))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    s11 = load_script("11_baselines")
    saved_prefix = s11.S.EXPECTED_FOLD_HASH_PREFIX
    s11.S.EXPECTED_FOLD_HASH_PREFIX = ""
    root = tmp_path_factory.mktemp("markers")
    processed = write_processed(root / "processed", make_reports(n=3000, n_subjects=900, seed=13))
    with pytest.raises(s11.D.CheckFailed):
        s11.run_bm(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    s11.run(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    yield s11, root, processed
    s11.S.EXPECTED_FOLD_HASH_PREFIX = saved_prefix


def test_bm_file_has_three_outcomes_and_the_pairs(runs):
    s11, root, processed = runs
    out = s11.run_bm(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    content = json.loads((root / "results" / "models" / "bm_marker_baseline.json").read_text())
    assert set(out["table"]["outcome"]) == {"reference", "c1", "c3b"}
    assert set(out["table"]["model"]) == {"B1 exam-name", "BM markers", "B3 TF-IDF LR"}
    assert set(content["bm_coefficients_all_train"]) == {"reference", "c1", "c3b"}
    assert any("BM markers - B1 exam-name" in r for r in content["bootstrap"])
    with pytest.raises(FileExistsError):
        s11.run_bm(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)


def test_s11_needs_gbm_text_then_scores_without_refit(runs):
    s11, root, processed = runs
    with pytest.raises(s11.D.CheckFailed):
        s11.run_s11(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    s12 = load_script("12_gbm")
    s12.run(processed, root / "results", root, "structured", None, False, n_boot=10, groups=False, prov=PROV_OK, log=QUIET)
    s12.run(processed, root / "results", root, "text", None, False, n_boot=10, groups=False, prov=PROV_OK, log=QUIET)
    out = s11.run_s11(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    assert (root / "results" / "models" / "s11_c3b.json").is_file()
    assert set(out["table"]["outcome"]) == {"c3b"}
    assert {"B3 TF-IDF LR [c1]", "B3 TF-IDF LR [c3]", "GBM+text [c1]", "GBM+text [c3]"} <= set(out["table"]["model"])
    df, _, fhash, ohash = s11.prepare(processed, None, QUIET)
    b3 = s11.main_run_scores(processed, df, df["fold"].to_numpy(), fhash, ohash, False)
    assert np.array_equal(out["scores"]["B3 TF-IDF LR [c3]"], b3["has_unannounced_unplanned_addendum"])


def test_debug_runs_write_nothing(runs):
    s11, root, processed = runs
    before = sorted(p.name for p in (root / "results" / "models").iterdir())
    s11.run(processed, root / "results", root, 0.5, False, n_boot=10, prov=PROV_OK, log=QUIET)
    s11.run_bm(processed, root / "results", root, 0.5, False, n_boot=10, prov=PROV_OK, log=QUIET)
    s11.run_s11(processed, root / "results", root, 0.5, False, n_boot=10, prov=PROV_OK, log=QUIET)
    assert sorted(p.name for p in (root / "results" / "models").iterdir()) == before
