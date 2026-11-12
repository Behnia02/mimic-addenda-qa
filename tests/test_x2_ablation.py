"""X2 ablation (protocol 6m) on synthetic data: rule applied per model and outcome, aggregates only, debug writes nothing."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from _models_synthetic import COLON, make_reports, write_processed

ROOT = Path(__file__).resolve().parents[1]
QUIET = lambda *_args, **_kwargs: None      # noqa: E731
PROV_OK = {"data_tag": "data-v1.1", "data_tag_is_ancestor": True, "clean_tree": True, "check_local_data_returncode": 0}


def report(findings, impression):
    return f"FINDINGS{COLON} {findings}\n\nIMPRESSION{COLON} {impression}"     # headers built at run time


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("x2_ablation_test", ROOT / "tools" / "x2_ablation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    saved = module.S.EXPECTED_FOLD_HASH_PREFIX
    module.S.EXPECTED_FOLD_HASH_PREFIX = ""
    frame = make_reports(n=6000, n_subjects=1800, seed=31)
    rng = np.random.default_rng(4)
    knee = rng.random(len(frame)) < 0.5
    conflict = knee & (rng.random(len(frame)) < 0.2)
    frame.loc[knee, "main_exam_name"] = "MR KNEE LEFT"
    frame.loc[knee, "text_clean"] = [report("left knee", "right knee effusion" if c else "left knee effusion")
                                     for c in conflict[knee]]
    lift = conflict & (rng.random(len(frame)) < 0.5)                  # conflicts get addenda far more often
    for column in ("has_addendum", "has_unplanned_addendum", "has_unannounced_unplanned_addendum"):
        frame.loc[lift, column] = 1
    root = tmp_path_factory.mktemp("x2")
    processed = write_processed(root / "processed", frame)
    _, _, fhash, _ = module.prepare(processed, None, QUIET)
    models = root / "results" / "models"
    models.mkdir(parents=True)
    selected = {"reference": {"use_f5": True, "use_f7": False}, "c1": {"use_f5": True, "use_f7": False},
                "c3": {"use_f5": False, "use_f7": False}}
    (root / "results" / "ablation_b2.json").write_text(json.dumps({"fold_assignment_sha256": fhash, "selected_b2": selected}))
    params = {"num_leaves": 15, "min_child_samples": 100, "colsample_bytree": 1.0, "subsample": 1.0, "reg_lambda": 1.0,
              "cat_smooth": 10, "trees_full": 40}
    choices = [{"outcome": label, "fold": f, "config": 0, **params} for label in ("reference", "c1", "c3") for f in range(5)]
    (models / "gbm_structured_cv.json").write_text(json.dumps({"fold_assignment_sha256": fhash, "choices": choices,
                                                               "summary": []}))
    yield module, root, processed
    module.S.EXPECTED_FOLD_HASH_PREFIX = saved


def test_planted_conflict_is_kept_and_output_has_no_small_cells(setup):
    module, root, processed = setup
    out = module.run(processed, root / "results", root, prov=PROV_OK, n_jobs=1, log=QUIET)
    content = json.loads((root / "results" / "models" / "x2_ablation.json").read_text())
    assert {(d["model"], d["outcome"]) for d in content["decisions"]} == {
        (m, o) for m in ("B2 selected", "GBM full") for o in ("reference", "c1", "c3")}
    keep = {(d["model"], d["outcome"]): d["keep"] for d in content["decisions"]}
    assert keep[("B2 selected", "reference")] and keep[("GBM full", "reference")]
    assert all(r["difference_points"] > 0 for r in content["recall_differences"]
               if r["outcome"] == "reference" and r["capacity_%"] == 3)
    small = importlib.util.spec_from_file_location("small_x2", ROOT / "tests" / "test_results_no_small_cells.py")
    cells = importlib.util.module_from_spec(small)
    small.loader.exec_module(cells)
    assert not [p for p in cells.small_integers(content) if cells.field_name(p) not in cells.ALLOWED_FIELDS]
    assert not np.isnan(out["oof"][("GBM full + X2", "has_addendum")]).any()


def test_without_x2_equals_the_main_b2_scorer(setup):
    module, root, processed = setup
    df, _, _, _ = module.prepare(processed, 0.5, QUIET)
    df = df.assign(x2=0)
    folds = df["fold"].to_numpy()
    a = module.run_cv(df, folds, "m", module.make_b2(True, False), ["has_addendum"], 7)
    b = module.run_cv(df, folds, "m", module.make_b2_x2(True, False), ["has_addendum"], 7)
    assert [round(r["auprc"], 6) for r in a] == [round(r["auprc"], 6) for r in b]      # a constant X2 changes nothing


def test_reproduction_flags_a_difference():
    import pandas as pd
    spec = importlib.util.spec_from_file_location("x2_ablation_repro", ROOT / "tools" / "x2_ablation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    table = pd.DataFrame([{"model": "GBM full", "outcome": "c1", "capacity_%": 3, "recall_%": 23.60}])
    ok = module.reproduction(table, [{"model": "GBM full", "outcome": "c1", "capacity_%": 3, "recall_%": 23.57}])
    bad = module.reproduction(table, [{"model": "GBM full", "outcome": "c1", "capacity_%": 3, "recall_%": 23.40}])
    assert ok[0]["within_tolerance"] and not bad[0]["within_tolerance"]


def test_debug_run_writes_nothing(setup):
    module, root, processed = setup
    module.run(processed, root / "results", root, debug_frac=0.5, prov=PROV_OK, n_jobs=1, log=QUIET, overwrite=True)
    content = json.loads((root / "results" / "models" / "x2_ablation.json").read_text())
    assert content["provenance"] == PROV_OK            # still the full run's file
