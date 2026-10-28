"""Sensitivity analyses S1, S3, S4, S8 (protocol 6f) on synthetic data: one change only, run order, writing rules."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from _models_synthetic import COLON, make_reports, write_processed
from addenda.models import sensitivity as SN

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
QUIET = lambda *_args, **_kwargs: None      # noqa: E731
PROV_OK = {"data_tag": "data-v1.1", "data_tag_is_ancestor": True, "clean_tree": True, "check_local_data_returncode": 0}


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_sens_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_s8_masks_the_workflow_keywords_only():
    text = "Addendum to follow. See addenda. Discussed at attending  review. Pending comparison, attend clinic."
    masked = SN.mask_keywords(text)
    assert "ddend" not in masked.lower() and "attending" not in masked.lower()
    assert "Pending comparison" in masked and "attend clinic" in masked


def test_s4_uses_the_impression_when_present():
    text = f"FINDINGS{COLON} lungs clear\n\nIMPRESSION{COLON} no acute process"
    assert SN.section_text(text) == "no acute process"
    assert SN.section_text("no headers at all") == "no headers at all"


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    s11, s12 = load_script("11_baselines"), load_script("12_gbm")
    saved_prefix = s11.S.EXPECTED_FOLD_HASH_PREFIX
    s11.S.EXPECTED_FOLD_HASH_PREFIX = ""
    root = tmp_path_factory.mktemp("sens")
    processed = write_processed(root / "processed", make_reports(n=3000, n_subjects=900, seed=11))
    with pytest.raises(s11.D.CheckFailed):                 # no main run yet
        s11.run_sensitivity(processed, root / "results", root, "S8", None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    main = s11.run(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    yield s11, s12, root, processed, main
    s11.S.EXPECTED_FOLD_HASH_PREFIX = saved_prefix


def test_text_sensitivities_write_their_files_and_change_b3(runs):
    s11, _, root, processed, main = runs
    for name in ("S8", "S4", "S1"):
        out = s11.run_sensitivity(processed, root / "results", root, name, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
        path = root / "results" / "models" / f"sensitivity_{name}_b3.json"
        content = json.loads(path.read_text())
        assert content["sensitivity"]["sensitivity"] == name and content["reference_model"] == "B3 TF-IDF LR"
        assert set(out["table"]["model"]) == {"B1 exam-name", "B3 TF-IDF LR", f"B3 TF-IDF LR [{name}]"}
        changed = [not np.allclose(out["oof"][(f"B3 TF-IDF LR [{name}]", o)], out["oof"][("B3 TF-IDF LR", o)])
                   for o in s11.S.OUTCOMES]
        assert any(changed), name
    with pytest.raises(FileExistsError):
        s11.run_sensitivity(processed, root / "results", root, "S8", None, False, n_boot=10, prov=PROV_OK, log=QUIET)


def test_identity_transform_reproduces_the_main_b3_exactly(runs, monkeypatch):
    s11, _, root, processed, _ = runs
    monkeypatch.setattr(s11.T, "B3_JOBS", 1)            # worker processes would import the real transform
    monkeypatch.setitem(SN.TRANSFORMS, "S8", lambda t: t)
    monkeypatch.setitem(SN.DESCRIPTIONS, "S8", "identity (test)")      # other settings key -> own run folder
    out = s11.run_sensitivity(processed, root / "results", root, "S8", None, True, n_boot=10, prov=PROV_OK, log=QUIET)
    for outcome in s11.S.OUTCOMES:                       # same folds, seeds and negative samples as the main run
        assert np.array_equal(out["oof"][("B3 TF-IDF LR [S8]", outcome)], out["oof"][("B3 TF-IDF LR", outcome)])


def test_s3_for_b2_and_gbm(runs):
    s11, s12, root, processed, _ = runs
    out = s11.run_sensitivity(processed, root / "results", root, "S3", None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    assert (root / "results" / "models" / "sensitivity_S3_b2.json").is_file()
    assert "B2 selected [S3]" in set(out["table"]["model"])
    with pytest.raises(s12.D.CheckFailed):                  # GBM S3 needs the structured run first
        s12.run_sensitivity_s3(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    s12.run(processed, root / "results", root, "structured", None, False, n_boot=10, groups=False, prov=PROV_OK, log=QUIET)
    gbm = s12.run_sensitivity_s3(processed, root / "results", root, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    assert (root / "results" / "models" / "sensitivity_S3_gbm.json").is_file()
    assert {"GBM full", "GBM full [S3]"} <= set(gbm["table"]["model"])


def test_debug_sensitivity_writes_nothing(runs):
    s11, _, root, processed, _ = runs
    before = sorted(p.name for p in (root / "results" / "models").iterdir())
    s11.run(processed, root / "results", root, 0.5, False, n_boot=10, prov=PROV_OK, log=QUIET)
    s11.run_sensitivity(processed, root / "results", root, "S4", 0.5, False, n_boot=10, prov=PROV_OK, log=QUIET)
    assert sorted(p.name for p in (root / "results" / "models").iterdir()) == before
