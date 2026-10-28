"""tools/leak_check_c1.py on synthetic text: tier rules, counts, effect re-evaluation, writing rules."""

import importlib.util
from pathlib import Path

import pytest

from _models_synthetic import make_reports, write_processed

ROOT = Path(__file__).resolve().parents[1]
QUIET = lambda *_args, **_kwargs: None      # noqa: E731
PROV_OK = {"data_tag": "data-v1.1", "data_tag_is_ancestor": True, "clean_tree": True, "check_local_data_returncode": 0}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LC = load(ROOT / "tools" / "leak_check_c1.py", "leak_check_test")


@pytest.mark.parametrize("text, expected", [
    ("lungs clear. Addendum - comparison with prior shows no change", "T1"),
    ("lungs clear.\nAddendum -- see below", "T1"),
    ("lungs clear\nAddendum\nnew finding discussed with team", "T2"),
    ("lungs clear\nAddendum will follow once priors arrive", "T3"),
    ("an addendum will follow", "T3"),
    ("an addended report", "T3"),
    ("lungs clear, no acute process", "none"),
    ("", "none"),
])
def test_tiers(text, expected):
    assert LC.tier(text) == expected


def test_counts_and_effect_on_synthetic_data(tmp_path):
    s11 = load(ROOT / "scripts" / "11_baselines.py", "s11_leak_test")
    saved = s11.S.EXPECTED_FOLD_HASH_PREFIX
    s11.S.EXPECTED_FOLD_HASH_PREFIX = ""
    try:
        processed = write_processed(tmp_path / "processed", make_reports(n=3000, n_subjects=900, seed=21))
        with pytest.raises(LC.D.CheckFailed):              # effect needs the main-run checkpoints
            LC.run(processed, tmp_path / "results", tmp_path, True, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
        s11.run(processed, tmp_path / "results", tmp_path, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
        out = LC.run(processed, tmp_path / "results", tmp_path, True, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
        assert (tmp_path / "results" / "leak_check_c1_counts.json").is_file()
        assert (tmp_path / "results" / "leak_check_c1_effect.json").is_file()
        assert {r["tier"] for r in out["counts"]} == {"T1", "T2", "T3", "none"}
        assert {r["evaluation_set"] for r in out["lead"]} == {"all", "E1", "E2", "E3"}
        assert set(out["decision"]["lead_change_E3_minus_all"]) == {"reference", "c1", "c3"}
        assert (out["tiers"] == "T3").sum() > 0             # "addendum to follow" in the synthetic text
        with pytest.raises(FileExistsError):
            LC.run(processed, tmp_path / "results", tmp_path, False, None, False, n_boot=10, prov=PROV_OK, log=QUIET)
    finally:
        s11.S.EXPECTED_FOLD_HASH_PREFIX = saved
