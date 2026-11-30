"""Protocol 6w additions to scripts/16_encoder_final.py and scripts/19_stacking_final.py: the default (ENC) path keeps
its settings and run keys; another base model needs its own CV run and final fit."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENC_FINAL_KEY = "4eae0928eea5"   # ENC final fit (decision log, 2026-11-19)


def load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def final_key(s16, ft_settings) -> str:
    return s16.load_ft().sha(json.dumps({**ft_settings, "debug_frac": None}, sort_keys=True))[:12]


def test_16_default_path_reproduces_the_enc_final_key():
    keys = set()
    for micro in (4, 8, 16):
        s16 = load("s16_default_test", "scripts/16_encoder_final.py")
        ft = s16.load_ft()
        settings = s16.configure(ft, 2, micro)
        keys.add(ft.sha(json.dumps({**settings, "debug_frac": None}, sort_keys=True))[:12])
    assert ENC_FINAL_KEY in keys


def test_16_other_base_model_gets_its_own_key():
    s16 = load("s16_radbert_test", "scripts/16_encoder_final.py")
    ft = s16.load_ft()
    if not ft.BASE_MODELS["radbert"][1]:
        pytest.skip("RadBERT revision not filled in")
    settings = s16.configure(ft, 2, 8, "radbert")
    key = ft.sha(json.dumps({**settings, "debug_frac": None}, sort_keys=True))[:12]
    assert settings["base_model"] == "radbert" and settings["final_fit"] and key != ENC_FINAL_KEY


def test_16_unknown_base_model_stops():
    s16 = load("s16_unknown_test", "scripts/16_encoder_final.py")
    with pytest.raises(SystemExit):
        s16.configure(s16.load_ft(), 2, 8, "no-such-model")


def make_final(tmp_path: Path, key: str, base_model=None, order="133ff4e0639e"):
    scores = tmp_path / "scores"
    scores.mkdir(exist_ok=True)
    (scores / f"encoder_final_{order}_{key}_full_validation.parquet").write_text("x")
    folder = tmp_path / "dev_checkpoints" / f"encfinal_{order}_{key}_full"
    folder.mkdir(parents=True, exist_ok=True)
    settings = {} if base_model is None else {"base_model": base_model}
    (folder / "final_meta.json").write_text(json.dumps({"settings": settings}))


def make_cv(tmp_path: Path, run: str, base_model=None):
    folder = tmp_path / "dev_checkpoints" / run
    folder.mkdir(parents=True, exist_ok=True)
    settings = {} if base_model is None else {"base_model": base_model}
    (folder / "fold0_meta.json").write_text(json.dumps({"settings": settings}))


def test_19_default_uses_the_enc_final_fit_even_with_other_final_fits_present(tmp_path):
    s19 = load("s19_default_test", "scripts/19_stacking_final.py")
    make_final(tmp_path, ENC_FINAL_KEY)
    make_final(tmp_path, "aaaaaaaaaaaa", "radbert")
    path = s19.encoder_final_file(tmp_path, "133ff4e0639e" + "0" * 52, "bioclinicalbert", None)
    assert ENC_FINAL_KEY in path.name


def test_19_other_base_model_needs_its_final_key(tmp_path):
    s19 = load("s19_needs_key_test", "scripts/19_stacking_final.py")
    with pytest.raises(s19.CheckFailed):
        s19.encoder_final_file(tmp_path, "133ff4e0639e", "radbert", None)


def test_19_runs_must_match_the_base_model(tmp_path):
    s19 = load("s19_match_test", "scripts/19_stacking_final.py")
    make_final(tmp_path, "bbbbbbbbbbbb", "radbert")
    final = tmp_path / "scores" / "encoder_final_133ff4e0639e_bbbbbbbbbbbb_full_validation.parquet"
    make_cv(tmp_path, "encft_radbert_run", "radbert")
    make_cv(tmp_path, "encft_enc_run", None)
    s19.check_encoder_runs(tmp_path, "encft_radbert_run", final, "radbert")          # matching: no error
    with pytest.raises(s19.CheckFailed):
        s19.check_encoder_runs(tmp_path, "encft_enc_run", final, "radbert")          # CV run of ENC with RadBERT final
    make_final(tmp_path, ENC_FINAL_KEY)
    enc_final = tmp_path / "scores" / f"encoder_final_133ff4e0639e_{ENC_FINAL_KEY}_full_validation.parquet"
    with pytest.raises(s19.CheckFailed):
        s19.check_encoder_runs(tmp_path, "encft_radbert_run", enc_final, "radbert")  # RadBERT CV run with ENC final
