"""--base-model of scripts/14_encoder_finetune.py (protocol 6w): the default path keeps the ENC settings and run key."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENC_KEY = "76a8a3eee794"   # ENC with --pos-repeat 2 (protocol 6i-c)


def load():
    spec = importlib.util.spec_from_file_location("enc14_base_test", ROOT / "scripts" / "14_encoder_finetune.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_settings_unchanged():
    m = load()
    m.apply_options()
    assert "base_model" not in m.SETTINGS
    assert m.SETTINGS["model"] == "emilyalsentzer/Bio_ClinicalBERT"
    assert m.SETTINGS["revision"] == "d5892b39a4adaed74b92212a44081509db72f87b"


def test_default_path_reproduces_the_enc_run_key():
    keys = set()
    for micro in (4, 8, 16):
        for keep in (False, True):
            m = load()
            m.apply_options(micro_batch=micro, pos_repeat=2, keep_weights=keep)
            keys.add(m.run_key(None)[1])
    assert ENC_KEY in keys


def test_other_base_model_gets_its_own_key():
    m = load()
    m.BASE_MODELS["radbert"] = (m.BASE_MODELS["radbert"][0], "0" * 40)
    m.apply_options(micro_batch=8, pos_repeat=2, base_model="radbert")
    settings, key = m.run_key(None)
    assert settings["base_model"] == "radbert" and settings["model"].startswith("UCSD-VA-health/")
    assert key != ENC_KEY


def test_missing_revision_stops():
    m = load()
    if m.BASE_MODELS["radbert"][1]:
        pytest.skip("revision filled in")
    with pytest.raises(SystemExit):
        m.apply_options(base_model="radbert")


class FakeTok:   # RoBERTa-style ids: <s> = 0, </s> = 2
    cls_token_id, sep_token_id = 0, 2

    def __call__(self, texts, add_special_tokens, truncation):
        assert add_special_tokens is False
        return {"input_ids": [list(range(10, 10 + int(t))) for t in texts]}


def test_encode_head_tail_with_roberta_style_ids():
    m = load()
    short, long = m.encode(FakeTok(), ["300", "900"])
    assert len(short) == 302 and short[0] == 0 and short[-1] == 2
    body = list(range(10, 910))
    assert len(long) == 512 and long[0] == 0 and long[-1] == 2
    assert list(long[1:129]) == body[:128] and list(long[129:-1]) == body[-382:]


def test_radbert_tokenizer_if_cached():
    transformers = pytest.importorskip("transformers")
    m = load()
    name, revision = m.BASE_MODELS["radbert"]
    if not revision:
        pytest.skip("revision not filled in")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    except Exception:
        pytest.skip("RadBERT tokenizer not in the local cache")
    assert tok.num_special_tokens_to_add(pair=False) == 2
    assert tok.pad_token_id not in (None, 0)
    (ids,) = m.encode(tok, ["Impression: no acute findings. " * 200])
    assert len(ids) == 512 and ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id
