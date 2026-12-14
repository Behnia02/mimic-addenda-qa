"""Protocol 6x B additions to scripts/14_encoder_finetune.py: ModernBERT gets 2048 tokens and its own run key; ENC and
RadBERT keep their settings and run keys."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENC_KEY = "76a8a3eee794"        # ENC, --pos-repeat 2 (protocol 6i-c)
RADBERT_KEY = "db82039a5c32"    # RadBERT CV run (protocol 6w)


def load():
    spec = importlib.util.spec_from_file_location("enc14_modernbert_test", ROOT / "scripts" / "14_encoder_finetune.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_enc_and_radbert_keys_unchanged():
    enc, rad = set(), set()
    for micro in (4, 8, 16):
        m = load()
        m.apply_options(micro_batch=micro, pos_repeat=2)
        enc.add(m.run_key(None)[1])
        m = load()
        m.apply_options(micro_batch=micro, pos_repeat=2, base_model="radbert")
        rad.add(m.run_key(None)[1])
        assert m.MAX_LENGTH == 512 and m.SETTINGS["max_length"] == 512
    assert ENC_KEY in enc and RADBERT_KEY in rad


def test_modernbert_settings():
    m = load()
    m.apply_options(micro_batch=2, pos_repeat=2, base_model="modernbert")
    settings, key = m.run_key(None)
    assert m.MAX_LENGTH == 2048 and settings["max_length"] == 2048
    assert settings["model"] == "thomas-sounack/BioClinical-ModernBERT-base"
    assert settings["revision"] == "c3648aa87af95837c809e6f0c5f85d08160db437"
    assert settings["micro_batch"] == 2 and settings["accumulation"] == 8
    assert key not in (ENC_KEY, RADBERT_KEY)


def test_micro_batch_one_keeps_16_reports_per_step():
    m = load()
    m.apply_options(micro_batch=1, pos_repeat=2, base_model="modernbert")
    assert m.MICRO_BATCH * m.ACCUMULATION == 16 and m.CKPT_EVERY % m.ACCUMULATION == 0


def test_grad_checkpointing_gets_its_own_key():
    m = load()
    m.apply_options(micro_batch=2, pos_repeat=2, base_model="modernbert")
    plain = m.run_key(None)[1]
    m = load()
    m.apply_options(micro_batch=2, pos_repeat=2, base_model="modernbert", grad_checkpointing=True)
    assert m.GRAD_CHECKPOINTING and m.SETTINGS["grad_checkpointing"] is True and m.run_key(None)[1] != plain


class FakeTok:   # [CLS] = 1, [SEP] = 2
    cls_token_id, sep_token_id = 1, 2

    def __call__(self, texts, add_special_tokens, truncation):
        assert add_special_tokens is False
        return {"input_ids": [list(range(10, 10 + int(t))) for t in texts]}


def test_head_tail_at_2048():
    m = load()
    m.apply_options(base_model="modernbert")
    short, long = m.encode(FakeTok(), ["2000", "3000"])
    assert len(short) == 2002
    body = list(range(10, 3010))
    assert len(long) == 2048 and long[0] == 1 and long[-1] == 2
    assert list(long[1:129]) == body[:128] and list(long[129:-1]) == body[-1918:]


def test_micro_parts_split_only_above_the_budget():
    m = load()
    idx = np.array([5, 9])
    assert [p.tolist() for p in m.micro_parts(idx, [2048, 300], 0)] == [[5, 9]]          # 0 = never split
    assert [p.tolist() for p in m.micro_parts(idx, [2048, 300], 4096)] == [[5, 9]]       # 2 x 2048 = 4096 fits
    assert [p.tolist() for p in m.micro_parts(idx, [2048, 300], 2048)] == [[5], [9]]     # 4096 > 2048: split
    assert [p.tolist() for p in m.micro_parts(np.array([7]), [2048], 1)] == [[7]]        # one report: never split


def test_split_parts_give_the_same_loss():
    """The loss of the parts adds up to the loss of the micro-batch (sum over reports / fixed norm)."""
    m = load()
    rng = np.random.default_rng(3)
    per_report, w, norm = rng.random(2), np.array([1.0, 10.0]), 2 * 5.5
    whole = (w * per_report).sum() / norm
    parts = sum((w[p] * per_report[p]).sum() / norm for p in m.micro_parts(np.array([0, 1]), [2048, 2048], 2048))
    assert np.isclose(whole, parts)


def test_split_and_score_batch_are_not_settings():
    m = load()
    m.apply_options(micro_batch=2, pos_repeat=2, base_model="modernbert")
    assert not any("split" in k or "score_batch" in k for k in m.SETTINGS)
