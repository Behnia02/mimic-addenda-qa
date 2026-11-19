"""Synthetic tests for scripts/16_encoder_final.py (no MIMIC data, no torch; run from the repository root with pytest)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def final():
    return load("encoder_final", "16_encoder_final.py")


@pytest.fixture()
def data(tmp_path, final):
    """Six patients (two per split), two reports each; one validation report is addendum-only. No label column."""
    ft = final.load_ft()
    subjects = [f"s{i}" for i in range(6)]
    split = ["train", "train", "validation", "validation", "test", "test"]
    notes = [f"n{i}" for i in range(12)]
    pd.DataFrame({"note_id": notes, "subject_id": np.repeat(subjects, 2)}).to_parquet(tmp_path / "dataset.parquet")
    pd.DataFrame({"subject_id": subjects, "split": split}).to_parquet(tmp_path / "subject_split.parquet")
    pd.DataFrame({"note_id": notes[::-1], "addendum_only_report": [0] * 6 + [1] + [0] * 5,   # n5 is addendum-only
                  "rules_version": ft.RULES_VERSION, "cleaning_rule": "R1",
                  "text_clean": [f"text of {n}" for n in notes[::-1]]}).to_parquet(tmp_path / "text_clean.parquet")
    return tmp_path, ft


def test_split_cohort_keeps_only_the_split_and_reads_no_label(final, data):
    processed, ft = data
    cohort = final.split_cohort(processed, "validation", ft)           # the dataset file has no outcome column at all
    assert list(cohort.note_id) == ["n4", "n6", "n7"]                   # s2, s3 without the addendum-only n5
    assert cohort.n == 3 and cohort.n_subjects == 2
    assert list(cohort.position[["n4", "n6", "n7"]]) == [0, 1, 2]
    assert cohort.order_hash == ft.sha("n4\nn6\nn7")
    assert not hasattr(cohort, "y")


def test_split_cohort_stops_on_another_text_version(final, data):
    processed, ft = data
    clean = pd.read_parquet(processed / "text_clean.parquet")
    clean["cleaning_rule"] = "R2"
    clean.to_parquet(processed / "text_clean.parquet")
    with pytest.raises(SystemExit, match="R1"):
        final.split_cohort(processed, "validation", ft)


def test_the_test_split_is_refused(final):
    with pytest.raises(SystemExit, match="test split is not scored"):
        final.main(["--pos-repeat", "2", "--split", "test", "--debug-frac", "0.5"])


def test_pos_repeat_has_no_default(final):
    with pytest.raises(SystemExit):
        final.parse_args([])


def test_settings_mark_the_final_fit_and_never_match_a_cv_run(final):
    cv = load("encoder_finetune_cv", "14_encoder_finetune.py")
    cv_settings = {**cv.SETTINGS, "pos_repeat": 2, "debug_frac": None}
    ft = final.load_ft()
    settings = {**final.configure(ft, 2, 4), "debug_frac": None}
    assert settings["pos_repeat"] == 2 and ft.POS_REPEAT == 2 and "final_fit" in settings
    assert (ft.MICRO_BATCH, ft.ACCUMULATION) == (4, 4)
    key = lambda s: ft.sha(json.dumps(s, sort_keys=True))[:12]
    assert key(settings) != key(cv_settings)                            # own run folder, CV runs untouched
    other = final.load_ft()
    assert key({**final.configure(other, 3, 4), "debug_frac": None}) != key(settings)
    assert "pos_repeat" not in final.configure(final.load_ft(), 1, 4)


def test_fold_5_holds_out_nothing_and_samples_the_whole_cohort(final):
    """The training sample `train_fold` builds for fold 5: all positives of every fold plus about 10 % of negatives."""
    ft = final.load_ft()
    rng = np.random.default_rng(0)
    n = 20_000
    cohort = SimpleNamespace(n=n, fold=rng.integers(0, 5, n).astype(np.int8), y_ref=(rng.random(n) < 0.05).astype(np.float32))
    is_test = cohort.fold == final.FINAL_FOLD
    assert not is_test.any()
    draw = np.random.default_rng(ft.SEED + final.FINAL_FOLD).random(n)   # as train_fold
    in_sample = ~is_test & ((cohort.y_ref == 1) | (draw < ft.NEG_FRAC))
    assert in_sample[cohort.y_ref == 1].all()
    assert set(np.unique(cohort.fold[in_sample])) == {0, 1, 2, 3, 4}
    share = in_sample[cohort.y_ref == 0].mean()
    assert 0.08 < share < 0.12


def test_scoring_fills_every_report_and_resumes(final, data, tmp_path):
    """score_split with a stand-in model: every report of the split gets its scores, in cohort order."""
    processed, ft = data
    cohort = final.split_cohort(processed, "validation", ft)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / f"fold{final.FINAL_FOLD}_model.pt").write_bytes(b"")

    class Logits:
        def __init__(self, a): self.a = a
        def float(self): return self
        def cpu(self): return self
        def numpy(self): return self.a

    class Model:
        def load_state_dict(self, state): pass
        def eval(self): pass
        def __call__(self, ids, mask):                       # score = number of tokens of the report, three times
            return SimpleNamespace(logits=Logits(np.repeat(np.array([[len(x)] for x in ids], dtype=np.float32), 3, axis=1)))

    class Ctx:
        def __enter__(self): return self
        def __exit__(self, *a): return False

    torch = SimpleNamespace(load=lambda *a, **k: {}, inference_mode=lambda: Ctx())

    class Tok:
        cls_token_id, sep_token_id = 1, 2
        def __call__(self, texts, add_special_tokens=False, truncation=False):
            return {"input_ids": [[7] * int(t.split("n")[-1]) for t in texts]}   # "text of n6" -> 6 tokens

    env = SimpleNamespace(torch=torch, tok=Tok(), new_model=lambda seed: Model(), batch=lambda arrays: (arrays, None),
                          sync=lambda: None, empty_cache=lambda: None)
    rows, scores = final.score_split(ft, env, processed, run_dir, cohort, "validation", None)
    assert list(rows) == [0, 1, 2]
    assert scores.shape == (3, 3)
    assert list(scores[:, 0]) == [4 + 2, 6 + 2, 7 + 2]       # n4, n6, n7 with [CLS] and [SEP]
