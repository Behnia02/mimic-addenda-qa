"""Synthetic tests for --pos-repeat of scripts/14_encoder_finetune.py (no MIMIC data, no GPU)."""
import importlib.util
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ft14", REPO_ROOT / "scripts" / "14_encoder_finetune.py")
ft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ft)

Y = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0], dtype=np.float32)
SAMPLE = np.array([0, 1, 3, 4, 7, 9])                       # three positives, three sampled negatives


def test_repeat_1_is_the_current_design():
    assert ft.training_items(SAMPLE, Y, 1) is SAMPLE
    w = ft.example_weights(Y, 1)
    assert np.allclose(w[Y == 1], 1.0) and np.allclose(w[Y == 0], 1.0 / ft.NEG_FRAC)


def test_positives_appear_repeat_times_and_negatives_once():
    for r in (2, 3):
        items = ft.training_items(SAMPLE, Y, r)
        counts = np.bincount(items, minlength=len(Y))
        assert counts[[0, 3, 7]].tolist() == [r, r, r]
        assert counts[[1, 4, 9]].tolist() == [1, 1, 1]
        assert counts[[2, 5, 6, 8]].sum() == 0              # reports outside the sample never enter


def test_total_weight_per_class_is_unchanged():
    base = ft.example_weights(Y, 1)[SAMPLE]
    for r in (2, 3):
        items = ft.training_items(SAMPLE, Y, r)
        w = ft.example_weights(Y, r)[items]
        assert np.isclose(w[Y[items] == 1].sum(), base[Y[SAMPLE] == 1].sum())
        assert np.isclose(w[Y[items] == 0].sum(), base[Y[SAMPLE] == 0].sum())
