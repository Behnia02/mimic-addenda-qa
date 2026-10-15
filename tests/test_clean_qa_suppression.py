"""Synthetic tests for the suppression helper in scripts/04_clean_qa.py (finding 21).

No MIMIC data is used.
"""
import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "04_clean_qa.py"


def load_qa():
    spec = importlib.util.spec_from_file_location("clean_qa_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


QA = load_qa()


def cells(n_neg, n_pos):
    """Mask that selects n_neg negatives and n_pos positives (plus unselected rows)."""
    y = pd.Series([0] * (n_neg + 50) + [1] * (n_pos + 50))
    mask = pd.Series([True] * n_neg + [False] * 50 + [True] * n_pos + [False] * 50)
    return mask, y


def test_small_positive_cell_hides_both_cells_and_keeps_total():
    out = QA.by_outcome(*cells(10, 4))
    assert out == {"0": "<10", "1": "<10", "all": 14}


def test_small_negative_cell_hides_both_cells_and_keeps_total():
    out = QA.by_outcome(*cells(3, 25))
    assert out == {"0": "<10", "1": "<10", "all": 28}


def test_no_small_cell_shows_everything():
    out = QA.by_outcome(*cells(483, 73))
    assert out == {"0": 483, "1": 73, "all": 556}


def test_zero_cells_are_not_suppressed():
    out = QA.by_outcome(*cells(0, 12))
    assert out == {"0": 0, "1": 12, "all": 12}


def test_small_total_is_hidden():
    out = QA.by_outcome(*cells(2, 3))
    assert out == {"0": "<10", "1": "<10", "all": "<10"}


def test_no_hidden_cell_can_be_derived_from_the_total():
    for n_neg in range(0, 30):
        for n_pos in range(0, 30):
            out = QA.by_outcome(*cells(n_neg, n_pos))
            visible = [v for k, v in out.items() if k != "all" and isinstance(v, int)]
            hidden = [k for k, v in out.items() if k != "all" and v == "<10"]
            # if exactly one outcome cell were hidden while the other and the total
            # were visible, the hidden one could be computed by subtraction
            assert not (len(hidden) == 1 and len(visible) == 1 and isinstance(out["all"], int))