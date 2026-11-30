"""Protocol 6w additions to tools/fusion_stacking.py: the decision rule and the unchanged default path."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("fusion_stacking_6w_test", ROOT / "tools" / "fusion_stacking.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PAIR = "Stacking (RadBERT) - Stacking (ENC)"


def rows(cells: dict, capacity: int = 10):
    return [{"pair": PAIR, "outcome": o, "capacity_%": capacity, "recall_%_difference": c} for o, c in cells.items()]


def test_accepted_with_two_of_three():
    m = load()
    paired = rows({"reference": [1.2, 0.4, 2.0], "c1": [1.0, 0.1, 1.9], "c3": [0.5, -0.3, 1.3]})
    d = m.decision_6w(paired, PAIR, ("reference", "c1", "c3"))
    assert d["outcomes with at least +1 point and CI above 0"] == 2 and d["accepted (at least 2 of 3)"]


def test_not_accepted_below_one_point_or_ci_touching_zero():
    m = load()
    paired = rows({"reference": [0.9, 0.3, 1.5], "c1": [1.4, 0.0, 2.8], "c3": [2.0, 1.0, 3.0]})
    d = m.decision_6w(paired, PAIR, ("reference", "c1", "c3"))
    assert d["outcomes with at least +1 point and CI above 0"] == 1 and not d["accepted (at least 2 of 3)"]


def test_suppressed_cell_does_not_pass():
    m = load()
    paired = rows({"reference": "<10", "c1": [1.5, 0.5, 2.5], "c3": "<10"})
    d = m.decision_6w(paired, PAIR, ("reference", "c1", "c3"))
    assert not d["accepted (at least 2 of 3)"]


def test_decision_reads_only_the_10_percent_rows():
    m = load()
    paired = rows({"reference": [5.0, 4.0, 6.0], "c1": [5.0, 4.0, 6.0], "c3": [5.0, 4.0, 6.0]}, capacity=3) + \
        rows({"reference": [0.2, -0.5, 0.9], "c1": [0.2, -0.5, 0.9], "c3": [0.2, -0.5, 0.9]})
    assert not m.decision_6w(paired, PAIR, ("reference", "c1", "c3"))["accepted (at least 2 of 3)"]


def test_default_path_constants_unchanged():
    m = load()
    assert m.ENC_KEY == "76a8a3eee794" and m.C_VALUE == 1000.0
    assert m.FEATURES == ("x_B3", "x_ENC", "truncated", "truncated * x_B3", "truncated * x_ENC")
    assert m.DEFAULT_BASE == "bioclinicalbert"
