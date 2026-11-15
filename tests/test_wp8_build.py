"""WP8 build (protocol 6l-c): adoption rule of the GBM+text refit with the round-2 inputs."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "12_gbm.py"


def load_script():
    spec = importlib.util.spec_from_file_location("gbm_script_wp8_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(values):
    key = "GBM+text [WP8] - GBM+text"
    out = [{"outcome": o, "capacity_%": 3, "metric": "recall_%", key: v} for o, v in values.items()]
    out.append({"outcome": "reference", "capacity_%": 10, "metric": "recall_%", key: (5.0, 4.0, 6.0)})
    return out


def test_adoption_needs_two_outcomes_with_one_point_and_interval_above_zero():
    g = load_script()
    pair = ("GBM+text [WP8]", "GBM+text")
    assert g.adoption(rows({"reference": (1.2, 0.4, 2.0), "c1": (1.0, 0.1, 1.9), "c3": (0.3, -0.5, 1.1)}), pair)["adopted"]
    assert not g.adoption(rows({"reference": (1.2, 0.4, 2.0), "c1": (0.9, 0.1, 1.7), "c3": (1.5, -0.1, 3.0)}), pair)["adopted"]


def test_wp8_inputs_are_t1_t3_t4():
    g = load_script()
    assert g.WP8_INPUTS == ("T1", "T3", "T4")
