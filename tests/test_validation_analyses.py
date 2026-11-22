"""Tests of scripts/21_validation_analyses.py and addenda.models.validation_analyses on synthetic data (no real
report, label or score)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from addenda.models import validation_analyses as A  # noqa: E402

spec = importlib.util.spec_from_file_location("validation_analyses_script", ROOT / "scripts" / "21_validation_analyses.py")
V21 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V21)
V20 = V21.V20


def test_queue_matches_the_validation_evaluation_for_every_capacity():
    rng = np.random.default_rng(0)
    n = 5000
    y = (rng.random(n) < 0.05).astype(float)
    score = rng.normal(size=n) + 2 * y
    w = rng.integers(0, 3, n).astype(float)
    counts = A.Queue(score, 11).counts(y, w, V20.CAPACITIES)
    order = V20.rank_order(score, 11)
    ys, ws = y[order], w[order]
    cum_n, cum_tp = np.cumsum(ws), np.cumsum(ws * ys)
    for i, f in enumerate(V20.CAPACITIES):
        j, frac = V20.queue_cut(cum_n, f)
        expected = (cum_tp[j - 1] if j > 0 else 0.0) + frac * ys[j]
        assert counts["tp"][i] == pytest.approx(expected)
        assert counts["k"][i] == pytest.approx(f * w.sum())


def test_group_counts_add_up_to_the_queue():
    rng = np.random.default_rng(1)
    n = 3000
    y = (rng.random(n) < 0.1).astype(float)
    score = rng.normal(size=n)
    codes = rng.integers(0, 4, n)
    counts = A.Queue(score, 3).counts(y, np.ones(n), (0.03, 0.1), {"g": (codes, 4)})
    g = counts["groups"]["g"]
    assert g["tp"].sum(axis=1) == pytest.approx(counts["tp"])
    assert g["selected"].sum(axis=1) == pytest.approx(counts["k"])
    assert g["reports"].sum() == n and g["positives"].sum() == y.sum()


def test_reports_outside_the_population_are_counted_nowhere():
    codes, levels = A.encode(["a", "b", "a", "b"], inside=[True, True, False, True])
    assert levels == ["a", "b"] and codes.tolist() == [0, 1, 2, 1]
    counts = A.Queue(np.array([4.0, 3.0, 2.0, 1.0]), 0).counts(np.array([1.0, 0, 1, 1]), np.ones(4), (0.5,),
                                                                {"g": (codes, 2)})
    assert counts["groups"]["g"]["positives"].tolist() == [1.0, 1.0]


def test_mask_rebuilds_the_queue_on_the_remaining_reports():
    score = np.arange(10, dtype=float)
    y = np.zeros(10)
    y[9] = 1
    keep = np.ones(10, dtype=bool)
    keep[9] = False
    assert A.Queue(score, 0, keep).counts(y, np.ones(10), (0.1,))["positives"] == 0
    assert A.Queue(score, 0).counts(y, np.ones(10), (0.1,))["tp"][0] == 1


def test_net_benefit():
    assert A.net_benefit(10, 30, 50, 1000, 0.1) == pytest.approx(100 * (10 - 0.1 * 20) / 1000)
    assert A.net_benefit_all(50, 1000, 0.1) == pytest.approx(100 * (50 - 95) / 1000)
    assert A.net_benefit_random([0.1], 50, 1000, 0.0)[0] == pytest.approx(0.5)


def test_hide_and_evidence():
    assert A.hide(0) == 0 and A.hide(3) == "<10" and A.hide(12.4) == 12
    assert A.evidence(99).startswith("not reported")
    assert A.evidence(150).startswith("indicative") and A.evidence(300).startswith("interpreted")


def test_reference_level_skips_uninformative_levels():
    assert A.reference_level(["not_recorded", "white", "black"], np.array([900, 500, 200])) == 1
    assert A.reference_level(["not_recorded"], np.array([10])) is None


def test_bootstrap_uses_the_draws_of_the_validation_evaluation():
    rng = np.random.default_rng(2)
    subject = rng.integers(0, 40, 200)
    codes = pd.Series(subject).factorize()[0]
    ours = list(A.patient_draws(codes, 3, 7))
    gen = np.random.default_rng(7)
    n_subjects = codes.max() + 1
    for w in ours:
        expected = np.bincount(gen.integers(0, n_subjects, n_subjects), minlength=n_subjects)[codes]
        assert np.array_equal(w, expected)


def test_calibration_tools():
    rng = np.random.default_rng(3)
    s = rng.normal(size=20000)
    p = 1 / (1 + np.exp(-(s - 4)))
    y = (rng.random(20000) < p).astype(float)
    model = A.fit_isotonic(s, y)
    pred = model.predict(s)
    summary = A.calibration_summary(pred, y)
    assert abs(summary["mean_predicted_minus_observed_points"]) < 0.01
    rows = A.reliability(pred, y)
    assert len(rows) == A.CALIBRATION_BINS and rows[0]["bin"].startswith("1 of")
    queue = A.expected_in_queue(pred, y, s, 0, (0.03, 0.1))
    assert queue[0]["capacity_%"] == 3


def synthetic_data(n=6000, n_subjects=1500, seed=5):
    rng = np.random.default_rng(seed)
    subject = rng.integers(0, n_subjects, n)
    risk = rng.normal(size=n)
    y_ref = (rng.random(n) < 1 / (1 + np.exp(-(risk - 3.5)))).astype(float)
    y_c1 = y_ref * (rng.random(n) < 0.8)
    y_c3 = y_c1 * (rng.random(n) < 0.9)
    y = np.column_stack([y_ref, y_c1, y_c3])
    scores = {}
    for name, noise in (("B3", 1.2), ("GBM+text", 1.1), ("ENC", 1.0), ("Stacking", 0.8)):
        base = risk + rng.normal(scale=noise, size=n)
        scores[name] = np.column_stack([base, base + rng.normal(scale=0.1, size=n), base + rng.normal(scale=0.1, size=n)])
    scores["B1 exam-name"] = np.column_stack([np.round(risk + rng.normal(scale=2, size=n), 1)] * 3)
    scores["Fusion 50/50"] = V20.rank_fusion(scores["B3"], scores["ENC"])
    frame = pd.DataFrame({
        "subject_id": subject.astype(str),
        "gender": rng.choice(["F", "M"], n), "age_group": rng.choice(["17-29", "30-44", "80+"], n),
        "race_group_def": rng.choice(["white", "black", "not_recorded"], n, p=[0.7, 0.2, 0.1]),
        "insurance": rng.choice(["Medicare", "Private", "no_admission"], n),
        "marital_status": rng.choice(["MARRIED", "SINGLE", "no_admission"], n),
        "language_group_def": rng.choice(["english", "not_recorded"], n, p=[0.9, 0.1]),
        "has_linked_stay": rng.integers(0, 2, n), "anchor_year_group": rng.choice(["2008 - 2010", "2017 - 2019"], n),
        "modality_group": rng.choice(["ct", "xray", "mr"], n), "short_report": (rng.random(n) < 0.05).astype(int)})
    c3b = ((y_c1 == 1) & (rng.random(n) < 0.95)).astype(int)
    c3b_scores = {m: scores[m][:, 2] for m in scores}
    inline = rng.random(n) < 0.01
    cal_s = rng.normal(size=8000)
    cal_y = np.column_stack([(rng.random(8000) < 1 / (1 + np.exp(-(cal_s - 3.5)))).astype(float)] * 3)
    calibration = {"score": np.column_stack([cal_s] * 3), "y": cal_y}
    return V21.Data(scores, y, c3b, c3b_scores, frame["subject_id"].factorize()[0], frame, inline, calibration,
                    "Stacking", 11)


def test_all_analyses_run_end_to_end_and_respect_the_small_cell_rule():
    data = synthetic_data()
    payload = V21.run_all(data, ["B3", "GBM+text", "ENC", "Stacking"], 15, 3, log=lambda *_: None)
    text = json.dumps(payload, default=float)
    assert "NaN" not in text.replace("not estimable", "")
    sys.path.insert(0, str(ROOT / "tests"))
    from test_results_no_small_cells import ALLOWED_FIELDS, field_name, small_integers
    bad = [p for p in small_integers(json.loads(text)) if field_name(p) not in ALLOWED_FIELDS]
    assert not bad, bad[:5]
    assert {"main", "curves", "fairness", "S5_A_period_and_modality", "S6_short_reports_excluded", "S7_label_noise",
            "S11_c3b", "S10_decision_curve", "calibration"} <= set(payload)


def test_main_rows_cover_every_model_and_the_hypothesis_pairs():
    data = synthetic_data()
    models = ["Stacking", "B3", "GBM+text", "ENC", "Fusion 50/50", "B1 exam-name"]
    out = V21.main_analysis(data, models, 10, 1)
    assert len(out["rows"]) == len(models) * 3 * 3
    pairs = {r["pair"] for r in out["paired"]}
    assert {"Stacking - B1 exam-name", "B3 - B1 exam-name", "Stacking - B3"} <= pairs


def test_fairness_rows_hide_groups_below_100_positives():
    data = synthetic_data()
    rows = V21.group_analysis(data, ["Stacking", "B3", "B1 exam-name"], {"race": "race_group_def"},
                              {"all reports": None}, 10, 1, with_ranking=False)
    for row in rows:
        positives = row["positives"]
        small = positives == "<10" or positives == 0 or positives < 100
        assert ("by_capacity" in row) != small


def test_s7_only_adds_positives():
    data = synthetic_data()
    out = V21.s7_analysis(data, 10, 1)
    base = V21.compare_analysis(data, ["Stacking"], data.y, data.scores, None, 10, 1, [])
    s7 = {(r["model"], r["outcome"], r["capacity_%"]): r for r in out["rows"]}
    for r in base["rows"]:
        assert isinstance(s7[(r["model"], r["outcome"], r["capacity_%"])]["recall_%"], list)
