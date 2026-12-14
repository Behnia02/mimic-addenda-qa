"""Pure parts of llm/pipeline/build_mimic_cases.py, on synthetic values only (no MIMIC data, no pandas)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from core import cases as store

PATH = Path(__file__).resolve().parents[1] / "pipeline" / "build_mimic_cases.py"
spec = importlib.util.spec_from_file_location("build_mimic_cases", PATH)
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


def info(**changes):
    base = {"source": "queue", "note_id": "SYNTH-1", "exam_type": "CT Chest", "exam_date": "2026-03-02",
            "report_text": "Synthetic sentence written for this test.", "rank_position": 12,
            "top_percent": 0.01, "in_queue": True, "risk": 0.12, "risk_c1": 0.08, "risk_c3": 0.07,
            "b3_top_percent": 0.5, "encoder_top_percent": 0.2, "truncated": False, "rule_flags": ["hedging"],
            "y": [True, True, False], "addendum_type": "added_finding", "modality": "CT",
            "care_setting": "Inpatient", "age_group": "60-69", "sex": "F", "approx_exam_year": 2015, "n_words": 8,
            "risk_vs_average": 10.7}
    base.update(changes)
    return base


def test_rank_positions_highest_first_and_stable():
    rank = B.rank_positions([0.2, 0.9, 0.2, 0.5])
    assert rank.tolist() == [3, 1, 4, 2]


STRATA = ((0.0, 1.0, 3), (1.0, 5.0, 3), (5.0, 10.0, 2))


def test_select_cases_uses_ranks_only_and_is_seeded():
    rank = B.rank_positions(np.linspace(1, 0, 2000))
    a = B.select_cases(rank, STRATA, 3, capacity=0.10, seed=1)
    assert a == B.select_cases(rank, STRATA, 3, capacity=0.10, seed=1)
    pct = {i: 100 * rank[i] / 2000 for i, _ in a}
    queue = [i for i, s in a if s == "queue"]
    assert len(queue) == 8 and [s for _, s in a].count("random") == 3
    assert sum(pct[i] <= 1 for i in queue) == 3 and sum(1 < pct[i] <= 5 for i in queue) == 3
    assert sum(5 < pct[i] <= 10 for i in queue) == 2
    assert all(rank[i] > 200 for i, s in a if s == "random")
    assert [rank[i] for i, _ in a] == sorted(rank[i] for i, _ in a)


def test_select_cases_respects_eligibility():
    rank = B.rank_positions(np.linspace(1, 0, 2000))
    eligible = np.arange(2000) % 2 == 0
    picked = B.select_cases(rank, STRATA, 3, eligible=eligible, capacity=0.10, seed=2)
    assert all(eligible[i] for i, _ in picked)


def test_select_cases_caps_each_exam_per_group():
    rank = B.rank_positions(np.linspace(1, 0, 2000))
    exams = np.array(["MAMMO" if i % 2 == 0 else f"EXAM{i}" for i in range(2000)])
    picked = B.select_cases(rank, STRATA, 3, capacity=0.10, seed=3, exams=exams, max_per_exam=1)
    pct = {i: 100 * rank[i] / 2000 for i, _ in picked}
    for low, high, _ in STRATA:
        group = [i for i, s in picked if s == "queue" and low < pct[i] <= high]
        assert sum(exams[i] == "MAMMO" for i in group) <= 1
    assert sum(exams[i] == "MAMMO" for i, s in picked if s == "random") <= 1


def test_select_cases_refuses_too_many():
    with pytest.raises(ValueError):
        B.select_cases(B.rank_positions(np.arange(50)), ((0.0, 1.0, 5),), 1, capacity=0.10)


def test_flags_and_missing_values():
    row = {"marker_birads0": 1, "lang_hedging": True, "lang_recommendation": 0, "marker_announced": float("nan")}
    assert B.rule_flags(row) == ["birads_0", "hedging"]
    assert B.care_setting({"exam_in_ed": float("nan"), "exam_during_stay": 1}) == "Inpatient"
    assert B.care_setting({}) == "No linked stay"
    assert B.text_or_none(float("nan")) is None
    assert B.list_of_text("CT HEAD; CT NECK") == ["CT HEAD", "CT NECK"]
    assert B.list_of_text(["A", None]) == ["A"] and B.list_of_text(float("nan")) == []
    assert B.number_or_none(float("nan")) is None and B.number_or_none(3.0) == 3


def test_built_case_passes_the_app_contract_and_hides_ground_truth():
    case = B.build_case(1, info())
    store.validate_case(case)
    assert case["case_id"] == "MIMIC-001" and case["data_mode"] == "mimic"
    assert case["selection"]["risk_vs_average"] == 10.7 and "period" in case["context"]
    case["status"], case["assigned_reviewer"] = "revealed", "Dr. Test"
    case["blind_verdict"] = {"option": "no_concern", "what_where": None, "saved_at": "2026-03-02T10:00:00+00:00"}
    view = store.reveal_view(case)
    assert "selection" not in view and "ground_truth" not in view
    assert "ground_truth" not in store.blind_view(case)


def test_output_must_be_outside_the_repository(tmp_path):
    assert not B.outside_repo(B.REPO_ROOT / "llm" / "x.json")
    assert B.outside_repo(tmp_path / "x.json")
