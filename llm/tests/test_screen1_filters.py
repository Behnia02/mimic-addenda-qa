"""Phase 1: filters for the QA manager case list, without mutating D2 cases."""
from core import cases as store
from app.screen1 import _filter_review_cases, _modality, _status_label


def test_exam_modalities():
    assert _modality("CT Chest without contrast") == "CT"
    assert _modality("MRI Lumbar spine") == "MR"
    assert _modality("Chest X-ray, PA and lateral") == "XR"
    assert _modality("Ultrasound Abdomen") == "US"
    assert _modality("Screening mammogram, bilateral") == "MG"


def test_filters_with_synthetic_cases():
    cases = store._read(store.SEED_FILE)
    assert len(_filter_review_cases(cases, query="chest")) == 3
    assert len(_filter_review_cases(cases, modality="CT")) == 4
    assert [c["case_id"] for c in _filter_review_cases(cases, status="forwarded")] == ["DEMO-007"]
    assert [c["case_id"] for c in _filter_review_cases(cases, reviewer="Reviewer A")] == ["DEMO-007"]
    assert len(_filter_review_cases(cases, reviewer="Unassigned")) == 6
    assert _filter_review_cases(cases, query="not-a-case") == []
    assert [c["case_id"] for c in _filter_review_cases(cases, query="chest", modality="CT",
                                                         status="pending") ] == ["DEMO-002", "DEMO-005"]


def test_filter_does_not_change_cases():
    cases = store._read(store.SEED_FILE)
    snapshot = [(c["case_id"], c["status"], c["assigned_reviewer"]) for c in cases]
    _filter_review_cases(cases, query="ct", status="pending", modality="CT")
    assert [(c["case_id"], c["status"], c["assigned_reviewer"]) for c in cases] == snapshot
    assert _status_label("in_review") == "In review"
