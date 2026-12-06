"""Phase 1: filters for the QA manager case list, without mutating D2 cases."""
from core import cases as store
from app.screen1 import _filter_review_cases, _modality, _status_label, _summary, reviewer_workload
from core import workflow as wf
from core.demo_config import REVIEWERS


def test_exam_modalities():
    assert _modality("CT Chest without contrast") == "CT"
    assert _modality("MRI Lumbar spine") == "MR"
    assert _modality("Chest X-ray, PA and lateral") == "XR"
    assert _modality("Ultrasound Abdomen") == "US"
    assert _modality("Screening mammogram, bilateral") == "MG"


def test_filters_with_synthetic_cases():
    cases = store._read(store.SEED_FILE)
    assert len(_filter_review_cases(cases, query="chest")) == 3
    assert len(_filter_review_cases(cases, modality="CT")) == 5
    assert [c["case_id"] for c in _filter_review_cases(cases, status="forwarded")] == ["DEMO-007", "DEMO-009"]
    assert [c["case_id"] for c in _filter_review_cases(cases, reviewer="Dr. Afonso Joao")] == ["DEMO-007"]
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


def test_reviewer_workload_counts_only_active_reviews():
    cases = store._read(store.SEED_FILE)
    # seed: only DEMO-010 is open (in review with Dr. Catarina Palma); submitted cases do not count
    assert reviewer_workload(cases, REVIEWERS) == {r: (1 if r == "Dr. Catarina Palma" else 0) for r in REVIEWERS}
    c = next(c for c in cases if c["case_id"] == "DEMO-001")
    wf.assign_case(c, REVIEWERS[1])
    assert reviewer_workload(cases, REVIEWERS)[REVIEWERS[1]] == 1 + (REVIEWERS[1] == "Dr. Catarina Palma")


def test_multiple_values_per_filter():
    cases = store._read(store.SEED_FILE)
    # OR within one filter
    ids = {c["case_id"] for c in _filter_review_cases(cases, status=["forwarded", "done"])}
    assert ids == {"DEMO-007", "DEMO-008", "DEMO-009"}
    assert len(_filter_review_cases(cases, modality=["CT", "MR"])) == 7
    # "All" means no filter, alone or together with nothing else
    assert len(_filter_review_cases(cases, modality=["All"])) == len(cases)
    assert len(_filter_review_cases(cases, status=[])) == len(cases)
    # AND across filters, "Unassigned" combined with a reviewer
    ids = {c["case_id"] for c in _filter_review_cases(
        cases, modality=["MR", "US"], reviewer=["Unassigned", "Dr. Afonso Joao"])}
    assert ids == {"DEMO-007"}


def test_dropdown_summary_text():
    opts = ["pending", "assigned", "done"]
    assert _summary([], opts, _status_label) == "All"
    assert _summary(opts, opts, _status_label) == "All"
    assert _summary(["pending"], opts, _status_label) == "Pending"
    assert _summary(["pending", "done"], opts, _status_label) == "2 selected"


def test_case_rows_for_the_table():
    from app.screen1 import _case_rows
    cases = store._read(store.SEED_FILE)
    rows = _case_rows(cases)
    assert [r["case"] for r in rows][:2] == ["DEMO-009", "DEMO-002"]          # lowest rank first
    assert {"case", "exam", "date", "signed", "status", "status_key", "status_order", "reviewer", "score",
            "rank", "priority", "assigned_for", "assigned_days"} == set(rows[0])
    pending = next(r for r in rows if r["case"] == "DEMO-001")
    assert pending["reviewer"] is None and pending["status"] == "Pending" and pending["assigned_for"] is None
