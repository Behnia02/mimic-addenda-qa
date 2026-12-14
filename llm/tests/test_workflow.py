"""Checks of the case format and the transitions in C1, table D. Synthetic cases only."""
import copy

import pytest

from core import cases as store
from core import workflow as wf


@pytest.fixture(autouse=True)
def temp_state(tmp_path, monkeypatch):
    # never touch the real working copy during tests
    monkeypatch.setenv("DEMO_STATE_DIR", str(tmp_path))


def pending(case_id="DEMO-001"):
    return copy.deepcopy(next(c for c in store.reset_from_seed() if c["case_id"] == case_id))


def test_seed_is_valid():
    cases = store.reset_from_seed()
    assert len(cases) >= 6
    assert {c["status"] for c in cases} >= {"pending", "forwarded", "done"}


def test_blind_view_shows_report_only():
    c = pending("DEMO-001")
    view = store.blind_view(c)
    for hidden in ("selection", "rule_flags", "checklist", "u1", "findings"):
        assert hidden not in view
    assert view["report_text"] == c["report_text"]
    assert "selection" in c  # original unchanged


def test_reveal_view_only_after_blind_verdict_and_without_selection():
    c = pending("DEMO-001")
    wf.assign_case(c, "Reviewer A"); wf.open_case(c, "Reviewer A")
    with pytest.raises(PermissionError):
        store.reveal_view(c)
    wf.save_blind_verdict(c, "Reviewer A", "no_concern")
    view = store.reveal_view(c)
    assert "selection" not in view and view["checklist"]


def test_happy_path_with_findings_to_closed():
    c = pending("DEMO-001")
    wf.assign_case(c, "Reviewer A")
    wf.open_case(c, "Reviewer A")
    wf.save_blind_verdict(c, "Reviewer A", "possibly_significant", "Left kidney in findings, right in impression")
    for item in c["checklist"]:
        wf.react_to_checklist(c, "Reviewer A", item["item_id"], "confirm")
    wf.answer_clinical_check(c, "Reviewer A", "checked")
    f = wf.new_finding("Side differs between findings and impression", "report_discrepancy", "possibly_significant")
    wf.submit_review(c, "Reviewer A", [f], outcome_changed=False)
    assert c["status"] == "forwarded"
    wf.resolve_finding(c, c["findings"][0]["finding_id"], "addendum written", by="qa_manager")
    assert c["status"] == "closed"
    store.save_case(c)
    assert store.get_case("DEMO-001")["status"] == "closed"
    assert [h["to"] for h in c["history"]] == ["assigned", "in_review", "revealed", "forwarded", "closed"]


def test_no_findings_gives_done():
    c = pending("DEMO-003")
    wf.assign_case(c, "Reviewer B"); wf.open_case(c, "Reviewer B")
    wf.save_blind_verdict(c, "Reviewer B", "no_concern")
    for item in c["checklist"]:
        wf.react_to_checklist(c, "Reviewer B", item["item_id"], "dismiss")
    wf.answer_clinical_check(c, "Reviewer B", "checked")
    wf.submit_review(c, "Reviewer B", [], outcome_changed=False)
    assert c["status"] == "done" and c["final_outcome"] == "no_issue"


def test_blind_verdict_needs_what_where_and_is_locked():
    c = pending()
    wf.assign_case(c, "Reviewer A"); wf.open_case(c, "Reviewer A")
    with pytest.raises(wf.WorkflowError):
        wf.save_blind_verdict(c, "Reviewer A", "minor_discrepancy", "")
    wf.save_blind_verdict(c, "Reviewer A", "no_concern")
    with pytest.raises(wf.WorkflowError):  # cannot be saved twice
        wf.save_blind_verdict(c, "Reviewer A", "minor_discrepancy", "x")
    with pytest.raises(wf.WorkflowError):  # no reassignment after the blind verdict
        wf.assign_case(c, "Reviewer B")


def test_only_assigned_reviewer_can_act():
    c = pending()
    wf.assign_case(c, "Reviewer A")
    with pytest.raises(wf.WorkflowError):
        wf.open_case(c, "Reviewer B")


def test_submit_rules():
    c = pending("DEMO-001")
    wf.assign_case(c, "Reviewer A"); wf.open_case(c, "Reviewer A")
    wf.save_blind_verdict(c, "Reviewer A", "no_concern")
    f = wf.new_finding("Side differs", "report_discrepancy", "minor")
    with pytest.raises(wf.WorkflowError):  # checklist points not answered
        wf.submit_review(c, "Reviewer A", [f], outcome_changed=True,
                         change_reason={"prompted_by": "checklist", "text": "CL-LAT"})
    for item in c["checklist"]:
        wf.react_to_checklist(c, "Reviewer A", item["item_id"], "confirm")
    with pytest.raises(wf.WorkflowError):  # clinical check not answered (B1, section 4)
        wf.submit_review(c, "Reviewer A", [f], outcome_changed=False)
    with pytest.raises(wf.WorkflowError):  # comment needs text
        wf.answer_clinical_check(c, "Reviewer A", "comment", "  ")
    wf.answer_clinical_check(c, "Reviewer A", "comment", "Images not available in the demo")
    with pytest.raises(wf.WorkflowError):  # lane missing
        wf.submit_review(c, "Reviewer A", [wf.new_finding("x", None)], outcome_changed=False)
    with pytest.raises(wf.WorkflowError):  # significance missing for report discrepancy
        wf.submit_review(c, "Reviewer A", [wf.new_finding("x", "report_discrepancy")], outcome_changed=False)
    with pytest.raises(wf.WorkflowError):  # change reason missing
        wf.submit_review(c, "Reviewer A", [f], outcome_changed=True)
    wf.submit_review(c, "Reviewer A", [f], outcome_changed=True,
                     change_reason={"prompted_by": "checklist", "text": "CL-LAT"})
    assert c["status"] == "forwarded" and c["outcome_changed"] is True


def test_unassign_back_to_pending():
    c = pending()
    wf.assign_case(c, "Reviewer A"); wf.open_case(c, "Reviewer A")
    wf.unassign_case(c)
    assert c["status"] == "pending" and c["assigned_reviewer"] is None
    store.validate_case(c)


def test_counts():
    cases = store.reset_from_seed()
    counts = wf.status_counts(cases)
    assert counts["in_queue"] == sum(c["status"] == "pending" for c in cases)
    assert counts["open_findings"] == 2  # DEMO-007, DEMO-009 (urgent, contact documented)
    assert counts["reviews_completed"] == 4 and counts["cases_resolved"] == 2  # + DEMO-011 (closed)
    assert counts["in_progress"] == 1    # DEMO-010
    assert wf.lane_counts(cases)["report_discrepancy"]["open"] == 2
    assert wf.lane_counts(cases)["pending_images"]["resolved"] == 1    # DEMO-011


def test_seed_dates_moved_to_present():
    from datetime import date, datetime, timedelta, timezone
    seed_mtime_before = store.SEED_FILE.read_text(encoding="utf-8")
    cases = store.reset_from_seed()
    c7 = next(c for c in cases if c["case_id"] == "DEMO-007")
    age = datetime.now(timezone.utc) - datetime.fromisoformat(c7["timestamps"]["submitted_at"])
    assert 0 < age.total_seconds() <= 7 * 86400
    # No future exam dates or recorded events in the synthetic working copy.
    today = datetime.now(timezone.utc).date()
    exams = [date.fromisoformat(c["exam_date"]) for c in cases]
    assert max(exams) == today - timedelta(days=1)
    for c in cases:
        assert date.fromisoformat(c["exam_date"]) < today
        for stamp in c["timestamps"].values():
            if stamp:
                assert datetime.fromisoformat(stamp).date() < today
    # order of events kept
    assert c7["timestamps"]["assigned_at"] < c7["timestamps"]["submitted_at"]
    # seed file itself unchanged
    assert store.SEED_FILE.read_text(encoding="utf-8") == seed_mtime_before


def test_checklist_points_use_b1_items_and_flag_names():
    for c in store.reset_from_seed():
        for p in c["checklist"]:
            assert p["item"] in store.CHECKLIST_ITEMS
            assert (p["source"] == "flag") == bool(p["flag"])
    bad = pending("DEMO-002")
    bad["checklist"][0]["flag"] = None  # source "flag" without a flag name
    with pytest.raises(store.CaseFormatError):
        store.validate_case(bad)


def test_submitted_case_needs_clinical_check():
    c = next(c for c in store.reset_from_seed() if c["case_id"] == "DEMO-008")
    store.validate_case(c)
    c["clinical_check"] = None
    with pytest.raises(store.CaseFormatError):
        store.validate_case(c)


def test_verified_checklist_drops_quotes_not_in_report():
    text = "FINDINGS: Left lower lobe opacity.\nIMPRESSION: Right lower lobe opacity."  # guard:allow synthetic test text, not MIMIC
    points = [{"item_id": "a", "quote": "Left lower lobe opacity"},
              {"item_id": "b", "quote": "left lower lobe opacity"},   # case differs: not word for word
              {"item_id": "c", "quote": None}]
    kept, dropped = store.verified_checklist(points, text)
    assert [p["item_id"] for p in kept] == ["a", "c"] and [p["item_id"] for p in dropped] == ["b"]


def test_seed_covers_all_checklist_items():
    items = {p["item"] for c in store.reset_from_seed() for p in c["checklist"]}
    assert items == set(store.CHECKLIST_ITEMS)


def test_urgent_finding_needs_documented_contact_before_resolving():
    c = pending("DEMO-001")
    wf.assign_case(c, "Reviewer A"); wf.open_case(c, "Reviewer A")
    wf.save_blind_verdict(c, "Reviewer A", "possibly_significant", "Sides differ")
    for item in c["checklist"]:
        wf.react_to_checklist(c, "Reviewer A", item["item_id"], "confirm")
    wf.answer_clinical_check(c, "Reviewer A", "checked")
    f = wf.new_finding("Side differs", "report_discrepancy", "possibly_significant", urgent=True)
    wf.submit_review(c, "Reviewer A", [f], outcome_changed=False)
    fid = c["findings"][0]["finding_id"]
    with pytest.raises(wf.WorkflowError):  # urgent: contact first (B3, section 4)
        wf.resolve_finding(c, fid, "Addendum written", by="Original reader")
    with pytest.raises(wf.WorkflowError):  # unknown method
        wf.document_urgent_contact(c, fid, "pigeon", by="Original reader")
    wf.document_urgent_contact(c, fid, "phone", by="Original reader")
    assert c["findings"][0]["contact"]["method"] == "phone"
    with pytest.raises(wf.WorkflowError):  # only once
        wf.document_urgent_contact(c, fid, "message", by="Original reader")
    wf.resolve_finding(c, fid, "Addendum written", by="Original reader")
    assert c["status"] == "closed"
    store.validate_case(c)
    c["findings"][0]["contact"] = None   # resolved urgent finding without contact is invalid
    with pytest.raises(store.CaseFormatError):
        store.validate_case(c)
