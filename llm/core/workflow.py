"""State transitions of a case (C1, table D).

Screens never set case["status"] themselves: they call one of the functions
below, which checks the starting state and the required fields, changes the
case, records the time and adds a line to case["history"]. The caller then
saves the case with core.cases.save_case(case).

Open points that belong to other tasks (C1, section F) are marked "F1/F2/F3".
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone

from core.cases import (ADDENDUM_CATEGORIES, BLIND_OPTIONS, CHANGE_PROMPTS, CHECKABLE_SOURCES,
                        CHECKLIST_REACTIONS, CLINICAL_CHECK_ANSWERS, CONTACT_METHODS, LANES,
                        NO_ADDENDUM_REASONS, REPORT_DATA_VARIABLES, REVIEWER_ACTIONS, SIGNIFICANCE,
                        YES_NO_UNSURE, validate_case)


class WorkflowError(ValueError):
    """The action is not allowed in the current state or a required field is missing."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _require_status(case: dict, allowed: set[str], action: str) -> None:
    if case["status"] not in allowed:
        raise WorkflowError(f"{case['case_id']}: '{action}' not allowed in status '{case['status']}'")


def _log(case: dict, action: str, by: str, old: str, **extra) -> None:
    """One history line per transition; extra fields (e.g. the reviewer of an assignment) are added."""
    case["history"].append({"at": _now(), "action": action, "by": by,
                            "from": old, "to": case["status"], **extra})


# --- Screen 1: QA manager ----------------------------------------------------------

def assign_case(case: dict, reviewer: str, by: str = "qa_manager") -> dict:
    """pending -> assigned. Also used to reassign (optional) before the blind verdict."""
    _require_status(case, {"pending", "assigned", "in_review"}, "assign")
    if not reviewer:
        raise WorkflowError("select a reviewer")
    old = case["status"]
    case["assigned_reviewer"] = reviewer
    case["status"] = "assigned"
    case["timestamps"]["assigned_at"] = _now()
    case["timestamps"]["opened_at"] = None
    _log(case, "reassign" if old != "pending" else "assign", by, old, reviewer=reviewer)
    return case


def unassign_case(case: dict, by: str = "qa_manager") -> dict:
    """assigned / in_review -> pending (optional)."""
    _require_status(case, {"assigned", "in_review"}, "unassign")
    old = case["status"]
    case["assigned_reviewer"] = None
    case["status"] = "pending"
    case["timestamps"]["assigned_at"] = None
    case["timestamps"]["opened_at"] = None
    _log(case, "unassign", by, old)
    return case


# --- Screen 2: blind review ---------------------------------------------------------

def _require_reviewer(case: dict, reviewer: str) -> None:
    if case["assigned_reviewer"] != reviewer:
        raise WorkflowError(f"{case['case_id']}: only the assigned reviewer can do this")


def open_case(case: dict, reviewer: str) -> dict:
    """assigned -> in_review. Opening again while in_review changes nothing."""
    _require_status(case, {"assigned", "in_review"}, "open")
    _require_reviewer(case, reviewer)
    if case["status"] == "assigned":
        case["status"] = "in_review"
        case["timestamps"]["opened_at"] = _now()
        _log(case, "open", reviewer, "assigned")
    return case


def save_blind_verdict(case: dict, reviewer: str, option: str, what_where: str | None = None,
                       notes: str | None = None) -> dict:
    """in_review -> revealed. The verdict is locked from here on.
    notes: the reviewer's own notes (optional, B3 section 5)."""
    _require_status(case, {"in_review"}, "save blind verdict")
    _require_reviewer(case, reviewer)
    if option not in BLIND_OPTIONS:
        raise WorkflowError(f"unknown blind verdict option '{option}'")
    if option != "no_concern" and not (what_where or "").strip():
        raise WorkflowError("say what and where (required unless 'No concern')")
    case["blind_verdict"] = {"option": option, "what_where": (what_where or "").strip() or None,
                             "notes": (notes or "").strip() or None, "saved_at": _now()}
    case["status"] = "revealed"
    case["timestamps"]["blind_saved_at"] = case["blind_verdict"]["saved_at"]
    _log(case, "save_blind_verdict", reviewer, "in_review")
    return case


# --- Screen 3: reveal and decision ----------------------------------------------------

def react_to_checklist(case: dict, reviewer: str, item_id: str, reaction: str,
                       comment: str | None = None) -> dict:
    """Confirm, dismiss or comment one checklist point (status stays 'revealed')."""
    _require_status(case, {"revealed"}, "react to checklist")
    _require_reviewer(case, reviewer)
    if reaction not in CHECKLIST_REACTIONS:
        raise WorkflowError(f"unknown reaction '{reaction}'")
    if reaction == "comment" and not (comment or "").strip():
        raise WorkflowError("write the comment")
    for item in case["checklist"]:
        if item["item_id"] == item_id:
            item["reaction"] = reaction
            item["comment"] = (comment or "").strip() or None
            return case
    raise WorkflowError(f"unknown checklist item '{item_id}'")


def answer_clinical_check(case: dict, reviewer: str, answer: str, comment: str | None = None) -> dict:
    """Answer the fixed clinical check that closes the checklist (B1, section 4).
    'checked' or 'comment'; required before the review can be submitted."""
    _require_status(case, {"revealed"}, "answer the clinical check")
    _require_reviewer(case, reviewer)
    if answer not in CLINICAL_CHECK_ANSWERS:
        raise WorkflowError(f"unknown clinical check answer '{answer}'")
    if answer == "comment" and not (comment or "").strip():
        raise WorkflowError("write the comment for the clinical check")
    case["clinical_check"] = {"answer": answer, "comment": comment if answer == "comment" else None,
                              "at": _now()}
    return case


def _report_value_ok(variable: str, value) -> bool:
    """A changed value must be one the case format allows for this variable (REPORT_DATA_VARIABLES)."""
    spec = REPORT_DATA_VARIABLES[variable]
    if isinstance(spec, set):
        return value in spec
    return isinstance(value, spec) and not (spec is int and isinstance(value, bool))


def check_report_data(case: dict, reviewer: str, variable: str, action: str, value=None) -> dict:
    """Report data panel on screen 3 (B6, section 3): the reviewer confirms ("correct") or corrects
    ("change", with the right value) one value the LLM or a flag filled in. Optional, status stays
    'revealed'. Only LLM and flag values can be checked: rule and system values are not extracted.
    The original value is kept; the answer goes into reviewer_action, which feeds "confirmed in
    reviews" for the Data completeness card (B6, section 4)."""
    _require_status(case, {"revealed"}, "check report data")
    _require_reviewer(case, reviewer)
    entry = (case.get("report_data") or {}).get(variable)
    if entry is None:
        raise WorkflowError(f"unknown report data variable '{variable}'")
    if entry.get("source") not in CHECKABLE_SOURCES:
        raise WorkflowError(f"{variable}: only values from the LLM or a flag can be checked")
    if action not in REVIEWER_ACTIONS:
        raise WorkflowError(f"unknown action '{action}'")
    if action == "change":
        if not _report_value_ok(variable, value):
            raise WorkflowError(f"{variable}: choose an allowed value")
        if value == entry.get("value"):
            raise WorkflowError(f"{variable}: the new value is the same as the old one; use 'Correct'")
    entry["reviewer_action"] = {"action": action, "value": value if action == "change" else None,
                                "by": reviewer, "at": _now()}
    return case


def confirm_all_report_data(case: dict, reviewer: str) -> dict:
    """'All correct' (B6): confirm every LLM and flag value the reviewer has not checked yet."""
    for variable, entry in (case.get("report_data") or {}).items():
        if entry.get("source") in CHECKABLE_SOURCES and entry.get("reviewer_action") is None:
            check_report_data(case, reviewer, variable, "correct")
    return case


def new_finding(what_where: str, lane: str, significance: str | None = None,
                urgent: bool = False, learning_case: bool = False,
                message_to_owner: str | None = None) -> dict:
    """Build one finding (B3, section 3). Screen 3 collects these and passes them to submit_review."""
    return {"finding_id": None, "what_where": what_where, "lane": lane,
            "significance": significance, "urgent": urgent, "learning_case": learning_case,
            "message_to_owner": message_to_owner, "owner_status": "open",
            "owner_decision": None, "resolved_at": None, "contact": None}


def submit_review(case: dict, reviewer: str, findings: list[dict], outcome_changed: bool,
                  change_reason: dict | None = None) -> dict:
    """revealed -> done (no findings) or forwarded (findings).

    outcome_changed: whether the final outcome differs from the blind verdict.
    F2: the rule that decides this belongs to B3. Until B3 defines it, the
    reviewer states it on screen 3; replace this argument by the B3 rule later.
    """
    _require_status(case, {"revealed"}, "submit")
    _require_reviewer(case, reviewer)

    unanswered = [i["item_id"] for i in case["checklist"] if i["reaction"] is None]
    if unanswered:
        raise WorkflowError(f"react to every checklist point first: {', '.join(unanswered)}")
    if case["clinical_check"] is None:
        raise WorkflowError("answer the clinical check first")

    if outcome_changed:
        if not change_reason or change_reason.get("prompted_by") not in CHANGE_PROMPTS:
            raise WorkflowError("say what prompted the change from the blind verdict")
    else:
        change_reason = None

    clean = []
    for n, f in enumerate(findings, start=1):
        f = copy.deepcopy(f)
        if not (f.get("what_where") or "").strip():
            raise WorkflowError(f"finding {n}: say what and where")
        if f.get("lane") not in LANES:
            raise WorkflowError(f"finding {n}: select a lane")
        if f["lane"] == "report_discrepancy" and f.get("significance") not in SIGNIFICANCE:
            raise WorkflowError(f"finding {n}: choose minor or possibly significant")
        if f["lane"] != "report_discrepancy":
            f["significance"] = None
        f["finding_id"] = f"{case['case_id']}-F{n}"
        f["owner_status"], f["owner_decision"], f["resolved_at"] = "open", None, None
        f["contact"] = None
        clean.append(f)

    case["findings"] = clean
    case["final_outcome"] = "findings" if clean else "no_issue"
    case["outcome_changed"] = bool(outcome_changed)
    case["change_reason"] = change_reason
    case["status"] = "forwarded" if clean else "done"
    case["timestamps"]["submitted_at"] = _now()
    _log(case, "submit", reviewer, "revealed")
    validate_case(case)
    return case


# --- Owner action (screen 4 if built, otherwise a stand-in on screen 1: F3) -----------

def document_urgent_contact(case: dict, finding_id: str, method: str, by: str) -> dict:
    """Record that the original reader was contacted about an urgent finding
    (B3, section 4: contacted the same day, and the contact is documented)."""
    _require_status(case, {"forwarded"}, "document contact")
    if method not in CONTACT_METHODS:
        raise WorkflowError(f"unknown contact method '{method}'")
    for f in case["findings"]:
        if f["finding_id"] == finding_id:
            if not f["urgent"]:
                raise WorkflowError(f"{finding_id} is not urgent")
            if f.get("contact"):
                raise WorkflowError(f"{finding_id}: contact already documented")
            f["contact"] = {"method": method, "at": _now(), "by": by}
            return case
    raise WorkflowError(f"unknown finding '{finding_id}'")


def owner_review(addendum_needed: bool, no_reason: str | None = None, no_reason_text: str | None = None,
                 catalogue: dict | None = None, suggestions: dict | None = None,
                 draft: dict | None = None) -> dict:
    """Build the record of the original reader's steps on screen 4 (B4 section 7, B5 section 6):
    step 1 (addendum needed, or the reason for 'no'), step 2 (catalogue, with what was suggested and
    whether the reader applied it) and step 3 (draft: template, version, used or discarded, share kept).
    The addendum text itself is not stored. Pass the result to resolve_finding."""
    if addendum_needed:
        if not catalogue or catalogue.get("main_reason") not in ADDENDUM_CATEGORIES:
            raise WorkflowError("choose the main reason in the catalogue")
        if catalogue["main_reason"] == "Other" and not (catalogue.get("own_label") or "").strip():
            raise WorkflowError("write your own label for 'Other'")
        if not isinstance(catalogue.get("announced"), bool):
            raise WorkflowError("say whether the addendum was announced in the report")
        if catalogue.get("changes_management") not in YES_NO_UNSURE | {None}:
            raise WorkflowError("unknown answer for 'changes patient management'")
        return {"addendum_needed": True, "no_reason": None, "no_reason_text": None,
                "catalogue": copy.deepcopy(catalogue), "suggestions": copy.deepcopy(suggestions or {}),
                "draft": copy.deepcopy(draft or {})}
    if no_reason not in NO_ADDENDUM_REASONS:
        raise WorkflowError("choose why no addendum is needed")
    if no_reason == "other" and not (no_reason_text or "").strip():
        raise WorkflowError("write the reason")
    return {"addendum_needed": False, "no_reason": no_reason,
            "no_reason_text": (no_reason_text or "").strip() or None,
            "catalogue": None, "suggestions": {}, "draft": None}


def resolve_finding(case: dict, finding_id: str, decision: str, by: str, review: dict | None = None) -> dict:
    """Mark one finding resolved; the case becomes closed after the last one.
    review: optional owner_review(...) record from screen 4 (B4, B5); the route (queue or random,
    B4 field "Route", needed by B7) is added here, because screen 4 never sees the selection."""
    _require_status(case, {"forwarded"}, "resolve finding")
    if not (decision or "").strip():
        raise WorkflowError("record the owner decision")
    for f in case["findings"]:
        if f["finding_id"] == finding_id:
            if f["owner_status"] == "resolved":
                raise WorkflowError(f"{finding_id} is already resolved")
            if f["urgent"] and not f.get("contact"):
                raise WorkflowError(f"{finding_id} is urgent: document the contact first")
            f["owner_status"] = "resolved"
            f["owner_decision"] = decision.strip()
            f["resolved_at"] = _now()
            if review is not None:
                f["owner_review"] = {**copy.deepcopy(review), "route": case["selection"].get("source")}
            break
    else:
        raise WorkflowError(f"unknown finding '{finding_id}'")
    if all(f["owner_status"] == "resolved" for f in case["findings"]):
        case["status"] = "closed"
        case["timestamps"]["closed_at"] = _now()
        _log(case, "close", by, "forwarded")
    return case


# --- Counts for the dashboard (C1, section D) -------------------------------------------

def status_counts(cases: list[dict]) -> dict:
    """First dashboard figures, counted from the states.
    reviews_completed counts submitted reviews, including forwarded cases that
    still wait for an owner; cases_resolved counts only done + closed."""
    return {
        "in_queue": sum(c["status"] == "pending" for c in cases),
        "in_progress": sum(c["status"] in {"assigned", "in_review", "revealed"} for c in cases),
        "reviews_completed": sum(c["status"] in {"done", "forwarded", "closed"} for c in cases),
        "cases_resolved": sum(c["status"] in {"done", "closed"} for c in cases),
        "open_findings": sum(f["owner_status"] == "open" for c in cases for f in c["findings"]),
    }


def lane_counts(cases: list[dict]) -> dict:
    """Open and resolved findings per lane, for the lane panel."""
    out = {lane: {"open": 0, "resolved": 0} for lane in LANES}
    for c in cases:
        for f in c["findings"]:
            out[f["lane"]][f["owner_status"]] += 1
    return out