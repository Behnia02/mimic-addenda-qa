"""Screen 1 - QA manager: dashboard, lanes, queue and assignment (C1, C2).

Built from C1 (screens, states, transitions), B2 (lanes and owners),
B3 (flags, recorded fields) and concept section 5 (KPI groups).
Findings are resolved by the lane owners on screen 4 (A3: all use cases built).
Not yet included (blocked): planning / coverage / model-health KPIs (B8 and
final model results), capacity slider (D3), display of queue vs random share (C1, E).
"""
from datetime import datetime, timezone

import streamlit as st

from core import cases as store
from core import workflow as wf

# Cases the QA manager may (re)assign or unassign: before the blind verdict is saved (C1, D)
ASSIGNABLE = {"pending", "assigned", "in_review"}
UNASSIGNABLE = {"assigned", "in_review"}
IN_PROGRESS = {"assigned", "in_review", "revealed"}
SUBMITTED = {"done", "forwarded", "closed"}

# Owner of each lane (B2, section 1)
LANE_OWNERS = {
    "report_discrepancy": "Original reader",
    "pending_images": "Image import team, then the original reader",
    "clinical_history_missing": "Original reader with the referring physician",
    "follow_up": "Follow-up tracking (owner open)",
    "communication": "Original reader",
    "planned_correlation": "Existing correlation step",
}

KPI_LABELS = {
    "in_queue": "In queue",
    "in_progress": "In progress",
    "reviews_completed": "Reviews completed",
    "cases_resolved": "Cases resolved",
    "open_findings": "Open findings",
}


# --- Helpers ------------------------------------------------------------------

# Presentation-only helpers for the review-case filters (no D2/schema changes).
def _status_label(status: str) -> str:
    return status.replace("_", " ").capitalize()


def _modality(exam_type: str) -> str:
    """Group the existing exam descriptions without changing the saved cases."""
    name = exam_type.strip().lower()
    if "mammogram" in name or "mammography" in name:
        return "MG"
    if name.startswith(("mri", "mr ")):
        return "MR"
    if name.startswith("ct ") or name == "ct":
        return "CT"
    if "x-ray" in name or "xray" in name or name.startswith(("xr ", "radiograph")):
        return "XR"
    if name.startswith(("ultrasound", "us ")):
        return "US"
    return "Other"


def _filter_review_cases(
    cases: list[dict],
    query: str = "",
    modality: str = "All",
    status: str = "All",
    reviewer: str = "All",
) -> list[dict]:
    """Filter dashboard rows only; do not mutate cases or change workflow state.
    Every filter takes one value, with "All" as the default."""
    search = query.strip().casefold()
    filtered = []
    for case in cases:
        if modality != "All" and _modality(case["exam_type"]) != modality:
            continue
        if status != "All" and case["status"] != status:
            continue
        assigned = case["assigned_reviewer"]
        if reviewer == "Unassigned" and assigned is not None:
            continue
        if reviewer not in {"All", "Unassigned"} and assigned != reviewer:
            continue
        searchable = (case["case_id"], case["exam_type"], assigned or "")
        if search and not any(search in str(value).casefold() for value in searchable):
            continue
        filtered.append(case)
    return filtered


def reviewer_workload(cases: list[dict], reviewers: list[str]) -> dict[str, int]:
    """Active reviews per reviewer: assigned but not yet submitted
    (assigned, in_review, revealed). Submitted cases do not count."""
    load = {r: 0 for r in reviewers}
    for c in cases:
        if c["status"] in IN_PROGRESS and c["assigned_reviewer"] in load:
            load[c["assigned_reviewer"]] += 1
    return load


def _clear_review_filters() -> None:
    """Button callback: set every filter back to its default value. Callbacks run
    before the widgets are drawn again, so the widgets show the cleared values."""
    st.session_state["queue_search"] = ""
    st.session_state["queue_modality"] = "All"
    st.session_state["queue_status"] = "All"
    st.session_state["queue_reviewer"] = "All"


def _days_since(iso: str | None) -> float | None:
    """Days between an ISO time stamp and now (UTC)."""
    if not iso:
        return None
    delta = datetime.now(timezone.utc) - datetime.fromisoformat(iso)
    return round(delta.total_seconds() / 86400, 1)


def _run(action, case_id: str, *args, done_msg: str) -> None:
    """Load a case, apply a workflow action, save, rerun. Errors are shown on screen."""
    case = store.get_case(case_id)
    try:
        action(case, *args)
        store.save_case(case)
        st.toast(done_msg)
        st.rerun()
    except wf.WorkflowError as e:
        st.error(str(e))


# --- Sections -----------------------------------------------------------------

def kpis(cases: list[dict]) -> None:
    """Counts from the case states (C1, D) and review outcomes of this session (B3, 6)."""
    st.subheader("Overview")
    st.caption("Source: this session (counted from the demo cases).")

    counts = wf.status_counts(cases)
    for col, (key, label) in zip(st.columns(len(KPI_LABELS)), KPI_LABELS.items()):
        col.metric(label, counts[key], border=True)

    submitted = [c for c in cases if c["status"] in SUBMITTED]
    findings = [f for c in cases for f in c["findings"]]
    n_sub = len(submitted)
    per_review = f"{len(findings) / n_sub:.1f}" if n_sub else "–"
    changed = f"{sum(bool(c['outcome_changed']) for c in submitted) / n_sub:.0%}" if n_sub else "–"
    urgent_open = sum(f["urgent"] and f["owner_status"] == "open" for f in findings)
    learning = sum(bool(f["learning_case"]) for f in findings)

    resolved = [f for f in findings if f["owner_status"] == "resolved"]
    addendum = (f"{sum(f['owner_decision'] == 'Addendum written' for f in resolved) / len(resolved):.0%}"
                if resolved else "–")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Findings per review", per_review, border=True)
    c2.metric("Outcome changed after reveal", changed, border=True,
              help="Share of submitted reviews whose final outcome differs from the blind verdict (B3).")
    c3.metric("Urgent findings open", urgent_open, border=True,
              help="Possibly significant discrepancies flagged urgent: contact the original reader the same day (B3).")
    c4.metric("Learning cases", learning, border=True,
              help="Findings put forward for the peer-learning conference (B3).")
    c5.metric("Findings that led to an addendum", addendum, border=True,
              help="Share of resolved findings whose owner decision was 'Addendum written' (B3).")


def lane_panel(cases: list[dict]) -> None:
    """Open and resolved findings per lane with owner, plus the open items and their waiting time (B2, C2)."""
    st.subheader("Lanes")
    counts = wf.lane_counts(cases)
    cols = st.columns(3)
    for i, (lane, label) in enumerate(store.LANES.items()):
        n = counts[lane]
        cols[i % 3].metric(label, f"{n['open']} open", f"{n['resolved']} resolved",
                           delta_color="off", border=True,
                           help=f"Owner: {LANE_OWNERS[lane]}")

    open_items = [
        {
            "Finding": f["finding_id"],
            "Case": c["case_id"],
            "Lane": store.LANES[f["lane"]],
            "Owner": LANE_OWNERS[f["lane"]],
            "What and where": f["what_where"],
            "Urgent": f["urgent"],
            "Learning case": f["learning_case"],
            "Waiting (days)": _days_since(c["timestamps"]["submitted_at"]),
        }
        for c in cases for f in c["findings"] if f["owner_status"] == "open"
    ]
    st.markdown("**Open items**")
    if open_items:
        open_items.sort(key=lambda r: (not r["Urgent"], -(r["Waiting (days)"] or 0)))
        st.dataframe(open_items, hide_index=True, width="stretch")
    else:
        st.caption("No open items.")

    resolved_items = [
        {
            "Finding": f["finding_id"],
            "Lane": store.LANES[f["lane"]],
            "Owner decision": f["owner_decision"],
            "Resolved": (f["resolved_at"] or "")[:10],
            "Case status": c["status"],
        }
        for c in cases for f in c["findings"] if f["owner_status"] == "resolved"
    ]
    if resolved_items:
        st.markdown("**Resolved items**")
        st.dataframe(resolved_items, hide_index=True, width="stretch")


def follow_up(cases: list[dict]) -> None:
    """Reviews that are assigned but not yet submitted, longest first (workflow step 3)."""
    st.subheader("Reviews in progress")
    rows = [
        {
            "Case": c["case_id"],
            "Reviewer": c["assigned_reviewer"],
            "Status": _status_label(c["status"]),
            "Assigned (days ago)": _days_since(c["timestamps"]["assigned_at"]),
        }
        for c in cases if c["status"] in IN_PROGRESS
    ]
    if rows:
        rows.sort(key=lambda r: -(r["Assigned (days ago)"] or 0))
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.caption("No reviews in progress.")


def queue(cases: list[dict]) -> str | None:
    """Search and filter the full case list; selection source remains hidden (C1, E)."""
    st.subheader("Review cases")
    if any(c["data_mode"] == "synthetic" for c in cases):
        st.caption("Synthetic demo cases. Score and rank are simulated.")

    modalities = [m for m in ("CT", "MR", "XR", "US", "MG", "Other")
                  if any(_modality(c["exam_type"]) == m for c in cases)]
    available_reviewers = sorted({c["assigned_reviewer"] for c in cases
                                  if c["assigned_reviewer"] is not None})

    search_col, modality_col, status_col, reviewer_col = st.columns([2.5, 1, 1.5, 1.5])
    with search_col:
        query = st.text_input(
            "Search",
            placeholder="Case ID, examination or reviewer",
            key="queue_search",
        )
    with modality_col:
        modality = st.selectbox("Modality", ["All", *modalities], key="queue_modality")
    with status_col:
        status = st.selectbox(
            "Status", ["All", *store.STATUSES],
            format_func=lambda s: s if s == "All" else _status_label(s),
            key="queue_status",
        )
    with reviewer_col:
        reviewer = st.selectbox(
            "Reviewer", ["All", "Unassigned", *available_reviewers], key="queue_reviewer",
        )

    filtered = _filter_review_cases(cases, query, modality, status, reviewer)
    count_col, clear_col = st.columns([5, 1], vertical_alignment="center")
    count_col.caption(f"Showing {len(filtered)} of {len(cases)} cases")
    with clear_col.container(horizontal=True, horizontal_alignment="right"):
        # always enabled; a disabled button looks clickable in the dark theme
        st.button("Clear filters", on_click=_clear_review_filters, type="tertiary")

    if not filtered:
        st.info("No cases match your filters. Try a different search or clear the filters.")
        return None

    rows = [
        {
            "Case": c["case_id"],
            "Exam": c["exam_type"],
            "Date": c["exam_date"],
            "Status": _status_label(c["status"]),
            "Reviewer": c["assigned_reviewer"] or "-",
            "Score": c["selection"]["score"],
            "Rank": c["selection"]["rank_position"],
        }
        for c in sorted(filtered, key=lambda c: c["selection"]["rank_position"]
                        if c["selection"]["rank_position"] is not None else 10**9)
    ]
    # The selection is a row position in the *filtered* table. The table key includes
    # the filters, so changing a filter starts a fresh table with no selection and a
    # position can never point to a different case than the one that was clicked.
    table_key = "review_cases_" + "|".join(
        str(st.session_state.get(k, "")) for k in
        ("queue_search", "queue_modality", "queue_status", "queue_reviewer"))
    event = st.dataframe(rows, hide_index=True, width="stretch", key=table_key,
                         on_select="rerun", selection_mode="single-row",
                         column_config={"Score": st.column_config.NumberColumn(format="%.3f")})
    picked = event.selection.rows
    return rows[picked[0]]["Case"] if picked and picked[0] < len(rows) else None


def selected_case(cases: list[dict], case_id: str | None, reviewers: list[str]) -> None:
    """Panel under the table: assign, reassign or unassign the selected case (C1, D).
    Replaces the separate Assignment section; uses the existing workflow functions."""
    if case_id is None:
        st.caption("Select a case in the table to assign it.")
        return
    case = next(c for c in cases if c["case_id"] == case_id)
    status = case["status"]
    current = case["assigned_reviewer"]

    with st.container(border=True):
        st.markdown(f"**Selected case · {case_id}**  \n"
                    f":gray[{case['exam_type']} · {_status_label(status)}"
                    f"{' · ' + current if current else ''}]")

        if status not in ASSIGNABLE:
            st.caption("Assignment is closed for this case: the blind verdict has been saved (C1).")
            return

        load = reviewer_workload(cases, reviewers)
        pick, assign_col, unassign_col = st.columns([3, 1, 1], vertical_alignment="bottom")
        reviewer = pick.selectbox(
            "Reviewer", reviewers, key=f"assign_reviewer_{case_id}",
            index=reviewers.index(current) if current in reviewers else 0,
            format_func=lambda r: f"{r} · {load[r]} active",
            help="Active = assigned reviews not yet submitted.")
        label = "Assign" if status == "pending" else "Reassign"
        if assign_col.button(label, type="primary", width="stretch",
                             disabled=(reviewer == current), key=f"assign_btn_{case_id}"):
            _run(wf.assign_case, case_id, reviewer, done_msg=f"{case_id} assigned to {reviewer}")
        if status in UNASSIGNABLE and unassign_col.button(
                "Unassign", width="stretch", key=f"unassign_btn_{case_id}"):
            _run(wf.unassign_case, case_id, done_msg=f"{case_id} back to the queue")


ACTION_LABELS = {
    "assign": "Assigned", "reassign": "Reassigned", "unassign": "Unassigned",
    "open": "Opened", "save_blind_verdict": "Blind verdict saved",
    "submit": "Submitted", "close": "Closed",
}


def _minutes(start: str | None, end: str | None) -> str:
    if not (start and end):
        return "–"
    delta = datetime.fromisoformat(end) - datetime.fromisoformat(start)
    return f"{delta.total_seconds() / 60:.0f} min"


def case_history(cases: list[dict]) -> None:
    """Timeline of one case from the recorded history and finding resolutions (audit trail)."""
    st.subheader("Case history")
    ids = [c["case_id"] for c in cases if c["history"] or c["findings"]]
    if not ids:
        st.caption("No case has a history yet.")
        return
    chosen = st.selectbox("Case", ids, key="history_case")
    case = next(c for c in cases if c["case_id"] == chosen)

    rows = [
        {"When": h["at"][:16].replace("T", " "), "What": ACTION_LABELS.get(h["action"], h["action"]),
         "By": h["by"], "Status": f"{_status_label(h['from'])} → {_status_label(h['to'])}"}
        for h in case["history"]
    ]
    rows += [
        {"When": f["resolved_at"][:16].replace("T", " "),
         "What": f"{f['finding_id']} resolved: {f['owner_decision']}",
         "By": LANE_OWNERS[f["lane"]], "Status": ""}
        for f in case["findings"] if f["resolved_at"]
    ]
    rows.sort(key=lambda r: r["When"])
    st.dataframe(rows, hide_index=True, width="stretch")

    ts = case["timestamps"]
    a, b = st.columns(2)
    a.metric("Time in the blind phase", _minutes(ts["opened_at"], ts["blind_saved_at"]), border=True,
             help="From opening the case to saving the blind verdict (B3).")
    b.metric("Time after the reveal", _minutes(ts["blind_saved_at"], ts["submitted_at"]), border=True,
             help="From the blind verdict to submitting the outcome (B3).")


# --- Page -----------------------------------------------------------------------

def render(cases: list[dict], reviewers: list[str]) -> None:
    st.header("QA Dashboard")
    kpis(cases)
    lane_panel(cases)
    follow_up(cases)
    case_id = queue(cases)
    selected_case(cases, case_id, reviewers)
    case_history(cases)
