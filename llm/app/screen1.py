"""Screen 1 - QA manager: dashboard, lanes, queue and assignment (C1, C2).

Built from C1 (screens, states, transitions), B2 (lanes and owners),
B3 (flags, recorded fields) and concept section 5 (KPI groups).
Findings are resolved by the lane owners on screen 4 (A3: all use cases built).
Not yet included (blocked): planning / coverage / model-health KPIs (B8 and
final model results), capacity slider (D3), display of queue vs random share (C1, E).
"""
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from core import cases as store
from core import workflow as wf
from core.demo_config import REVIEWERS

try:
    import ui                      # when run by streamlit (app/ is on the path)
except ImportError:                # when imported as app.screen1 (tests)
    from app import ui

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


ALL = "All"
UNASSIGNED = "Unassigned"
FILTER_KEYS = ("queue_modality", "queue_status", "queue_reviewer")


def _chosen(values) -> set[str]:
    """Selected values of one filter; an empty set means 'All'."""
    if values is None or isinstance(values, str):
        values = [values] if values else []
    return {v for v in values if v != ALL}


def _filter_review_cases(
    cases: list[dict],
    query: str = "",
    modality=ALL,
    status=ALL,
    reviewer=ALL,
) -> list[dict]:
    """Filter dashboard rows only; do not mutate cases or change workflow state.
    Each filter takes one value or a list of values; "All" means no filter.
    Values within one filter are combined with OR, different filters with AND."""
    search = query.strip().casefold()
    modalities, statuses, reviewers = _chosen(modality), _chosen(status), _chosen(reviewer)
    filtered = []
    for case in cases:
        if modalities and _modality(case["exam_type"]) not in modalities:
            continue
        if statuses and case["status"] not in statuses:
            continue
        assigned = case["assigned_reviewer"]
        if reviewers and (assigned or "Unassigned") not in reviewers:
            continue
        searchable = (case["case_id"], case["exam_type"], assigned or "")
        if search and not any(search in str(value).casefold() for value in searchable):
            continue
        filtered.append(case)
    return filtered


def _box_key(key: str, option: str) -> str:
    return f"{key}__{option}"


def _on_all(key: str, options: list[str]) -> None:
    """'All' ticked: untick every option. 'All' cannot be unticked on its own."""
    st.session_state[_box_key(key, ALL)] = True
    for o in options:
        st.session_state[_box_key(key, o)] = False
    st.session_state[key] = []


def _on_option(key: str, options: list[str]) -> None:
    """An option ticked or unticked: 'All' is ticked only when nothing else is."""
    chosen = [o for o in options if st.session_state.get(_box_key(key, o))]
    st.session_state[key] = chosen
    st.session_state[_box_key(key, ALL)] = not chosen


def _summary(chosen: list[str], options: list[str], fmt) -> str:
    """Text on the closed dropdown, as in Excel / Power BI."""
    if not chosen or len(chosen) == len(options):
        return ALL
    if len(chosen) == 1:
        return fmt(chosen[0])
    return f"{len(chosen)} selected"


STATUS_HELP = ("<b>Pending:</b> in the queue, no reviewer yet.<br><b>Assigned:</b> given to a reviewer, not opened yet.<br>"
               "<b>In review:</b> opened, blind review in progress.<br><b>Revealed:</b> blind verdict saved, support shown.<br>"
               "<b>Done:</b> submitted, nothing to forward.<br><b>Forwarded:</b> submitted, findings sent to their owners.<br>"
               "<b>Closed:</b> all findings resolved.")



def _dropdown_filter(label: str, key: str, options: list[str], fmt=str, help: str | None = None) -> list[str]:
    """Dropdown with tick boxes: 'All' by default, one or more options otherwise.
    Returns the chosen options; an empty list means 'All'."""
    st.session_state.setdefault(key, [])
    st.session_state.setdefault(_box_key(key, ALL), True)
    chosen = [o for o in st.session_state[key] if o in options]
    ui.label(label, help)
    with st.popover(_summary(chosen, options, fmt), width="stretch"):
        st.checkbox(ALL, key=_box_key(key, ALL), on_change=_on_all, args=(key, options))
        for o in options:
            st.checkbox(fmt(o), key=_box_key(key, o), on_change=_on_option, args=(key, options))
    return chosen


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
    for key in FILTER_KEYS:
        for box in [k for k in st.session_state if str(k).startswith(key + "__")]:
            st.session_state[box] = False
        st.session_state[_box_key(key, ALL)] = True
        st.session_state[key] = []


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

def headline(cases: list[dict]) -> None:
    """Four numbers that answer 'how is the queue today?'."""
    counts = wf.status_counts(cases)
    urgent = sum(f["urgent"] and f["owner_status"] == "open" for c in cases for f in c["findings"])
    ui.kpi_cards([
        {"label": "In queue", "value": counts["in_queue"], "sub": "waiting for a reviewer",
         "zero": counts["in_queue"] == 0},
        {"label": "In review", "value": counts["in_progress"], "sub": "assigned, not yet submitted",
         "zero": counts["in_progress"] == 0},
        {"label": "Open findings", "value": counts["open_findings"],
         "sub": f"{urgent} urgent" if urgent else "none urgent", "alert": urgent > 0,
         "zero": counts["open_findings"] == 0},
        {"label": "Completed reviews", "value": counts["reviews_completed"],
         "sub": "submitted by the reviewer", "zero": counts["reviews_completed"] == 0},
        {"label": "Cases resolved", "value": counts["cases_resolved"],
         "sub": "all findings dealt with", "zero": counts["cases_resolved"] == 0},
    ])


def _elapsed_minutes(start: str | None, end: str | None) -> float | None:
    if not (start and end):
        return None
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 60


def quality(cases: list[dict]) -> None:
    """KPIs named in the final feature documents: B3 (section 5: findings per review, share of
    possibly significant discrepancies, change rate, confirm/dismiss rate, urgent and learning
    cases, share leading to an addendum, time per review) and B1 (clinical check rate).
    Lane KPIs (B2) are on the Lanes tab. Definitions and the final set belong to B8."""
    submitted = [c for c in cases if c["status"] in SUBMITTED]
    findings = [f for c in submitted for f in c["findings"]]
    discrepancies = [f for f in findings if f["lane"] == "report_discrepancy"]
    resolved = [f for f in findings if f["owner_status"] == "resolved"]
    reacted = [p for c in submitted for p in c["checklist"] if p["reaction"]]
    answered = [c["clinical_check"] for c in submitted if c.get("clinical_check")]
    times = sorted(t for c in submitted
                   if (t := _elapsed_minutes(c["timestamps"]["opened_at"], c["timestamps"]["submitted_at"])) is not None)
    median = times[len(times) // 2] if times else None
    waits = sorted(w for c in submitted for f in c["findings"] if f["resolved_at"]
                   if (w := _elapsed_minutes(c["timestamps"]["submitted_at"], f["resolved_at"])) is not None)
    resolve_median = waits[len(waits) // 2] if waits else None
    n = len(submitted)
    confirmed = sum(p["reaction"] == "confirm" for p in reacted)

    ui.kpi_rings(
        "Review quality", f"this session · {n} submitted reviews",
        rates=[
            {"label": "Outcome changed after reveal", "unit": "reviews", "whole": n,
             "part": sum(bool(c["outcome_changed"]) for c in submitted)},
            {"label": "Possibly significant discrepancies", "unit": "discrepancies", "whole": len(discrepancies),
             "part": sum(f["significance"] == "possibly_significant" for f in discrepancies)},
            {"label": "Findings that led to an addendum", "unit": "resolved", "whole": len(resolved),
             "part": sum(f["owner_decision"] == "Addendum written" for f in resolved)},
            {"label": "Checklist points confirmed", "unit": "points", "whole": len(reacted), "part": confirmed},
            {"label": "Clinical check answered 'Checked'", "unit": "reviews", "whole": len(answered),
             "part": sum(a["answer"] == "checked" for a in answered)},
        ],
        figures=[
            {"label": "Findings per review", "value": f"{len(findings) / n:.1f}" if n else "–",
             "note": f"{len(findings)} in {n} reviews" if n else ""},
            {"label": "Time per review", "value": f"{median:.0f} min" if median is not None else "–",
             "note": "median"},
            {"label": "Time to resolve", "value": ui.duration_text(resolve_median) or "–",
             "note": "median, submitted to resolved"},
            {"label": "Urgent cases", "value": sum(any(f["urgent"] for f in c["findings"]) for c in submitted),
             "note": "with an urgent finding"},
            {"label": "Learning cases", "value": sum(bool(f["learning_case"]) for f in findings),
             "note": "for peer learning"},
        ],
    )


def _found(case: dict) -> str:
    """When the reviewer found the problem: already in the blind review, or only after the reveal
    (blind verdict 'No concern'). Shows what the support added, case by case."""
    bv = case.get("blind_verdict") or {}
    return "After reveal" if bv.get("option") == "no_concern" else "Blind review"


# --- Findings tracker -----------------------------------------------------------

# One-sentence definition of each finding type (B2, section 1)
TYPE_DEFINITIONS = {
    "report_discrepancy": "Something already in the report or images is wrong or missing.",
    "pending_images": "Prior images or additional imaging are needed before the report can be completed.",
    "clinical_history_missing": "The report cannot be fully judged without clinical information.",
    "follow_up": "A recommended further examination must be tracked until it happens.",
    "communication": "An important or unexpected finding whose communication is not documented.",
    "planned_correlation": "A planned comparison with a pathology result after a biopsy.",
}
# B2 calls them "lanes"; the tracker shows them as "finding types".

COMPARE = ["Any", "More than", "Less than", "Exactly"]
FLAG_OPTIONS = ["Urgent", "Learning case", "None"]
OPEN_KEYS = ("open_type", "open_flags")
RESOLVED_KEYS = ("resolved_type", "resolved_decision")


def _days_match(days: float | None, compare: str, n: int) -> bool:
    """Day filter: whole days, as shown in the table ('today' and '16 h' count as 0)."""
    if compare == "Any":
        return True
    if days is None:
        return False
    d = int(days)
    return d > n if compare == "More than" else d < n if compare == "Less than" else d == n


def _clear_findings_filters(prefix: str, dropdowns: tuple[str, ...]) -> None:
    """Button callback: reset the search, the dropdowns and the day filter of one table."""
    st.session_state[f"{prefix}_search"] = ""
    st.session_state[f"{prefix}_days_compare"] = "Any"
    st.session_state[f"{prefix}_days_n"] = 0
    for key in dropdowns:
        for box in [k for k in st.session_state if str(k).startswith(key + "__")]:
            st.session_state[box] = False
        st.session_state[_box_key(key, ALL)] = True
        st.session_state[key] = []


def _days_filter(label: str, prefix: str) -> tuple[str, int]:
    """'Any / More than / Less than / Exactly' + a number + 'days'."""
    ui.label(label)
    compare_col, n_col, unit_col = st.columns([1.15, 0.75, 0.5], vertical_alignment="center")
    with compare_col:
        compare = st.selectbox(label, COMPARE, key=f"{prefix}_days_compare", label_visibility="collapsed")
    with n_col:
        n = st.number_input(f"{label} (days)", min_value=0, step=1, key=f"{prefix}_days_n",
                            label_visibility="collapsed", disabled=compare == "Any")
    with unit_col:
        ui.unit("days")
    return compare, int(n)


def _findings_filters(prefix: str, third: tuple[str, str, list[str]], days_label: str) -> dict:
    """Search, Finding type, a third dropdown, a day filter and Clear filters, in one row."""
    type_names = list(store.LANES.values())
    third_label, third_key, third_options = third
    search_col, type_col, third_col, days_col, clear_col = st.columns(
        [1.8, 1.2, 1, 1.6, 0.75], vertical_alignment="bottom")
    with search_col:
        ui.label("Search")
        query = st.text_input("Search", placeholder="Finding ID or what and where",
                              key=f"{prefix}_search", label_visibility="collapsed")
    with type_col:
        types = _dropdown_filter("Finding type", f"{prefix}_type", type_names)
    with third_col:
        third_chosen = _dropdown_filter(third_label, third_key, third_options)
    with days_col:
        compare, n = _days_filter(days_label, prefix)
    with clear_col:
        st.button("Clear filters", key=f"{prefix}_clear", width="stretch",
                  on_click=_clear_findings_filters,
                  args=(prefix, (f"{prefix}_type", third_key)))
    return {"query": query.strip().casefold(), "types": set(types), "third": set(third_chosen),
            "compare": compare, "n": n}


def _search_hit(query: str, row: dict) -> bool:
    return not query or any(query in str(row[k]).casefold() for k in ("Finding", "What and where"))


def lanes(cases: list[dict]) -> None:
    """Findings tracker: counts per finding type, then open and resolved findings, each with filters."""
    counts = wf.lane_counts(cases)
    urgent_by_lane = {lane: 0 for lane in store.LANES}
    oldest = {lane: None for lane in store.LANES}
    for c in cases:
        for f in c["findings"]:
            if f["owner_status"] != "open":
                continue
            if f["urgent"]:
                urgent_by_lane[f["lane"]] += 1
            days = _days_since(c["timestamps"]["submitted_at"])
            if days is not None and (oldest[f["lane"]] is None or days > oldest[f["lane"]]):
                oldest[f["lane"]] = days

    def card(lane: str, name: str) -> dict:
        n_open, n_resolved = counts[lane]["open"], counts[lane]["resolved"]
        pills, note = [], ""
        if n_open:
            if urgent_by_lane[lane]:
                pills.append((f"urgent: {urgent_by_lane[lane]}", "urgent"))
            pills.append((f"oldest: {ui.days_text(oldest[lane])}", "oldest"))
        else:
            note = "nothing waiting" if n_resolved else "no findings yet"
        return {"key": lane, "name": name, "open": n_open, "resolved": n_resolved,
                "pills": pills, "note": note}

    ui.section_rule("Finding types", "Open and resolved findings per type",
                    help_html=ui.type_help({k: (store.LANES[k], TYPE_DEFINITIONS[k]) for k in store.LANES}))
    ui.type_cards([card(lane, name) for lane, name in store.LANES.items()])

    type_key = {name: lane for lane, name in store.LANES.items()}
    type_style = lambda v: ui.type_cell_style(type_key.get(v, ""))

    # --- Open ---
    open_items = []
    for c in cases:
        for f in c["findings"]:
            if f["owner_status"] != "open":
                continue
            flags = [t for t, on in (("Urgent", f["urgent"]), ("Learning case", f["learning_case"])) if on]
            waiting = _days_since(c["timestamps"]["submitted_at"])
            open_items.append({
                "Finding": f["finding_id"],
                "Found in": _found(c),
                "Finding type": store.LANES[f["lane"]],
                "What and where": f["what_where"],
                "Flags": " · ".join(flags),
                "Contact": ("Documented" if f.get("contact") else "Missing") if f["urgent"] else "",
                "Waiting": ui.days_text(waiting),
                "Owner": LANE_OWNERS[f["lane"]],
                "_urgent": f["urgent"], "_days": waiting, "_flags": set(flags) or {"None"},
            })

    ui.section_divider()
    ui.section_rule("Open cases", "Waiting for their owner")
    flt = _findings_filters("open", ("Flags", "open_flags", FLAG_OPTIONS), "Waiting")
    shown = [r for r in open_items
             if _search_hit(flt["query"], r)
             and (not flt["types"] or r["Finding type"] in flt["types"])
             and (not flt["third"] or r["_flags"] & flt["third"])
             and _days_match(r["_days"], flt["compare"], flt["n"])]
    ui.showing(f"Showing {len(shown)} of {len(open_items)} open findings")
    if not open_items:
        st.caption("No open findings.")
    elif not shown:
        st.info("No open findings match your filters. Try a different search or clear the filters.")
    else:
        shown.sort(key=lambda r: (not r["_urgent"], -(r["_days"] or 0)))   # urgent first, then longest waiting
        ui.table(
            [{k: v for k, v in r.items() if not k.startswith("_")} for r in shown],
            styles={
                "Finding type": type_style,
                "Flags": lambda v: "color:#B91C1C;font-weight:600;" if "Urgent" in v else "color:#1D4ED8;",
                "Contact": lambda v: "color:#B91C1C;font-weight:600;" if v == "Missing" else "color:#15803D;",
            },
            widths={"Finding": "10%", "Found in": "10%", "Finding type": "13%", "What and where": "26%",
                    "Flags": "10%", "Contact": "9%", "Waiting": "7%", "Owner": "15%"},
        )

    # --- Resolved ---
    resolved_items = []
    for c in cases:
        for f in c["findings"]:
            if f["owner_status"] != "resolved":
                continue
            minutes = _elapsed_minutes(c["timestamps"]["submitted_at"], f["resolved_at"])
            resolved_items.append({
                "Finding": f["finding_id"],
                "Found in": _found(c),
                "Finding type": store.LANES[f["lane"]],
                "What and where": f["what_where"],
                "Owner": LANE_OWNERS[f["lane"]],
                "Owner decision": f["owner_decision"],
                "Resolved": (f["resolved_at"] or "")[:10],
                "Time to resolve": ui.duration_text(minutes),
                "Case status": ui.status_label(c["status"]),
                "_days": None if minutes is None else minutes / (24 * 60),
            })
    decisions = sorted({r["Owner decision"] for r in resolved_items if r["Owner decision"]})

    ui.section_divider()
    ui.section_rule("Resolved cases", "Acted on by their owner")
    flt = _findings_filters("resolved", ("Owner decision", "resolved_decision", decisions), "Time to resolve")
    shown = [r for r in resolved_items
             if _search_hit(flt["query"], r)
             and (not flt["types"] or r["Finding type"] in flt["types"])
             and (not flt["third"] or r["Owner decision"] in flt["third"])
             and _days_match(r["_days"], flt["compare"], flt["n"])]
    ui.showing(f"Showing {len(shown)} of {len(resolved_items)} resolved findings")
    if not resolved_items:
        st.caption("No resolved findings yet.")
    elif not shown:
        st.info("No resolved findings match your filters. Try a different search or clear the filters.")
    else:
        shown.sort(key=lambda r: r["Resolved"], reverse=True)              # most recently resolved first
        ui.table([{k: v for k, v in r.items() if not k.startswith("_")} for r in shown], styles={
            "Finding type": type_style,
            "Case status": ui.status_cell_style,
            "Owner decision": lambda v: "color:#15803D;font-weight:600;" if v == "Addendum written" else "",
        }, widths={"Finding": "10%", "Found in": "9%", "Finding type": "11%", "What and where": "19%",
                   "Owner": "14%", "Owner decision": "11%", "Resolved": "9%", "Time to resolve": "9%",
                   "Case status": "8%"})


def queue(cases: list[dict]) -> str | None:
    """Search and filter the full case list; selection source remains hidden (C1, E)."""

    modalities = [m for m in ("CT", "MR", "XR", "US", "MG", "Other")
                  if any(_modality(c["exam_type"]) == m for c in cases)]
    # all demo reviewers (alphabetical), plus any other name found in the cases
    available_reviewers = sorted(set(REVIEWERS) | {c["assigned_reviewer"] for c in cases
                                                   if c["assigned_reviewer"] is not None})

    search_col, modality_col, status_col, reviewer_col, clear_col = st.columns(
        [2.5, 1, 1.3, 1.5, 0.8], vertical_alignment="bottom")
    with search_col:
        ui.label("Search")
        query = st.text_input("Search", placeholder="Case ID, examination or reviewer",
                              key="queue_search", label_visibility="collapsed")
    with modality_col:
        modality = _dropdown_filter("Modality", "queue_modality", modalities)
    with status_col:
        status = _dropdown_filter("Status", "queue_status", list(store.STATUSES), _status_label, help=STATUS_HELP)
    with reviewer_col:
        reviewer = _dropdown_filter("Reviewer", "queue_reviewer",
                                    ["Unassigned", *available_reviewers])

    with clear_col:
        # always enabled; a disabled button looks clickable in the dark theme
        st.button("Clear filters", on_click=_clear_review_filters, width="stretch")

    filtered = _filter_review_cases(cases, query, modality, status, reviewer)
    ui.table_hint("Click on a case in the table to assign it or see its history.",
                  f"Showing {len(filtered)} of {len(cases)} cases")

    if not filtered:
        st.info("No cases match your filters. Try a different search or clear the filters.")
        return None

    rows = [
        {
            "Case": c["case_id"],
            "Exam": c["exam_type"],
            "Date": c["exam_date"],
            "Status": _status_label(c["status"]),
            "Reviewer": c["assigned_reviewer"] or UNASSIGNED,
            "Score": c["selection"]["score"],
            "Rank": c["selection"]["rank_position"],
            # last column: text, so nothing important sits under the table's scroll bar
            "Assigned for": (ui.days_text(_days_since(c["timestamps"]["assigned_at"]))
                             if c["status"] in IN_PROGRESS else ui.EMPTY),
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
    # Clicking any cell selects its case: no tick-box column; the whole row is highlighted.
    previous = st.session_state.get(table_key)
    cells = (previous or {}).get("selection", {}).get("cells") or []
    selected_row = cells[0][0] if cells else None
    table = (pd.DataFrame(rows).style
             .apply(lambda row: [ui.SELECTED_ROW if row.name == selected_row else "" for _ in row], axis=1)
             .map(lambda v: "color: #8a8f98" if v == UNASSIGNED else "", subset=["Reviewer"])
             .map(ui.status_cell_style, subset=["Status"]))
    event = st.dataframe(table, hide_index=True, width="stretch", key=table_key,
                         on_select="rerun", selection_mode="single-cell",
                         # widths are relative: the table still fills the page, Exam gets the most room
                         column_config={
                             "Case": st.column_config.TextColumn(width=100),
                             "Exam": st.column_config.TextColumn(width=300),
                             "Date": st.column_config.TextColumn(width=110),
                             "Status": st.column_config.TextColumn(width=120),
                             "Reviewer": st.column_config.TextColumn(width=180),
                             "Score": st.column_config.NumberColumn(
                                 format="%.3f", help="Model score (simulated in the demo)", width=90),
                             "Rank": st.column_config.NumberColumn(
                                 help="Position in the ranking (simulated in the demo)", width=90),
                             "Assigned for": st.column_config.TextColumn(
                                 help="How long an open review has been with the reviewer", width=120),
                         })
    picked = [cell[0] for cell in event.selection.cells]
    return rows[picked[0]]["Case"] if picked and picked[0] < len(rows) else None


def selected_case(cases: list[dict], case_id: str | None, reviewers: list[str]) -> None:
    """Panel under the table for the selected case (C1, D).
    Open cases: assign, reassign or unassign, with the history folded away.
    Cases with a saved blind verdict: assignment is closed, the history is shown directly.
    Replaces the separate Assignment and Case history sections."""
    if case_id is None:
        return
    case = next(c for c in cases if c["case_id"] == case_id)
    status = case["status"]
    current = case["assigned_reviewer"]

    with st.container(border=True, key="selected_case"):
        ui.case_head(case_id, case["exam_type"])
        ui.assigned_to(current)
        ui.status_line(status, _status_sentence(case))

        if status in ASSIGNABLE:
            load = reviewer_workload(cases, reviewers)

            def reviewer_option(r: str) -> str:
                n = load[r]
                return f"{ui.bold_text(r)} · {n} open review{'' if n == 1 else 's'}"

            pick, assign_col, unassign_col, _ = st.columns([2.2, 0.8, 0.8, 2], vertical_alignment="bottom")
            with pick:
                ui.label("Reviewer")
                reviewer = st.selectbox(
                    "Reviewer", reviewers, key=f"assign_reviewer_{case_id}", label_visibility="collapsed",
                    index=reviewers.index(current) if current in reviewers else None,
                    placeholder="Choose a reviewer", format_func=reviewer_option)
            label = "Assign" if status == "pending" else "Reassign"
            if assign_col.button(label, type="primary", width="stretch",
                                 disabled=(reviewer is None or reviewer == current), key=f"assign_btn_{case_id}"):
                _run(wf.assign_case, case_id, reviewer, done_msg=f"{case_id} assigned to {reviewer}")
            if status in UNASSIGNABLE and unassign_col.button(
                    "Unassign", width="stretch", key=f"unassign_btn_{case_id}"):
                _run(wf.unassign_case, case_id, done_msg=f"{case_id} back to the queue")

        if case["history"]:
            ui.section("History")
            _history(case)


def _status_sentence(case: dict) -> str:
    """What the status means for this case, next to its coloured badge."""
    who = case["assigned_reviewer"]
    return {
        "pending": "Waiting for a reviewer. Choose one below.",
        "assigned": f"With {who}, not opened yet. You can still reassign or unassign it.",
        "in_review": f"{who} is doing the blind review. You can still reassign or unassign it.",
        "revealed": f"Blind verdict saved; {who} is deciding. Assignment is closed.",
        "done": "Review submitted with no issue. Nothing to follow up.",
        "forwarded": "Review submitted. Findings are with their owners; see the Findings tracker.",
        "closed": "All findings resolved. Nothing left to do.",
    }[case["status"]]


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


def _history(case: dict) -> None:
    """Timeline of one case from the recorded history and finding resolutions (audit trail)."""
    rows = [
        {"When": h["at"][:16].replace("T", " "), "What": ACTION_LABELS.get(h["action"], h["action"]),
         "By": "QA manager" if h["by"] == "qa_manager" else h["by"],
         "Status": f"{_status_label(h['from'])} → {_status_label(h['to'])}"}
        for h in case["history"]
    ]
    rows += [
        {"When": f["resolved_at"][:16].replace("T", " "),
         "What": f"{f['finding_id']} resolved: {f['owner_decision']}",
         "By": LANE_OWNERS[f["lane"]], "Status": ""}
        for f in case["findings"] if f["resolved_at"]
    ]
    rows += [
        {"When": f["contact"]["at"][:16].replace("T", " "),
         "What": f"{f['finding_id']} urgent contact documented: {store.CONTACT_METHODS[f['contact']['method']]}",
         "By": f["contact"]["by"], "Status": ""}
        for f in case["findings"] if f.get("contact")
    ]
    if not rows:
        st.caption("No actions recorded yet.")
        return
    rows.sort(key=lambda r: (r["When"], r["What"] == "Closed"))   # a finding is resolved before its case closes
    ui.table(rows, widths={"When": "16%", "What": "40%", "By": "22%", "Status": "22%"})



# --- Page -----------------------------------------------------------------------

def render(cases: list[dict], reviewers: list[str]) -> None:
    headline(cases)
    quality(cases)
    st.html("<hr class='qa-divider'>")
    tab_cases, tab_lanes = st.tabs(["Reports and assignment", "Findings tracker"])
    with tab_cases:
        case_id = queue(cases)
        selected_case(cases, case_id, reviewers)
    with tab_lanes:
        lanes(cases)
