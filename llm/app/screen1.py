"""Screen 1 - QA manager: dashboard, lanes, queue and assignment (C1, C2).

Built from C1 (screens, states, transitions), B2 (lanes and owners),
B3 (flags, recorded fields) and concept section 5 (KPI groups).
Findings are resolved by the lane owners on screen 4 (A3: all use cases built).
Indicators (B8): review share with expected vs recorded addenda, completion, findings that led to an
addendum, findings rate queue vs random share, open announcements, data completeness, patient groups.
Not included: capacity slider (D3: the queue is fixed at the top 10 %), rates per patient group (hidden
in the demo, see patient_groups).
"""
import html
from datetime import datetime, timezone

import streamlit as st

from core import cases as store
from core import workflow as wf
from core.demo_config import REVIEWERS

try:
    import ui                      # when run by streamlit (app/ is on the path)
    from case_table import CASE_ROWS_VISIBLE, html_table, reviewer_picker
except ImportError:                # when imported as app.screen1 (tests)
    from app import ui
    from app.case_table import CASE_ROWS_VISIBLE, html_table, reviewer_picker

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

# Columns of the case table (list on the left, selected case on the right)
QUEUE_COLUMNS = [
    {"key": "case", "label": "Case", "mono": True},                     # note_id in MIMIC mode
    {"key": "exam", "label": "Examination"},                             # main_exam_name in MIMIC mode
    {"key": "status", "label": "Status", "badge": "status_key", "sort_by": "status_order", "help": "Pending: in the queue, no reviewer yet\nAssigned: given to a reviewer, not opened yet\nIn review: opened, blind review in progress\nRevealed: blind verdict saved, support shown\nDone: submitted, nothing to forward\nForwarded: submitted, findings sent to their owners\nClosed: all findings resolved"},
    {"key": "reviewer", "label": "Reviewer", "empty_label": "Unassigned"},
    {"key": "signed", "label": "Exam date", "sort_by": "date"},         # charttime in MIMIC mode
    {"key": "priority", "label": "Review priority", "badge": "priority", "sort_by": "rank", "help": "Highest: top 1% of reports by risk of a later addendum. High: top 1-5%. Medium: top 5-10%. Random check: drawn at random as the unbiased control"},    
    {"key": "assigned_for", "label": "Assigned for", "sort_by": "assigned_days",
     "help": "How long an open review has been with the reviewer"},
]

ACTIVE, ALL_REPORTS = "active", "all"

# Demo layout: the list is as tall as its rows (one line each, 48 px), and the selected-case card
# ends on the same line as the list. The card never gets shorter than CARD_MIN_HEIGHT, the room
# the tallest card of the demo needs (a pending case with the reviewer list).
ROW_HEIGHT, HEADER_HEIGHT = 50, 44
VISIBLE_ROWS = 20                # rows shown at once; more rows scroll inside the table (header stays)
CARD_OFFSET = 104                # px, title row + filter row above the table
CARD_MIN_HEIGHT = 698            # px, = the card next to all 11 demo reports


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
        if modalities and _modality_of(case) not in modalities:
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


# The tick boxes get a new key (a new "generation") after every change, so the browser always
# draws them from the chosen options kept in session state. With fixed keys, a box changed from
# Python could keep its old value in the browser, and the first click then went back to "All".
def _gen(key: str) -> int:
    return st.session_state.get(f"{key}__gen", 0)


def _box_key(key: str, option: str) -> str:
    return f"{key}__{option}__{_gen(key)}"


def _bump(key: str) -> None:
    st.session_state[f"{key}__gen"] = _gen(key) + 1


def _on_all(key: str, options: list[str]) -> None:
    """'All' ticked: no filter. 'All' cannot be unticked on its own."""
    st.session_state[key] = []
    _bump(key)


def _on_option(key: str, options: list[str], option: str) -> None:
    """One option ticked or unticked; 'All' is ticked only when nothing else is."""
    chosen = [o for o in st.session_state.get(key, []) if o in options]
    if st.session_state.get(_box_key(key, option)):
        chosen = [o for o in options if o in chosen or o == option]      # keep the order of the list
    else:
        chosen = [o for o in chosen if o != option]
    st.session_state[key] = chosen
    _bump(key)


def _reset_dropdown(key: str) -> None:
    st.session_state[key] = []
    _bump(key)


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
               "<b>Closed:</b> all findings resolved")



def _dropdown_filter(label: str, key: str, options: list[str], fmt=str, help: str | None = None,
                     inline: bool = False) -> list[str]:
    """Dropdown with tick boxes: 'All' by default, one or more options otherwise.
    Returns the chosen options; an empty list means 'All'. inline=True writes the label
    on the dropdown itself ("Modality: All") instead of above it."""
    st.session_state.setdefault(key, [])
    chosen = [o for o in st.session_state[key] if o in options]
    summary = _summary(chosen, options, fmt)
    if not inline:
        ui.label(label, help)
    # Fixed key: the label changes ("All" -> "Pending"), and without a key Streamlit would treat
    # the popover as a new element on that first change and could lose the first click.
    with st.popover(f"{label}: {summary}" if inline else summary, width="stretch", key=f"{key}__popover"):
        st.checkbox(ALL, value=not chosen, key=_box_key(key, ALL), on_change=_on_all, args=(key, options))
        for o in options:
            st.checkbox(fmt(o), value=o in chosen, key=_box_key(key, o), on_change=_on_option,
                        args=(key, options, o))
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
        _reset_dropdown(key)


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
        st.session_state["flash"] = done_msg
        st.rerun()
    except wf.WorkflowError as e:
        st.error(str(e))


# --- Sections -----------------------------------------------------------------

def headline(cases: list[dict]) -> None:
    """Where the cases are today: one bar split by stage, open findings as a red note."""
    counts = wf.status_counts(cases)
    urgent = sum(f["urgent"] and f["owner_status"] == "open" for c in cases for f in c["findings"])
    with_owner = counts["reviews_completed"] - counts["cases_resolved"]     # forwarded, findings still open
    n_open = counts["open_findings"]
    alert = None
    if n_open:
        alert = f"{n_open} open finding{'s' if n_open != 1 else ''}" + (f" · {urgent} urgent" if urgent else "")
    ui.pipeline(
        "Where the cases are", [
            {"label": "Waiting for a reviewer", "value": counts["in_queue"], "sub": "not yet assigned", "cls": "wait"},
            {"label": "With a reviewer", "value": counts["in_progress"], "sub": "review in progress", "cls": "rev"},
            {"label": "With a finding owner", "value": with_owner, "sub": "reviewed, findings forwarded", "cls": "owner"},
            {"label": "Resolved", "value": counts["cases_resolved"], "sub": "nothing left to do", "cls": "done"}],
        note=f"{len(cases)} cases · {counts['reviews_completed']} reviews completed", alert=alert)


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
             "part": sum(f["owner_decision"] == store.ADDENDUM_WRITTEN for f in resolved)},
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
    "report_discrepancy": "Something already in the report or images is wrong or missing",
    "pending_images": "A prior study or additional imaging is needed before the report can be completed",
    "clinical_history_missing": "The report cannot be fully judged without clinical information",
    "follow_up": "A recommended further examination must be tracked until it happens",
    "communication": "An important or unexpected finding whose communication is not documented",
    "planned_correlation": "A planned comparison with a pathology result after a biopsy",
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
        _reset_dropdown(key)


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

    ui.section_rule("Finding types", None,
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
                "Waiting": ui.days_text(waiting).capitalize(),
                "Owner": LANE_OWNERS[f["lane"]],
                "_urgent": f["urgent"], "_days": waiting, "_flags": set(flags) or {"None"},
            })

    ui.section_divider()
    ui.section_rule("Open findings", "Waiting for their owner")
    flt = _findings_filters("open", ("Flags", "open_flags", FLAG_OPTIONS), "Waiting")
    shown = [r for r in open_items
             if _search_hit(flt["query"], r)
             and (not flt["types"] or r["Finding type"] in flt["types"])
             and (not flt["third"] or r["_flags"] & flt["third"])
             and _days_match(r["_days"], flt["compare"], flt["n"])]
    ui.showing(f"Showing {len(shown)} of {len(open_items)} open findings")
    if not open_items:
        st.caption("No open findings")
    elif not shown:
        st.info("No open findings match these filters")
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
                "Resolved": _date(f["resolved_at"]), "_resolved": f["resolved_at"] or "",
                "Time to resolve": ui.duration_text(minutes),
                "Case status": ui.status_label(c["status"]),
                "_days": None if minutes is None else minutes / (24 * 60),
            })
    decisions = sorted({r["Owner decision"] for r in resolved_items if r["Owner decision"]})

    ui.section_divider()
    ui.section_rule("Resolved findings", "Acted on by their owner")
    flt = _findings_filters("resolved", ("Owner decision", "resolved_decision", decisions), "Time to resolve")
    shown = [r for r in resolved_items
             if _search_hit(flt["query"], r)
             and (not flt["types"] or r["Finding type"] in flt["types"])
             and (not flt["third"] or r["Owner decision"] in flt["third"])
             and _days_match(r["_days"], flt["compare"], flt["n"])]
    ui.showing(f"Showing {len(shown)} of {len(resolved_items)} resolved findings")
    if not resolved_items:
        st.caption("No resolved findings yet")
    elif not shown:
        st.info("No resolved findings match these filters")
    else:
        shown.sort(key=lambda r: r["_resolved"], reverse=True)              # most recently resolved first
        ui.table([{k: v for k, v in r.items() if not k.startswith("_")} for r in shown], styles={
            "Finding type": type_style,
            "Case status": ui.status_cell_style,
            "Owner decision": lambda v: "color:#15803D;font-weight:600;" if v == store.ADDENDUM_WRITTEN else "",
        }, widths={"Finding": "10%", "Found in": "9%", "Finding type": "11%", "What and where": "19%",
                   "Owner": "14%", "Owner decision": "11%", "Resolved": "9%", "Time to resolve": "9%",
                   "Case status": "8%"})


def queue_header(cases: list[dict]) -> str:
    """'Report queue' title with the Active / All reports switch on the right."""
    n_active = sum(c["status"] not in SUBMITTED for c in cases)
    labels = {ACTIVE: f"Active\u2002·\u2002{n_active}", ALL_REPORTS: f"All reports\u2002·\u2002{len(cases)}"}
    title, switch = st.columns([3, 2], vertical_alignment="center")
    with title:
        ui.section_rule("Cases")
    with switch, st.container(horizontal=True, horizontal_alignment="right"):
        scope = st.segmented_control("Show", [ACTIVE, ALL_REPORTS], format_func=labels.get,
                                     default=ALL_REPORTS, key="queue_scope", label_visibility="collapsed")
    return scope or ALL_REPORTS


def queue_filters(cases: list[dict]) -> list[dict]:
    """Search and filters above the case list; returns the cases that match (C1, E)."""

    modalities = sorted({_modality_of(c) for c in cases})
    # all demo reviewers (alphabetical), plus any other name found in the cases
    available_reviewers = sorted(set(REVIEWERS) | {c["assigned_reviewer"] for c in cases
                                                   if c["assigned_reviewer"] is not None})
    statuses = sorted({c["status"] for c in cases}, key=store.STATUSES.index)

    search_col, modality_col, status_col, reviewer_col, clear_col = st.columns(
        [1.6, 1.3, 1.1, 1.3, 0.65], vertical_alignment="bottom", gap="small")
    with search_col:
        query = st.text_input("Search", placeholder="Search reports",
                              key="queue_search", label_visibility="collapsed")
    with modality_col:
        modality = _dropdown_filter("Modality", "queue_modality", modalities, inline=True)
    with status_col:
        status = _dropdown_filter("Status", "queue_status", statuses, _status_label, inline=True)
    with reviewer_col:
        reviewer = _dropdown_filter("Reviewer", "queue_reviewer",
                                    ["Unassigned", *available_reviewers], inline=True)
    with clear_col:
        st.button("Clear", on_click=_clear_review_filters, width="stretch", key="queue_clear",
                  help="Clear the search and the filters")

    return _filter_review_cases(cases, query, modality, status, reviewer)


def queue_table(filtered: list[dict], scope: str) -> str | None:
    """The case list (left column); returns the selected case ID, or None."""
    if not filtered:
        st.info("No cases match these filters")
        return None
    case_id = html_table(_case_rows(filtered), QUEUE_COLUMNS, "review_cases_table", selectable=True,
                         id_key="case", status_styles={**ui.STATUS_STYLE, **PRIORITY_STYLE},
                         max_height=HEADER_HEIGHT + ROW_HEIGHT * min(max(len(filtered), 1), VISIBLE_ROWS) + 2)
    what = "active report" if scope == ACTIVE else "report"
    st.html(f"<div class='qa-queue-foot'>{len(filtered)} {what}{'' if len(filtered) == 1 else 's'}"
            " · Select a row to assign or see details</div>")
    return case_id


def _case_rows(cases: list[dict]) -> list[dict]:
    """One row per case for the case table, highest priority (lowest rank) first.
    Score and rank stay visible only to the QA manager (screen 1)."""
    return [
        {
            "case": c["case_id"],
            "exam": _exam_name(c["exam_type"]),
            "date": c["exam_date"],
            "signed": _date(c["exam_date"])[:6],      # '30 Nov': the year is in the selected case
            "status": _status_label(c["status"]),
            "status_key": c["status"],
            "status_order": store.STATUSES.index(c["status"]),
            "reviewer": c["assigned_reviewer"],
            "score": c["selection"]["score"],
            "rank": c["selection"]["rank_position"], "priority": _priority(c),
            "assigned_for": (ui.days_text(_days_since(c["timestamps"]["assigned_at"])).capitalize()
                             if c["status"] in IN_PROGRESS else None),
            "assigned_days": (_days_since(c["timestamps"]["assigned_at"])
                              if c["status"] in IN_PROGRESS else None),
        }
        for c in sorted(cases, key=lambda c: c["selection"]["rank_position"]
                        if c["selection"]["rank_position"] is not None else 10**9)
    ]


CARD_CSS = """<style>
.qa-queue-title {font-size:1.15rem; font-weight:600; color:#1B2433;}
.qa-queue-foot {font-size:0.82rem; color:#6B7787; margin-top:-0.3rem;}
.st-key-queue_scope button {font-variant-numeric:tabular-nums; font-size:0.85rem;}
.st-key-queue_scope button[aria-checked="true"] {background:#1F3A5F !important; color:#fff !important;
  border-color:#1F3A5F !important;}
.st-key-queue_scope button[aria-checked="true"] p {color:#fff !important;}
.st-key-queue_scope .stMarkdownBadge {display:inline-flex !important; align-items:center; justify-content:center;
  min-width:20px; height:20px; padding:0 6px !important; margin-left:6px; border-radius:999px !important;
  background-color:#E9EDF3 !important; color:#3E4A5C !important; font-size:0.72rem !important;
  font-weight:600; line-height:1 !important; vertical-align:middle; position:relative; top:-1px;}
.st-key-queue_scope button[aria-checked="true"] .stMarkdownBadge {background-color:rgba(255,255,255,0.22) !important;
  color:#fff !important;}
.st-key-queue_search input {background:#fff !important;}
.st-key-queue_search [data-baseweb="input"] {background:#fff !important; border:1px solid rgba(27,36,51,0.2) !important;}
.qa-empty {border:1px dashed #CBD3DE; border-radius:8px; padding:3rem 1.5rem; text-align:center;
  color:#6B7787; font-size:0.95rem;}
.st-key-selected_case {background:#fff; border-color:#E3E8EF !important; border-radius:8px !important;
  overflow-y:auto;}
.st-key-selected_case [data-testid="stVerticalBlock"] {gap:0.55rem;}
/* header */
.qa-p-top {display:flex; justify-content:space-between; align-items:center;}
.qa-p-cid {font-size:0.78rem; font-weight:600; color:#6B7787; letter-spacing:0.06em; text-transform:uppercase;}
.qa-p-badge {display:inline-flex; align-items:center; gap:6px; font-size:0.8rem; font-weight:600;
  border-radius:999px; padding:3px 10px 3px 9px; line-height:1.4;}
.qa-p-badge .dot {width:7px; height:7px; border-radius:50%; background:currentColor;}
.qa-p-exam {font-size:1.3rem; font-weight:650; color:#1B2433; margin:0.35rem 0 0.15rem 0; line-height:1.25;}
.qa-p-sub {font-size:0.85rem; color:#6B7787;}
/* score / rank / assigned for */
.qa-p-stats {display:grid; grid-template-columns:repeat(3, 1fr); border:1px solid #E3E8EF; border-radius:8px;
  margin-top:0.85rem;}
.qa-p-stats > div {padding:0.55rem 0.75rem;}
.qa-p-stats > div + div {border-left:1px solid #EEF1F5;}
.qa-p-stats .l {font-size:0.75rem; color:#6B7787;}
.qa-p-stats .v {font-size:1.05rem; font-weight:650; color:#1B2433; margin-top:1px; font-variant-numeric:tabular-nums;}
.qa-p-stats .v.none {color:#A3ADBA; font-weight:500;}
.qa-p-na {background:#F3F6FA; border-left:3px solid #1F3A5F; border-radius:0 6px 6px 0; padding:0.6rem 0.85rem;
  margin-top:0.75rem;}
.qa-p-na .l {font-size:0.75rem; color:#4A5A70; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;}
.qa-p-na .v {font-size:0.95rem; font-weight:600; color:#1B2433; line-height:1.35; margin-top:2px;}
/* sections */
.qa-p-sec {display:flex; align-items:baseline; justify-content:space-between; border-top:1px solid #EEF1F5;
  padding-top:0.9rem; margin-top:0.35rem; font-size:1rem; font-weight:650; color:#1B2433;}
.qa-p-sec small {font-size:0.8rem; font-weight:500; color:#6B7787;}
.qa-p-lbl {font-size:0.8rem; font-weight:600; color:#4A5A70; margin-top:0.2rem;}
.qa-p-who {display:flex; align-items:center; gap:10px; border:1px solid #E3E8EF; border-radius:8px; padding:0.6rem 0.75rem;}
.qa-p-who .av, .qa-av {width:34px; height:34px; border-radius:50%; background:#DCE6F3; color:#1F3A5F; font-weight:700;
  font-size:0.82rem; display:flex; align-items:center; justify-content:center; flex:none;}
.qa-p-who .nm {font-size:0.95rem; font-weight:600; color:#1B2433;}
.qa-p-who .s {font-size:0.8rem; color:#6B7787;}
.st-key-selected_case button p {font-size:0.9rem;}
.st-key-selected_case [data-testid="stBaseButton-primary"] p {font-weight:600;}
[class*="st-key-unassign_btn_"] button {border-color:#E7B9B5 !important; color:#9B3A33 !important;}
[class*="st-key-unassign_btn_"] button p {color:#9B3A33 !important;}
[class*="st-key-unassign_btn_"] button:hover {background:#FBF1F0 !important;}
/* outcome */
.qa-p-text {font-size:0.95rem; color:#1B2433;}
.qa-p-hr {height:1px; background:#EEF1F5; margin:0.6rem 0;}
.qa-p-note {background:#F8F9FB; border:1px solid #E3E8EF; border-radius:6px; padding:0.5rem 0.7rem;
  font-size:0.85rem; color:#4A5A70; margin-top:0.5rem;}
.qa-p-f {border:1px solid #E3E8EF; border-radius:8px; padding:0.7rem 0.8rem; margin-top:0.5rem;}
.qa-p-f .t {display:flex; justify-content:space-between; align-items:center; gap:8px;}
.qa-p-f .tag {font-size:0.8rem; font-weight:600; border-radius:4px; padding:2px 8px; white-space:nowrap;}
.qa-p-f .flags {display:flex; gap:6px;}
.qa-p-f .flag {font-size:0.75rem; font-weight:600; border-radius:999px; padding:1px 8px; white-space:nowrap; margin-right:4px;}
.qa-p-f .d {font-size:0.92rem; color:#1B2433; margin-top:0.45rem; line-height:1.4;}
.qa-p-f .m {font-size:0.8rem; color:#6B7787; margin-top:0.35rem; line-height:1.5;}
/* activity */
[class*="st-key-hist_row_"] {align-items:baseline; border-top:1px solid #EEF1F5; padding-top:0.9rem; margin-top:0.35rem;}
[class*="st-key-hist_btn_"] button {padding:0; min-height:0; color:#1F3A5F;}
[class*="st-key-hist_btn_"] button p {font-size:0.85rem !important; font-weight:600;}
.qa-p-h {font-size:1rem; font-weight:650; color:#1B2433;}
.qa-tl {list-style:none; margin:0.2rem 0 0 0 !important; padding:0 !important;}
.qa-tl li {margin:0 !important;}
.qa-tl li {display:grid; grid-template-columns:16px 1fr; column-gap:10px; position:relative; padding:0 0 0.7rem 0;}
.qa-tl li:before {content:""; position:absolute; left:4px; top:14px; bottom:-1px; width:1px; background:#DDE3EA;}
.qa-tl li:last-child {padding-bottom:0;}
.qa-tl li:last-child:before {display:none;}
.qa-tl .d {width:9px; height:9px; border-radius:50%; background:#fff; border:1.5px solid #9AA5B4;
  margin-top:5px; position:relative; z-index:1; box-sizing:border-box;}
.qa-tl li.now .d {background:#1F3A5F; border-color:#1F3A5F;}
.qa-tl .what {font-size:0.9rem; color:#1B2433;}
.qa-tl li.now .what {font-weight:600;}
.qa-tl .sub {font-size:0.78rem; color:#6B7787; margin-top:1px;}
</style>"""


def _esc(v) -> str:
    return html.escape("" if v is None else str(v))


def _date(iso: str | None) -> str:
    """'01 Dec 2026' from an ISO date or time stamp."""
    return datetime.fromisoformat(iso[:10]).strftime("%d %b %Y") if iso else ""


def _when(iso: str | None) -> str:
    """'02 Dec, 08:30' from an ISO time stamp; the date alone when there is no time."""
    if not iso:
        return ""
    if len(iso) <= 10:
        return _date(iso)
    return datetime.fromisoformat(iso).strftime("%d %b, %H:%M")


def _badge(status: str) -> str:
    bg, fg = ui.STATUS_STYLE[status]
    return (f"<span class='qa-p-badge' style='background:{bg};color:{fg}'><span class='dot'></span>"
            f"{_esc(_status_label(status))}</span>")


def _next_action(case: dict) -> str:
    """What has to happen next for this case, in a few words."""
    who = case["assigned_reviewer"]
    n_open = sum(f["owner_status"] == "open" for f in case["findings"])
    return {
        "pending": "Assign a reviewer",
        "assigned": f"Waiting for {who} to open it",
        "in_review": f"{who} is doing the blind review",
        "revealed": f"Waiting for {who} to submit",
        "done": "None, no issue found",
        "forwarded": (f"Waiting for the finding owner{'' if n_open == 1 else 's'} · {n_open} open"
                      if n_open else "Waiting for the owners"),
        "closed": "None, all findings resolved",
    }[case["status"]]


def _initials(name: str | None) -> str:
    """'BG' for 'Dr. Behnia Ghadiani' (title left out)."""
    parts = [p for p in (name or "").replace(".", " ").split() if p.lower() not in ("dr", "dra", "prof")]
    return "".join(p[0] for p in parts[:2]).upper()


def _summary_html(case: dict) -> str:
    """Case ID and status; the examination as title; signed date and modality; score, rank and how
    long it has been assigned; the next action. The reviewer is shown in the section below."""
    sel = case["selection"]
    assigned_for = (ui.days_text(_days_since(case["timestamps"]["assigned_at"])).capitalize()
                    if case["status"] in IN_PROGRESS else None)

    def stat(label, value):
        cls = "v" if value not in (None, "") else "v none"
        return f"<div><div class='l'>{label}</div><div class='{cls}'>{_esc(value) if value not in (None, '') else '–'}</div></div>"

    return (f"<div class='qa-p-top'><span class='qa-p-cid'>{_esc(case['case_id'])}</span>{_badge(case['status'])}</div>"
            f"<div class='qa-p-exam'>{_esc(_exam_name(case['exam_type']))}</div>"
            f"<div class='qa-p-sub'>Exam {_esc(_date(case['exam_date']))} · {_esc(_modality_of(case))}</div>"
            "<div class='qa-p-stats' title='Review priority: Highest = top 1% of reports by risk of a later addendum, High = top 1-5%, Medium = top 5-10%, Random check = drawn at random as the unbiased control. Addendum risk: calibrated chance of a later addendum compared with the average report, not a risk of error.'>"
            + stat("Review priority", _priority(case))
            + stat("Addendum risk", _risk_text(case))
            + stat("Assigned for", assigned_for)
            + "</div>"
            f"<div class='qa-p-na'><div class='l'>Next action</div><div class='v'>{_esc(_next_action(case))}</div></div>")


def _who_html(name: str, sub: str) -> str:
    """Reviewer card: initials, name and one line under it."""
    return (f"<div class='qa-p-who'><span class='av'>{_esc(_initials(name))}</span>"
            f"<div><div class='nm'>{_esc(name)}</div><div class='s'>{_esc(sub)}</div></div></div>")


def _outcome_html(case: dict) -> str:
    """For cases past the blind verdict: who reviewed it, then the verdict, the outcome or each finding."""
    bv = case["blind_verdict"]
    verdict = store.BLIND_OPTIONS[bv["option"]] if bv else "–"
    who = case["assigned_reviewer"]
    if case["status"] == "revealed":
        return ("<div class='qa-p-sec'>Reviewer</div>"
                + _who_html(who, "Blind verdict saved · deciding")
                + f"<div class='qa-p-lbl' style='margin-top:0.7rem'>Blind verdict</div>"
                f"<div class='qa-p-text'>{_esc(verdict)}</div>"
                "<div class='qa-p-note'>The reviewer can no longer be changed.</div>")
    took = _minutes(case["timestamps"]["opened_at"], case["timestamps"]["submitted_at"])
    head = "<div style='height:0.35rem'></div>" + _who_html(who, f"Reviewer · reviewed in {took}")
    if case["status"] == "done":
        return (head + "<div class='qa-p-sec'>Outcome</div>"
                "<div class='qa-p-text' style='font-weight:600;color:#3D6249'>No issue found</div>"
                f"<div class='qa-p-sub'>Blind verdict: {_esc(verdict)}</div>")
    n = len(case["findings"])
    out = [head, f"<div class='qa-p-sec'>Outcome<small>{n} finding{'' if n == 1 else 's'}</small></div>"]
    for f in case["findings"]:
        bg, fg = ui.TYPE_COLORS.get(f["lane"], ("#EEF1F5", "#4A5568"))
        flags = []
        if f["urgent"]:
            flags.append("<span class='flag' style='background:#FBEAEA;color:#9B3A33'>Urgent</span>")
        if f["learning_case"]:
            flags.append("<span class='flag' style='background:#E5EBF3;color:#3E5878'>Learning case</span>")
        if f["owner_status"] == "resolved":
            state = "<span class='flag' style='background:#E2ECE5;color:#3D6249'>Resolved</span>"
            took_f = _days_between(case["timestamps"]["submitted_at"], f["resolved_at"])
            meta = f"{_esc(f['owner_decision'])} · in {_esc(took_f)} · Owner: {_esc(LANE_OWNERS[f['lane']])}"
        else:
            state = "<span class='flag' style='background:#F1EADC;color:#7A5B2E'>Open</span>"
            waiting = ui.days_text(_days_since(case["timestamps"]["submitted_at"]))
            since = "since today" if waiting == "today" else f"waiting {waiting}"
            meta = f"{_esc(since)} · Owner: {_esc(LANE_OWNERS[f['lane']])}"
        out.append(f"<div class='qa-p-f'><div class='t'><span class='tag' style='background:{bg};color:{fg}'>"
                   f"{_esc(store.LANES[f['lane']])}</span>{state}</div>"
                   f"<div class='d'>{_esc(f['what_where'])}</div>"
                   f"<div class='m'>{_esc(f['finding_id'])}{' · ' if flags else ''}{''.join(flags)}<br>{meta}</div></div>")
    return "".join(out)


def _days_between(start: str | None, end: str | None) -> str:
    if not (start and end):
        return "–"
    days = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 86400
    return "less than a day" if days < 1 else ui.days_text(days)


def _timeline_html(rows: list[dict]) -> str:
    """Every event, most recent first."""
    items = []
    for i, r in enumerate(reversed(rows)):
        sub = " · ".join(x for x in (r["When"], r["By"]) if x)
        items.append(f"<li class='{'now' if i == 0 else ''}'><span class='d'></span><div>"
                     f"<div class='what'>{_esc(r['What'])}</div><div class='sub'>{_esc(sub)}</div></div></li>")
    return "<ul class='qa-tl'>" + "".join(items) + "</ul>"


def _history_key(case_id: str) -> str:
    return f"show_history_{case_id}"


def _history_view(case: dict) -> None:
    """The card turned into the full history of the case; the X turns it back."""
    rows = _history_rows(case)
    with st.container(horizontal=True, vertical_alignment="center", key=f"hist_head_{case['case_id']}"):
        st.html("<div class='qa-p-exam' style='margin:0'>Case history</div>")
        st.space("stretch")
        if st.button("✕", type="tertiary", key=f"hist_close_{case['case_id']}", help="Back to the case"):
            st.session_state[_history_key(case["case_id"])] = False
            st.rerun()
    st.html(f"<div class='qa-p-top'><span class='qa-p-cid'>{_esc(case['case_id'])}</span>{_badge(case['status'])}</div>"
            f"<div class='qa-p-text' style='margin-top:4px'>{_esc(_exam_name(case['exam_type']))}</div>"
            f"<div class='qa-p-sub'>{len(rows)} event{'' if len(rows) == 1 else 's'} · newest first</div>"
            "<div class='qa-p-hr'></div>" + _timeline_html(rows))


SHOWN_EVENTS = 2


def _history_footer(case: dict) -> None:
    """'Activity': the two latest events, and a link to the full history."""
    rows = _history_rows(case)
    with st.container(horizontal=True, key=f"hist_row_{case['case_id']}"):
        st.html("<div class='qa-p-h'>Activity</div>")
        st.space("stretch")
        n = len(rows)
        if n > SHOWN_EVENTS and st.button(f"View full history ({n})", type="tertiary",
                                          key=f"hist_btn_{case['case_id']}"):
            st.session_state[_history_key(case["case_id"])] = True
            st.rerun()
    st.html(_timeline_html(rows[-SHOWN_EVENTS:]))


def _picker_key(case: dict) -> str:
    # a new key after every action on the case, so nothing is chosen again afterwards
    return f"pick_{case['case_id']}_{len(case['history'])}"


def _change_dropdown(cases: list[dict], reviewers: list[str], case: dict) -> str | None:
    """'Change reviewer': a dropdown with the other reviewers and their open reviews."""
    key = _picker_key(case)
    chosen = (st.session_state.get(key) or {}).get("selected")
    shown = chosen if chosen and chosen != case["assigned_reviewer"] else "Change reviewer"
    with st.popover(shown, width="stretch", key=f"pick_pop_{case['case_id']}"):
        return reviewer_picker(reviewer_workload(cases, reviewers), key=key,
                               exclude=case["assigned_reviewer"], close=True)


def _assign_controls(cases: list[dict], reviewers: list[str], case: dict) -> None:
    """Pending: the reviewers with their open reviews, then Assign reviewer (full width).
    Assigned / in review: the current reviewer; Change reviewer and Unassign on one line;
    once another reviewer is chosen, 'Reassign to X'."""
    case_id, status, current = case["case_id"], case["status"], case["assigned_reviewer"]

    if status == "pending":
        st.html("<div class='qa-p-sec'>Assign a reviewer<small>open reviews now</small></div>")
        chosen = reviewer_picker(reviewer_workload(cases, reviewers), key=_picker_key(case))
        label = f"Assign to {chosen}" if chosen else "Assign reviewer"
        if st.button(label, type="primary", disabled=not chosen, width="stretch", key=f"assign_btn_{case_id}"):
            _run(wf.assign_case, case_id, chosen, done_msg=f"{case_id} assigned to {chosen}")
        return

    opened = case["timestamps"]["opened_at"]
    since = ui.days_text(_days_since(case["timestamps"]["assigned_at"]))
    sub = f"Assigned {since} · " + ("blind review in progress" if opened else "not opened yet")
    st.html("<div class='qa-p-sec'>Reviewer</div>" + _who_html(current, sub))
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"assign_row_{case_id}"):
        chosen = _change_dropdown(cases, reviewers, case)
        if st.button("Unassign", key=f"unassign_btn_{case_id}"):
            _run(wf.unassign_case, case_id, done_msg=f"{case_id} back to the queue")
    if chosen and st.button(f"Reassign to {chosen}", type="primary", width="stretch", key=f"assign_btn_{case_id}"):
        _run(wf.assign_case, case_id, chosen, done_msg=f"{case_id} reassigned to {chosen}")


def selected_case(cases: list[dict], case_id: str | None, reviewers: list[str], n_rows: int = 0) -> None:
    """Card next to the case list (C1, D): case ID and status, the examination, the key facts and
    the next action; then what the case needs now (assignment while still possible, otherwise the
    verdict or the outcome); then the latest event, with the full history in a separate window."""
    st.html(CARD_CSS)
    if case_id is None:
        st.html("<div class='qa-empty'>Select a report in the queue<br>to assign it or see its details.</div>")
        return
    case = next(c for c in cases if c["case_id"] == case_id)

    # the card ends on the same line as the list, but never gets too short for its content
    height = max(CARD_OFFSET + HEADER_HEIGHT + ROW_HEIGHT * min(max(n_rows, 1), VISIBLE_ROWS) + 2, CARD_MIN_HEIGHT)
    st.html(f"<style>.st-key-selected_case {{height:{height}px !important; min-height:{height}px !important;}}</style>")
    with st.container(border=True, key="selected_case"):
        if st.session_state.get(_history_key(case_id)):
            _history_view(case)
            return
        st.html(_summary_html(case))
        if case["status"] in ASSIGNABLE:
            _assign_controls(cases, reviewers, case)
        else:
            st.html(_outcome_html(case))
        _card_footer(case)


ACTION_LABELS = {
    "assign": "Assigned", "reassign": "Reassigned", "unassign": "Unassigned",
    "open": "Opened", "save_blind_verdict": "Blind verdict saved",
    "submit": "Submitted", "close": "Closed",
}


def _event_label(h: dict, case: dict) -> str:
    """'Assigned to Dr. X', 'Submitted · 1 finding forwarded', ... for one history entry."""
    action = h["action"]
    if action in ("assign", "reassign"):
        who = h.get("reviewer")
        if who is None and case["assigned_reviewer"]:
            # older lines have no reviewer: the last assignment is the current reviewer
            last = [x for x in case["history"] if x["action"] in ("assign", "reassign", "unassign")][-1]
            who = case["assigned_reviewer"] if last is h else None
        return f"{ACTION_LABELS[action]} to {who}" if who else ACTION_LABELS[action]
    if action == "submit":
        n = len(case["findings"])
        return ("Submitted · no issue" if h["to"] == "done"
                else f"Submitted · {n} finding{'' if n == 1 else 's'} forwarded")
    return ACTION_LABELS.get(action, action)


def _minutes(start: str | None, end: str | None) -> str:
    if not (start and end):
        return "–"
    delta = datetime.fromisoformat(end) - datetime.fromisoformat(start)
    return f"{delta.total_seconds() / 60:.0f} min"


def _history_rows(case: dict) -> list[dict]:
    """Recorded history and finding events of one case, oldest first (audit trail)."""
    rows = [
        {"When": _when(h["at"]), "What": _event_label(h, case),
         "By": "QA manager" if h["by"] == "qa_manager" else h["by"],
         "Status": f"{_status_label(h['from'])} → {_status_label(h['to'])}", "_at": h["at"]}
        for h in case["history"]
    ]
    rows += [
        {"When": _when(f["resolved_at"]), "_at": f["resolved_at"],
         "What": f"{f['finding_id']} resolved: {f['owner_decision']}",
         "By": LANE_OWNERS[f["lane"]], "Status": ""}
        for f in case["findings"] if f["resolved_at"]
    ]
    rows += [
        {"When": _when(f["contact"]["at"]), "_at": f["contact"]["at"],
         "What": f"{f['finding_id']} urgent contact documented: {store.CONTACT_METHODS[f['contact']['method']]}",
         "By": f["contact"]["by"], "Status": ""}
        for f in case["findings"] if f.get("contact")
    ]
    rows.sort(key=lambda r: (r["_at"], r["What"] == "Closed"))   # a finding is resolved before its case closes
    # where the case starts: the exam (date only; charttime in MIMIC mode)
    rows.insert(0, {"When": _date(case["exam_date"]), "What": "Exam performed", "By": "",
                    "Status": "", "origin": True, "_at": case["exam_date"]})
    return rows


# --- Page -----------------------------------------------------------------------

def _queue_view(cases: list[dict], reviewers: list[str]) -> None:
    """Screen 1: three sections right under the header (Report queue, Findings, Quality indicators);
    each shows only its own content."""
    tab_cases, tab_lanes, tab_quality = st.tabs(["Report queue", "Findings", "Quality indicators"])
    with tab_cases:
        headline(cases)
        picked = (st.session_state.get("review_cases_table") or {}).get("selected")
        # nothing selected: the list uses the full width; a click opens the case card on the right
        list_col, case_col = (st.columns([2.65, 1], gap="medium") if picked else (st.container(), None))
        with list_col:
            scope = queue_header(cases)
            shown = cases if scope == ALL_REPORTS else [c for c in cases if c["status"] not in SUBMITTED]
            filtered = queue_filters(shown)
            case_id = queue_table(filtered, scope)
        if case_col is not None:
            with case_col:
                selected_case(cases, case_id, reviewers, n_rows=len(filtered))
    with tab_lanes:
        lanes(cases)
    with tab_quality:
        indicators(cases)
   

# --- Priority and modality (display only) ---------------------------------------

def _priority(case: dict) -> str | None:
    """'Highest' (top 1 %), 'High' (1-5 %), 'Medium' (5-10 %) for queue cases; 'Random check' for the random share."""
    sel = case.get("selection") or {}
    if sel.get("source") == "random":
        return "Random check"
    top = sel.get("top_percent")
    if top is None:
        return None
    return "Highest" if top <= 1 else "High" if top <= 5 else "Medium"   # no "Low": the whole queue is the top 10 %


def _risk_text(case: dict) -> str | None:
    """Calibrated risk of a later addendum compared with the average report, e.g. '12× average'."""
    rva = (case.get("selection") or {}).get("risk_vs_average")
    if rva is None:
        return None
    if rva < 1:
        return "below average"
    return f"{rva:.1f}× average" if rva < 10 else f"{rva:.0f}× average"


def _modality_of(case: dict) -> str:
    """Modality from the case context (MIMIC); guessed from the exam name for synthetic cases."""
    return (case.get("context") or {}).get("modality") or _modality(case.get("exam_type") or "")

# One shade of navy per review priority: darker = higher (no red/green, so it is not read as clinical urgency)
PRIORITY_STYLE = {
    "Highest": ("#1F3A5F", "#FFFFFF"),
    "High": ("#C9D6EA", "#1F3A5F"),
    "Medium": ("#E8EEF6", "#3E5878"),
    "Random check": ("#F1F2F4", "#6B7280"),
}

# --- Quality indicators: two views of three cards (B8, section 3) --------------

REVIEW_SHARE = 0.10   # set by the department (B10); the demo queue is the top 10 %
OVERDUE_DAYS = 7      # open reviews older than this count as overdue; set by the department
MIN_BASE = 10        # rates resting on fewer cases are not shown (same rule as the <10 counts)
ANNOUNCE_FLAGS = {"addendum_announced", "comparison_pending", "prior_retrieval", "birads_0"}

def _small(n: int) -> str:
    """Counts taken from the MIMIC cases: 1 to 9 are shown as '<10' (data use rule)."""
    return "<10" if 0 < n < 10 else str(n)


def _pct(part: int, whole: int) -> str:
    """Share as a percentage; 'too few' when it rests on fewer than MIN_BASE cases, '–' when there are none."""
    if whole < MIN_BASE:
        return "too few" if whole else "–"
    return f"{part / whole:.0%}"


def _source(case: dict) -> str | None:
    return (case.get("selection") or {}).get("source")


def _share(part: int, whole: int) -> float | None:
    """part / whole, or None when it rests on fewer than MIN_BASE cases (same rule as the <10 counts)."""
    return part / whole if whole >= MIN_BASE else None


def _route_split(pairs: list[tuple[str | None, bool]]) -> str:
    """'Queue 60% · random check 40%' from (route, hit) pairs (B8: split by route). A route resting on
    fewer than MIN_BASE cases is left out, so the line never shows 'too few'; empty when no route qualifies."""
    parts = []
    for route, name in (("queue", "Queue"), ("random", "random check")):
        hits = [hit for r, hit in pairs if r == route]
        if len(hits) >= MIN_BASE:
            parts.append(f"{name} {sum(hits) / len(hits):.0%}")
    return " · ".join(parts)


def _ind_review_share(cases: list[dict]) -> dict:
    queue = [c for c in cases if _source(c) == "queue"]
    expected = round(sum(c["selection"].get("score") or 0 for c in queue))
    # expected vs recorded (thesis, section 7.2): if clearly fewer addenda are recorded than expected,
    # the queue no longer performs as in the evaluation. All counts follow the <10 rule.
    known = [c for c in queue if "addendum" in (c.get("ground_truth") or {})]
    recorded = sum(bool(c["ground_truth"]["addendum"]) for c in known)
    detail = (f"About {_small(expected)} addenda expected among {_small(len(queue))} queue reports"
              + (f", {_small(recorded)} recorded so far" if known else "") if queue else "No queue reports yet")
    return {"label": "Review share", "kind": "ring", "share": REVIEW_SHARE, "value": f"{REVIEW_SHARE:.0%}",
            "headline": f"1 in {round(1 / REVIEW_SHARE)} signed reports gets a second look", "detail": detail}


def _ind_completion(cases: list[dict]) -> dict:
    assigned = [c for c in cases if c["status"] in IN_PROGRESS | SUBMITTED]
    done = [c for c in assigned if c["status"] in SUBMITTED]
    overdue = sum(1 for c in assigned if c["status"] in IN_PROGRESS
                  and (_days_since(c["timestamps"]["assigned_at"]) or 0) > OVERDUE_DAYS)
    share = _share(len(done), len(assigned))
    headline = (f"{share:.0%} of assigned reviews are completed" if share is not None
                else f"Shown once at least {MIN_BASE} reviews have been assigned")
    split = _route_split([(_source(c), c["status"] in SUBMITTED) for c in assigned])
    detail = f"Median time per review: {_median_review_time(done)}" + (f" · {split}" if split else "")
    return {"label": "Completion rate", "kind": "ring", "share": share,
            "value": f"{share:.0%}" if share is not None else "–", "headline": headline, "detail": detail,
            "flag": f"{_small(overdue)} assigned more than {OVERDUE_DAYS} days ago" if overdue else None}


def _ind_addendum(cases: list[dict]) -> dict:
    sent = [(c, f) for c in cases if c["status"] in SUBMITTED for f in c["findings"]
            if f["lane"] in store.ADDENDUM_LANES]  # only finding types that can lead to an addendum
    decided = [(c, f) for c, f in sent if f["owner_status"] == "resolved"]
    written = sum(f["owner_decision"] == store.ADDENDUM_WRITTEN for _, f in decided)
    share = _share(written, len(decided))
    headline = (f"{share:.0%} of decided findings led to an addendum" if share is not None
                else f"Shown once at least {MIN_BASE} findings have been decided")
    split = _route_split([(_source(c), f["owner_decision"] == store.ADDENDUM_WRITTEN) for c, f in decided])
    detail = (f"{_small(len(sent) - len(decided))} still with the owner" + (f" · {split}" if split else "")
              if sent else "No findings forwarded yet")
    return {"label": "Findings that led to an addendum", "kind": "ring", "share": share,
            "value": f"{share:.0%}" if share is not None else "–", "headline": headline, "detail": detail}


def _ind_findings_rate(cases: list[dict]) -> dict:
    def rate(route: str, discrepancy_only: bool = False) -> tuple[int, int]:
        done = [c for c in cases if c["status"] in SUBMITTED and _source(c) == route]
        hit = sum(any(not discrepancy_only or f["lane"] == "report_discrepancy" for f in c["findings"])
                  for c in done)
        return hit, len(done)

    q, r = rate("queue"), rate("random")
    qs, rs = _share(*q), _share(*r)
    if qs is not None and rs is not None:
        headline = f"The queue finds a problem in {qs:.0%} of reviews, the random check in {rs:.0%}"
    else:
        headline = f"Shown once each route has at least {MIN_BASE} completed reviews"
    qd, rd = rate("queue", True), rate("random", True)
    return {"label": "Findings rate, queue vs random check", "kind": "compare",
            "bars": [("Queue", qs), ("Random check", rs)], "headline": headline,
            "detail": (f"Report discrepancies only: queue {_pct(*qd)} · random check {_pct(*rd)}"
                       if _share(*qd) is not None and _share(*rd) is not None else "")}


def _ind_announcements(cases: list[dict]) -> dict:
    flagged = [c for c in cases if ANNOUNCE_FLAGS & set(c.get("rule_flags") or [])]
    closed = sum(bool((c.get("ground_truth") or {}).get("addendum")) for c in flagged)
    open_n = len(flagged) - closed
    # no total on screen, so a hidden count cannot be derived by subtraction
    shown = _small(open_n)
    if not flagged:
        headline = "No report announces an addendum or waits for a prior study"
    elif shown == "<10":
        headline = "Fewer than 10 reports announce an addendum or wait for a prior study that has not arrived"
    else:
        headline = f"{shown} reports announce an addendum or wait for a prior study that has not arrived"
    return {"label": "Open announcements", "kind": "count", "value": shown, "unit": "reports", "headline": headline,
            "detail": f"{_small(closed)} already closed" if flagged else ""}


def _ind_completeness(cases: list[dict]) -> dict:
    """B8 indicator 10 / B6 section 4: coverage (variables with a value in almost every report) and
    'confirmed in reviews' (share of checked LLM and flag values the reviewer left unchanged). The
    confirmations come only from clicks in the report data panel on screen 3, never from simulated data."""
    variables = list(store.REPORT_DATA_VARIABLES)
    with_data = [c for c in cases if c.get("report_data")]
    if not with_data:
        return {"label": "Data completeness", "kind": "segments", "filled": 0, "total": len(variables),
                "value": "–", "headline": "Available once the LLM step has filled in the report data", "detail": ""}

    def coverage(v: str) -> float:
        has = sum((c["report_data"].get(v) or {}).get("source") not in (None, "not_recorded") for c in with_data)
        return has / len(with_data)
    covered = sum(coverage(v) >= COVERAGE_MIN for v in variables)
    checks = [e["reviewer_action"]["action"] for c in with_data for e in c["report_data"].values()
              if e.get("reviewer_action")]
    detail = (f"LLM values confirmed in reviews: {_pct(checks.count('correct'), len(checks))} "
              f"({_small(len(checks))} checked)" if checks else "LLM values not checked in any review yet")
    return {"label": "Data completeness", "kind": "segments", "filled": covered, "total": len(variables),
            "value": f"{covered} of {len(variables)}",
            "headline": f"{covered} of {len(variables)} report variables are filled in at least "
                        f"{COVERAGE_MIN:.0%} of reports", "detail": detail}


def indicators(cases: list[dict]) -> None:
    """Quality indicators tab: two sections, each answering one question, with one visual per indicator
    and a plain sentence that says what it means. The patient groups follow in a collapsed section."""
    ui.indicator_section("Review program", "Are the reviews getting done, and do they lead to addenda?", "check",
                         [_ind_review_share(cases), _ind_completion(cases), _ind_addendum(cases)])
    ui.indicator_section("Model and data", "Does the queue pick the right reports, and is the data complete?", "bars",
                         [_ind_findings_rate(cases), _ind_announcements(cases), _ind_completeness(cases)])
    with st.expander("By patient group"):
        patient_groups(cases)
    st.caption("Targets and thresholds are set by the department. Figures are for the department as a whole, "
               f"never per radiologist. Shares are shown once they rest on at least {MIN_BASE} cases")


    # --- Display helpers: exam names and time per review --------------------------

ACRONYMS = {"CT", "CTA", "MR", "MRI", "MRA", "US", "PA", "AP", "PET", "KUB", "IVP", "ERCP"}


def _exam_name(name: str | None) -> str | None:
    """'BREAST CORE BIOPSY UNDER US RIGHT' -> 'Breast core biopsy under US right' (display only;
    names that are not all capitals stay as they are)."""
    if not name or not name.isupper():
        return name
    words = [w.upper() if w.strip("(),/").upper() in ACRONYMS else w for w in name.lower().split(" ")]
    text = " ".join(words)
    return text[:1].upper() + text[1:]


def _median_review_time(done: list[dict]) -> str:
    """Median minutes from opening a case to submitting it (B8 indicator 4)."""
    times = sorted(t for c in done
                   if (t := _elapsed_minutes(c["timestamps"]["opened_at"], c["timestamps"]["submitted_at"])) is not None)
    return ui.duration_text(times[len(times) // 2]) if times else "–"

# --- Full case view ("Open case" in the side card) ------------------------------

OPEN_KEY = "open_case_id"


def _open_case(case_id: str) -> None:
    st.session_state[OPEN_KEY] = case_id


def _close_case() -> None:
    st.session_state[OPEN_KEY] = None


def _card_footer(case: dict) -> None:
    """Latest activity in the side card, then the button to the full case view."""
    _history_footer(case)
    st.button("Open case ›", key=f"open_btn_{case['case_id']}", on_click=_open_case,
              args=(case["case_id"],), width="stretch")


def _review_facts(case: dict) -> list[tuple[str, str]]:
    """What the reviewer recorded, as label / value rows."""
    bv, cc, cr = case.get("blind_verdict"), case.get("clinical_check"), case.get("change_reason")
    tm = case["timestamps"]
    verdict = "–"
    if bv:
        verdict = store.BLIND_OPTIONS[bv["option"]] + (f" — {bv['what_where']}" if bv.get("what_where") else "")
    changed = {True: "Yes", False: "No"}.get(case.get("outcome_changed"), "–")
    if cr:
        changed += f" · prompted by: {(cr.get('prompted_by') or '').replace('_', ' ')}"
        changed += f" · {cr['text']}" if cr.get("text") else ""
    check = "–"
    if cc:
        check = cc["answer"].capitalize() + (f" — {cc['comment']}" if cc.get("comment") else "")
    return [("Reviewer", case["assigned_reviewer"] or "Unassigned"),
            ("Blind verdict", verdict),
            ("Outcome changed after reveal", changed),
            ("Time per review", _minutes(tm["opened_at"], tm["submitted_at"])),
            ("Clinical check", check)]


def case_page(cases: list[dict], case_id: str) -> None:
    """One case in full for the QA manager: summary, what the reviewer recorded, findings and history.
    No report text: the QA manager follows the process, the report is read on the reviewer's screen."""
    st.button("← Back to the queue", on_click=_close_case, key="case_back")
    case = next((c for c in cases if c["case_id"] == case_id), None)
    if case is None:
        st.info("This case is no longer in the demo data")
        return
    st.html(CARD_CSS)
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        with st.container(border=True):
            st.html(_summary_html(case))
        ui.section("Review", "What the reviewer recorded")
        ui.facts(_review_facts(case))
        ui.section("Checklist reactions")
        reacted = [p for p in case["checklist"] if p.get("reaction")]
        if reacted:
            ui.table([{"Item": store.CHECKLIST_ITEMS.get(p["item"], p["item"]),
                       "Reaction": p["reaction"].capitalize(), "Comment": p.get("comment") or ""}
                      for p in reacted])
        else:
            st.caption("No checklist reactions recorded yet")
    with right:
        if case["status"] not in ASSIGNABLE:
            with st.container(border=True):
                st.html(_outcome_html(case))
        ui.section("Case history", "Newest first")
        st.html(_timeline_html(_history_rows(case)))


def render(cases: list[dict], reviewers: list[str]) -> None:
    """Screen 1: the queue view, or one case in full after 'Open case'."""
    if st.session_state.get(OPEN_KEY):
        case_page(cases, st.session_state[OPEN_KEY])
    else:
        _queue_view(cases, reviewers)

# --- By patient group (B10: indicators by patient class; thesis 6.5) ------------

GROUP_FIELDS = [("age_group", "Age group"), ("sex", "Sex"), ("care_setting", "Care setting")]


def _group_of(case: dict, field: str) -> str:
    return (case.get("context") or {}).get(field) or "Not recorded"


def _derivable(small: list[int], dash: list[int]) -> bool:
    """True if a reader who knows the column total could work out the counts shown as '<10'.
    The reader is assumed to know that '<10' means 1 to 9 and that '–' means at least 10."""
    k, m, total = len(small), len(dash), sum(small) + sum(dash)
    if k == 0:
        return False
    if m == 0:
        return k == 1 or total in (k, 9 * k)
    return total == 10 * m + k


def _suppress(counts: dict[str, int]) -> dict[str, str]:
    """Counts as text: 1 to 9 become '<10'. While the hidden counts could still be worked out from the
    column total, the next smallest count is hidden too ('–')."""
    shown = {g: _small(n) for g, n in counts.items()}
    small = [n for n in counts.values() if 0 < n < 10]
    dash: list[int] = []
    others = sorted((n, g) for g, n in counts.items() if n >= 10)
    while _derivable(small, dash) and others:
        n, g = others.pop(0)
        shown[g] = "–"
        dash.append(n)
    return shown


def patient_groups(cases: list[dict]) -> None:
    """Queue reports and completed reviews per patient group; no rates until groups are large enough."""
    ui.section("By patient group", "Reports in the queue and completed reviews per group. "
               "Counts from 1 to 9 are shown as <10; '–' is hidden so a small count cannot be worked out")
    queue = [c for c in cases if _source(c) == "queue"]
    done = [c for c in cases if c["status"] in SUBMITTED]
    for col, (field, label) in zip(st.columns(len(GROUP_FIELDS), gap="medium"), GROUP_FIELDS):
        groups = sorted({_group_of(c, field) for c in cases})
        in_queue = _suppress({g: sum(_group_of(c, field) == g for c in queue) for g in groups})
        reviewed = _suppress({g: sum(_group_of(c, field) == g for c in done) for g in groups})
        with col:
            ui.table([{label: g, "In queue": in_queue[g], "Reviews done": reviewed[g]} for g in groups])
    st.caption("Rates per group are not shown in this demo: in groups this small, a rate could reveal a count "
               "below 10. A department would follow the share of each group's reports with a later addendum "
               "that were reviewed, once its groups are large enough")