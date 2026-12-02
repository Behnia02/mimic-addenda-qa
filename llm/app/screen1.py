"""Screen 1 - QA manager: dashboard, lanes, queue and assignment (C1, C2).

Built from C1 (screens, states, transitions), B2 (lanes and owners),
B3 (flags, recorded fields) and concept section 5 (KPI groups).
Findings are resolved by the lane owners on screen 4 (A3: all use cases built).
Not yet included (blocked): planning / coverage / model-health KPIs (B8 and
final model results), capacity slider (D3), display of queue vs random share (C1, E).
"""
import html
from datetime import datetime, timezone

import streamlit as st

from core import cases as store
from core import workflow as wf
from core.demo_config import REVIEWERS

try:
    import ui                      # when run by streamlit (app/ is on the path)
    from case_table import case_table, reviewer_picker
except ImportError:                # when imported as app.screen1 (tests)
    from app import ui
    from app.case_table import case_table, reviewer_picker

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
    # Fixed key: the label changes ("All" -> "Pending"), and without a key Streamlit would treat
    # the popover as a new element on that first change and could lose the first click.
    with st.popover(_summary(chosen, options, fmt), width="stretch", key=f"{key}__popover"):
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

    rows = _case_rows(filtered)
    return case_table(rows, ui.STATUS_STYLE, key="review_cases_table")


def _case_rows(cases: list[dict]) -> list[dict]:
    """One row per case for the case table, highest priority (lowest rank) first.
    Score and rank stay visible only to the QA manager (screen 1)."""
    return [
        {
            "case": c["case_id"],
            "exam": c["exam_type"],
            "date": c["exam_date"],
            "status": _status_label(c["status"]),
            "status_key": c["status"],
            "status_order": store.STATUSES.index(c["status"]),
            "reviewer": c["assigned_reviewer"],
            "score": c["selection"]["score"],
            "rank": c["selection"]["rank_position"],
            "assigned_for": (ui.days_text(_days_since(c["timestamps"]["assigned_at"]))
                             if c["status"] in IN_PROGRESS else None),
            "assigned_days": (_days_since(c["timestamps"]["assigned_at"])
                              if c["status"] in IN_PROGRESS else None),
        }
        for c in sorted(cases, key=lambda c: c["selection"]["rank_position"]
                        if c["selection"]["rank_position"] is not None else 10**9)
    ]


CARD_CSS = """<style>
.st-key-selected_case {padding-top:0 !important;}
.qa-strip {background:#EEF2F8; color:#1F3A5F; font-weight:700; font-size:1rem; padding:0.65rem 1.1rem;
  border-bottom:1px solid #E3E8EF; border-radius:9px 9px 0 0;}
[data-testid="stElementContainer"]:has(.qa-strip) {margin:0 -15px 0.3rem -15px; width:auto !important;
  max-width:none !important; align-self:stretch;}
[data-testid="stElementContainer"]:has(.qa-strip) > div {width:100% !important;}
.qa-head {display:flex; align-items:center; gap:14px; flex-wrap:wrap;}
.qa-head .cid {font-size:1.6rem; font-weight:700; color:#1F3A5F; line-height:1.1;}
.qa-head .exam {font-size:1.05rem; color:#1B2433;}
.qa-badge {display:inline-flex; align-items:center; gap:6px; padding:3px 12px 3px 10px; border-radius:999px;
  font-weight:600; font-size:0.9rem;}
.qa-badge .dot {width:7px; height:7px; border-radius:50%; background:currentColor;}
.qa-key {display:flex; gap:2.4rem; flex-wrap:wrap; margin-top:0.85rem;}
.qa-key > div {display:flex; flex-direction:column; gap:2px;}
.qa-key .k {font-size:0.82rem; color:#6B7280;}
.qa-key .v {font-size:1rem; font-weight:650; color:#1B2433;}
.qa-key .v.none {color:#8A93A3; font-style:italic; font-weight:500;}
.qa-meta {font-size:0.88rem; color:#8A93A3; margin:0.55rem 0 1.1rem 0;}
.qa-meta b {color:#4B5563; font-weight:600;}
.st-key-case_cols > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]
  + [data-testid="stColumn"] {border-left:1px solid #E3E8EF; padding-left:1.4rem;}
.qa-sec {font-size:1rem; font-weight:700; color:#1B2433; margin:0.1rem 0 0.6rem 0;}
.qa-sec span {font-weight:500; color:#6B7280;}
.qa-f {padding:0.6rem 0 0.7rem 0;}
.qa-f + .qa-f {border-top:1px solid #EEF1F5;}
.qa-f .t {display:flex; align-items:center; gap:8px; font-weight:650; color:#1B2433;}
.qa-f .ld {width:10px; height:10px; border-radius:3px;}
.qa-f .m {font-size:0.85rem; color:#8A93A3; margin:2px 0 0 18px;}
.qa-f .m .u {color:#B91C1C; font-weight:650;} .qa-f .m .o {color:#B45309; font-weight:650;}
.qa-f .m .r {color:#15803D; font-weight:650;} .qa-f .m .l {color:#1F3A5F; font-weight:650;}
.qa-f .ww {color:#374151; font-size:0.95rem; margin:4px 0 0 18px;}
.qa-noissue {font-size:1rem; color:#15803D; font-weight:650;}
.qa-note {font-size:0.95rem; color:#1B2433;}
.qa-hint {font-size:0.88rem; color:#8A93A3; margin-top:0.2rem;}
.qa-move {font-size:0.95rem; color:#4B5563;} .qa-move b {color:#1B2433;}
.qa-who {display:flex; align-items:center; gap:12px;}
.qa-who .av {width:36px; height:36px; border-radius:50%; background:#DCE7F7; color:#1F3A5F; font-weight:700;
  display:flex; align-items:center; justify-content:center; font-size:0.9rem; flex:none;}
.qa-who .nm {font-weight:650; color:#1B2433;} .qa-who .sub {font-size:0.85rem; color:#6B7280;}
.qa-tl {list-style:none; margin:0; padding:0;}
.qa-tl li {display:grid; grid-template-columns:20px 1fr; column-gap:10px; position:relative; padding:0 0 0.8rem 0;}
.qa-tl li:before {content:""; position:absolute; left:5px; top:15px; bottom:-1px; width:2px; background:#DDE3EB;}
.qa-tl li:last-child:before {display:none;}
.qa-tl .d {width:12px; height:12px; border-radius:50%; background:#F7F9FC; border:2px solid #A9B2BE;
  margin-top:4px; position:relative; z-index:1; box-sizing:border-box;}
.qa-tl li.now .d {background:#1F3A5F; border-color:#1F3A5F; box-shadow:0 0 0 4px #DCE7F7;}
.qa-tl .what {font-size:0.95rem; color:#1B2433;}
.qa-tl li.now .what {font-weight:650;}
.qa-tl li.origin .what {color:#6B7280;}
.qa-tl .sub {font-size:0.82rem; color:#8A93A3; margin-top:1px;}
[class*="st-key-unassign_btn_"] button {color:#B91C1C !important; border-color:#F1C4C4 !important;}
[class*="st-key-who_"] {background:#fff;}
</style>"""


def _esc(v) -> str:
    return html.escape("" if v is None else str(v))


def _badge(status: str) -> str:
    bg, fg = ui.STATUS_STYLE[status]
    return (f"<span class='qa-badge' style='background:{bg};color:{fg}'><span class='dot'></span>"
            f"{_esc(_status_label(status))}</span>")


def _next_action(case: dict) -> str:
    """What has to happen next for this case, in a few words."""
    who = case["assigned_reviewer"]
    open_lanes = sorted({store.LANES[f["lane"]] for f in case["findings"] if f["owner_status"] == "open"})
    return {
        "pending": "Assign a reviewer",
        "assigned": f"Waiting for {who} to open it",
        "in_review": f"{who} is doing the blind review",
        "revealed": f"{who} is deciding after the reveal",
        "done": "None: no issue found",
        "forwarded": ("Owner to act on: " + ", ".join(open_lanes)) if open_lanes else "Waiting for the owners",
        "closed": "None: all findings resolved",
    }[case["status"]]


def _head_html(case: dict) -> str:
    """Three levels: ID, exam and status; reviewer and next action; then a quiet line of details."""
    who = case["assigned_reviewer"]
    sel = case["selection"]
    key = [("Reviewer", f"<span class='v'>{_esc(who)}</span>" if who else "<span class='v none'>Unassigned</span>"),
           ("Next action", f"<span class='v'>{_esc(_next_action(case))}</span>")]
    if case["status"] in IN_PROGRESS:
        key.append(("Assigned for",
                    f"<span class='v'>{_esc(ui.days_text(_days_since(case['timestamps']['assigned_at'])))}</span>"))
    meta = [f"Signed <b>{_esc(case['exam_date'])}</b>", f"Modality <b>{_esc(_modality(case['exam_type']))}</b>"]
    if sel["score"] is not None:
        meta.append(f"Score <b>{sel['score']:.3f}</b>")
    if sel["rank_position"] is not None:
        meta.append(f"Rank <b>{sel['rank_position']}</b>")
    return (f"<div class='qa-head'><span class='cid'>{_esc(case['case_id'])}</span>"
            f"<span class='exam'>{_esc(case['exam_type'])}</span>{_badge(case['status'])}</div>"
            "<div class='qa-key'>" + "".join(f"<div><span class='k'>{k}</span>{v}</div>" for k, v in key) + "</div>"
            "<div class='qa-meta'>" + " &nbsp;·&nbsp; ".join(meta) + "</div>")


def _outcome_html(case: dict) -> str:
    """Left column for cases past the blind verdict: the outcome and each finding."""
    if case["status"] == "revealed":
        return ("<div class='qa-sec'>Review</div><div class='qa-note'>Blind verdict saved and locked. "
                "Assignment is closed while the reviewer decides.</div>")
    if case["status"] == "done":
        return "<div class='qa-sec'>Outcome</div><div class='qa-noissue'>No issue found</div>"
    n = len(case["findings"])
    out = [f"<div class='qa-sec'>Outcome <span>· {n} finding{'' if n == 1 else 's'}</span></div>"]
    for f in case["findings"]:
        _, colour = ui.TYPE_COLORS.get(f["lane"], ("#EEF1F5", "#4A5568"))
        meta = [_esc(f["finding_id"])]
        if f["urgent"]:
            meta.append("<span class='u'>Urgent</span>")
        if f["learning_case"]:
            meta.append("<span class='l'>Learning case</span>")
        meta.append(f"<span class='r'>Resolved: {_esc(f['owner_decision'])}</span>" if f["owner_status"] == "resolved"
                    else "<span class='o'>Open</span>")
        out.append(f"<div class='qa-f'><div class='t'><span class='ld' style='background:{colour}'></span>"
                   f"{_esc(store.LANES[f['lane']])}</div><div class='m'>{' · '.join(meta)}</div>"
                   f"<div class='ww'>{_esc(f['what_where'])}</div></div>")
    return "".join(out)


def _timeline_html(case: dict) -> str:
    """Full history as a connected timeline, most recent first: the event, then when and who (lighter)."""
    rows = list(reversed(_history_rows(case)))
    items = []
    for i, r in enumerate(rows):
        cls = " ".join(c for c in ("now" if i == 0 else "", "origin" if r.get("origin") else "") if c)
        items.append(f"<li class='{cls}'><span class='d'></span><div><div class='what'>{_esc(r['What'])}</div>"
                     f"<div class='sub'>{_esc(r['When'])} · {_esc(r['By'])}</div></div></li>")
    return "<div class='qa-sec'>History</div><ul class='qa-tl'>" + "".join(items) + "</ul>"


def _initials(name: str) -> str:
    parts = [p for p in name.replace("Dr.", "").split() if p]
    return "".join(p[0] for p in parts[:2]).upper()


def _reviewer_dropdown(cases: list[dict], reviewers: list[str], case_id: str, current: str | None,
                       label: str) -> str | None:
    """'Choose a reviewer' dropdown that opens the reviewer list with each reviewer's open reviews."""
    pick_key = f"pick_{case_id}"
    chosen = (st.session_state.get(pick_key) or {}).get("selected")
    shown = chosen if chosen and chosen != current else label
    with st.popover(shown, width=260, key=f"pick_pop_{case_id}"):
        return reviewer_picker(reviewer_workload(cases, reviewers), key=pick_key, current=current)


def _assign_controls(cases: list[dict], reviewers: list[str], case: dict) -> None:
    """Pending: choose a reviewer, then assign. Assigned / in review: the current reviewer first,
    with 'Change reviewer' (same list) and 'Unassign'; a change is confirmed with Reassign."""
    case_id, status, current = case["case_id"], case["status"], case["assigned_reviewer"]
    if status == "pending":
        st.html("<div class='qa-sec'>Assign</div>")
        chosen = _reviewer_dropdown(cases, reviewers, case_id, None, "Choose a reviewer")
        if chosen:
            with st.container(horizontal=True, vertical_alignment="center", key=f"assign_row_{case_id}"):
                st.html(f"<div class='qa-move'>Assign to <b>{_esc(chosen)}</b></div>")
                st.space("stretch")
                if st.button("Assign", type="primary", key=f"assign_btn_{case_id}"):
                    _run(wf.assign_case, case_id, chosen, done_msg=f"{case_id} assigned to {chosen}")
        else:
            st.html("<div class='qa-hint'>Open reviews per reviewer are shown in the list.</div>")
        return

    st.html("<div class='qa-sec'>Reviewer</div>")
    opened = case["timestamps"]["opened_at"]
    since = ui.days_text(_days_since(case["timestamps"]["assigned_at"]))
    sub = (f"Assigned {since} · blind review in progress" if opened else f"Assigned {since} · not opened yet")
    with st.container(border=True, horizontal=True, vertical_alignment="center", key=f"who_{case_id}"):
        st.html(f"<div class='qa-who'><span class='av'>{_esc(_initials(current))}</span>"
                f"<div><div class='nm'>{_esc(current)}</div><div class='sub'>{_esc(sub)}</div></div></div>")
        st.space("stretch")
        chosen = _reviewer_dropdown(cases, reviewers, case_id, current, "Change reviewer")
        if st.button("Unassign", key=f"unassign_btn_{case_id}"):
            _run(wf.unassign_case, case_id, done_msg=f"{case_id} back to the queue")
    if chosen and chosen != current:
        with st.container(horizontal=True, vertical_alignment="center", key=f"assign_row_{case_id}"):
            st.html(f"<div class='qa-move'>Move from <b>{_esc(current)}</b> to <b>{_esc(chosen)}</b></div>")
            st.space("stretch")
            if st.button("Reassign", type="primary", key=f"assign_btn_{case_id}"):
                _run(wf.assign_case, case_id, chosen, done_msg=f"{case_id} reassigned to {chosen}")


def selected_case(cases: list[dict], case_id: str | None, reviewers: list[str]) -> None:
    """Card under the table for the selected case (C1, D): ID, exam and status; reviewer and next
    action; a quiet line of details; then two columns. Left (wider): assignment while still
    possible, otherwise the outcome. Right: the history."""
    if case_id is None:
        return
    case = next(c for c in cases if c["case_id"] == case_id)

    st.html(CARD_CSS)
    with st.container(border=True, key="selected_case"):
        st.html("<div class='qa-strip'>Selected case</div>")
        st.html(_head_html(case))
        with st.container(key="case_cols"):
            left, right = st.columns([3, 2], gap="medium")
        with left:
            if case["status"] in ASSIGNABLE:
                _assign_controls(cases, reviewers, case)
            else:
                st.html(_outcome_html(case))
        right.html(_timeline_html(case))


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


def _history_rows(case: dict) -> list[dict]:
    """Recorded history and finding events of one case, oldest first (audit trail)."""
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
    rows.sort(key=lambda r: (r["When"], r["What"] == "Closed"))   # a finding is resolved before its case closes
    # where the case starts: the report was signed (date only; the time is not recorded)
    rows.insert(0, {"When": case["exam_date"], "What": "Report signed", "By": "Original reader", "Status": "",
                    "origin": True})
    return rows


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
