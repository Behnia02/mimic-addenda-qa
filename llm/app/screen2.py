"""Screen 2 - Reviewer: my cases and blind review (C1, C3, B3 section 2).

The reviewer sees only store.blind_view(case): no score, rank, queue/random
share, rule flags, checklist or U1. The blind verdict is locked after saving.
Look: shared ui.py helpers, as on screen 1 (section titles, tables, status colours).
"""
import html
from datetime import datetime

import streamlit as st

from core import cases as store
from core import workflow as wf

try:
    import ui                      # when run by streamlit (app/ is on the path)
    from screen1 import _exam_name
except ImportError:                # when imported as app.screen2 (tests)
    from app import ui
    from app.screen1 import _exam_name

ACTIVE = {"assigned", "in_review", "revealed"}
SUBMITTED = {"done", "forwarded", "closed"}

BLIND_HELP = {
    "no_concern": "The report is consistent and complete as far as you can tell.",
    "minor_discrepancy": "E.g. a typing error or unclear wording that does not change the clinical message.",
    "possibly_significant": "Something may change the clinical message: a missed or misdescribed finding, "
                            "a left/right or dictation discrepancy.",
    "information_missing": "The report cannot be fully judged, or is waiting for something "
                           "(prior images, clinical history, pathology).",
}


def _date(iso: str | None) -> str:
    """'01 Dec 2026' from an ISO date or time stamp (same format as screen 1)."""
    return datetime.fromisoformat(iso[:10]).strftime("%d %b %Y") if iso else ""


def report_box(text: str, quotes: list[str] | None = None,
               marks: list[tuple[str, str, bool]] | None = None) -> None:
    """Report text in a box. 'quotes' are highlighted plainly; 'marks' are
    (passage, colour, emphasised) and are used by the checklist on screen 3.
    Also used by screens 3 and 4, so the report looks the same everywhere."""
    body = html.escape(text)
    spans = [(q, None, False) for q in quotes or [] if q] + [m for m in marks or [] if m[0]]
    tokens = {}
    for n, (q, colour, strong) in enumerate(spans):   # tokens first, so passages never nest
        token = f"\x00{n}\x00"
        if html.escape(q) in body:
            body = body.replace(html.escape(q), token)
            style = ""
            if colour:
                style = f"background:{colour};border-radius:3px;padding:0 2px;"
            if strong:
                style += f"outline:2px solid {ui.NAVY};font-weight:600;"
            tokens[token] = f"<mark style='{style}'>{html.escape(q)}</mark>" if style else f"<mark>{html.escape(q)}</mark>"
    for token, mark in tokens.items():
        body = body.replace(token, mark)
    st.html(
        "<div style='white-space:pre-wrap;font-family:ui-monospace,monospace;font-size:0.9rem;"
        "line-height:1.5;color:#1B2433;background:#fff;border:1px solid #E3E8EF;border-radius:10px;"
        f"padding:1rem 1.2rem;'>{body}</div>"
    )


def my_cases(cases: list[dict], reviewer: str) -> str | None:
    """List of the reviewer's cases. Only blind-safe columns, sorted by case ID (not by rank)."""
    mine = [c for c in cases if c["assigned_reviewer"] == reviewer]
    active = sorted((c for c in mine if c["status"] in ACTIVE), key=lambda c: c["case_id"])
    done = sorted((c for c in mine if c["status"] in SUBMITTED), key=lambda c: c["case_id"])

    ui.section_rule("My cases", f"{len(active)} open · {len(done)} submitted by you")
    if not active:
        st.info("No open cases assigned to you. The QA manager assigns cases on the dashboard.")
    else:
        ui.table(
            [{"Case": c["case_id"], "Examination": _exam_name(c["exam_type"]), "Exam date": _date(c["exam_date"]),
              "Status": ui.status_label(c["status"])} for c in active],
            styles={"Status": ui.status_cell_style},
            widths={"Case": "18%", "Examination": "47%", "Exam date": "17%", "Status": "18%"},
        )
    if done:
        with st.expander(f"Submitted by you ({len(done)})"):
            submitted_case(st.selectbox("Case", [c["case_id"] for c in done], key="submitted_case"),
                           done)
    if not active:
        return None
    return st.selectbox("Open a case", [c["case_id"] for c in active], key="reviewer_case")


def submitted_case(case_id: str, done: list[dict]) -> None:
    """Read-only view of a submitted case. Uses reveal_view: no score, rank or queue/random."""
    view = store.reveal_view(next(c for c in done if c["case_id"] == case_id))
    ui.status_line(view["status"], f"{_exam_name(view['exam_type'])} · {_date(view['exam_date'])}")

    bv = view["blind_verdict"]
    outcome = "No issue" if view["final_outcome"] == "no_issue" else f"{len(view['findings'])} finding(s)"
    rows = [("Blind verdict", store.BLIND_OPTIONS[bv["option"]]
             + (f" — {bv['what_where']}" if bv["what_where"] else "")),
            ("Own notes", bv.get("notes") or "–"),
            ("Final outcome", outcome + (" (changed after the reveal)" if view["outcome_changed"] else ""))]
    reactions = {}
    for p in view["checklist"]:  # one reaction per card (item)
        reactions.setdefault(store.CHECKLIST_ITEMS[p["item"]], p["reaction"] or "–")
    if reactions:
        rows.append(("Checklist reactions", ", ".join(f"{item}: {r}" for item, r in reactions.items())))
    cc = view["clinical_check"]
    if cc:
        rows.append(("Clinical check", cc["answer"].capitalize()
                     + (f" — {cc['comment']}" if cc["comment"] else "")))
    ui.facts(rows)

    if view["findings"]:
        type_key = {name: lane for lane, name in store.LANES.items()}
        ui.table(
            [{"Finding": f["finding_id"], "Finding type": store.LANES[f["lane"]],
              "What and where": f["what_where"], "Owner": f["owner_status"].capitalize(),
              "Decision": f["owner_decision"]} for f in view["findings"]],
            styles={"Finding type": lambda v: ui.type_cell_style(type_key.get(v, ""))},
        )
    ui.section("Report")
    report_box(view["report_text"])


def blind_review(case: dict, reviewer: str) -> None:
    """assigned -> in_review on opening; in_review -> revealed on saving the blind verdict."""
    if case["status"] == "assigned":
        if st.button(f"Start blind review of {case['case_id']}", type="primary"):
            try:
                wf.open_case(case, reviewer)
                store.save_case(case)
                st.rerun()
            except wf.WorkflowError as e:
                st.error(str(e))
        return

    view = store.blind_view(case)
    ui.section_divider()
    ui.section_rule("Blind review", f"{view['case_id']} · {_exam_name(view['exam_type'])} · {_date(view['exam_date'])}")
    # B3 sketch: what the reviewer does not see, said once at the top
    # Worded without "score", "queue" or "random": screen 2 must not show these words (test_app_smoke)
    st.warning("Blind review: you see the report only. No model output, no checklist and nothing "
               "about why this report was selected.")

    # B3 sketch: report on the left, verdict on the right
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        ui.section("Signed report")
        report_box(view["report_text"])

    with right:
        ui.section("Blind verdict (required)", "Your own judgement of the report, before any support is shown.")
        option = st.radio(
            "Your verdict",
            list(store.BLIND_OPTIONS),
            format_func=lambda k: store.BLIND_OPTIONS[k],
            captions=[BLIND_HELP[k] for k in store.BLIND_OPTIONS],
            index=None,
            label_visibility="collapsed",
            key=f"blind_option_{view['case_id']}",
        )
        missing = option == "information_missing"   # B3, section 2: "What is missing" for this option
        what_where = st.text_area(
            "What is missing (required)" if missing else "What and where (required unless no concern)",
            placeholder=("E.g. 'Outside prior studies requested, not yet available'." if missing else
                         "E.g. 'Impression says right, findings say left (L5 nerve root)'."),
            key=f"blind_ww_{view['case_id']}",
        )
        # B3 section 5: "own notes" are recorded with the blind verdict
        notes = st.text_area("Own notes (optional)", key=f"blind_notes_{view['case_id']}")
        st.caption("Saved blind verdicts cannot be changed afterwards.")
        if st.button("Save blind verdict and reveal →", type="primary", disabled=option is None,
                     width="stretch"):
            try:
                wf.save_blind_verdict(case, reviewer, option, what_where, notes)
                store.save_case(case)
                st.rerun()
            except wf.WorkflowError as e:
                st.error(str(e))
    st.caption("Elapsed time in the blind phase is recorded automatically.")