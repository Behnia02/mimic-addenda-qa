"""Screen 2 - Reviewer: my cases and blind review (C1, C3, B3 section 2).

The reviewer sees only store.blind_view(case): no score, rank, queue/random
share, rule flags, checklist or U1. The blind verdict is locked after saving.
"""
import html

import streamlit as st

from core import cases as store
from core import workflow as wf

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


def report_box(text: str, quotes: list[str] | None = None,
               marks: list[tuple[str, str, bool]] | None = None) -> None:
    """Report text in a box. 'quotes' are highlighted plainly; 'marks' are
    (passage, colour, emphasised) and are used by the checklist on screen 3."""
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
                style += "outline:2px solid #1f3a5f;font-weight:600;"
            tokens[token] = f"<mark style='{style}'>{html.escape(q)}</mark>" if style else f"<mark>{html.escape(q)}</mark>"
    for token, mark in tokens.items():
        body = body.replace(token, mark)
    st.html(
        "<div style='white-space:pre-wrap;font-family:ui-monospace,monospace;font-size:0.9rem;"
        "line-height:1.5;border:1px solid #ddd;border-radius:8px;padding:1rem;'>"
        f"{body}</div>"
    )


def my_cases(cases: list[dict], reviewer: str) -> str | None:
    """List of the reviewer's cases. Only blind-safe columns, sorted by case ID (not by rank)."""
    mine = [c for c in cases if c["assigned_reviewer"] == reviewer]
    active = sorted((c for c in mine if c["status"] in ACTIVE), key=lambda c: c["case_id"])
    st.subheader("My cases")
    if not active:
        st.info("No open cases assigned to you. The QA manager assigns cases on screen 1.")
    else:
        st.dataframe(
            [{"Case": c["case_id"], "Exam": c["exam_type"], "Date": c["exam_date"],
              "Status": c["status"]} for c in active],
            hide_index=True, width="stretch",
        )
    done = sorted((c for c in mine if c["status"] in SUBMITTED), key=lambda c: c["case_id"])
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
    bv = view["blind_verdict"]
    st.caption(f"{view['exam_type']} · {view['exam_date']} · status: {view['status']}")
    st.markdown(f"**Blind verdict:** {store.BLIND_OPTIONS[bv['option']]}"
                + (f" — {bv['what_where']}" if bv["what_where"] else ""))
    outcome = "No issue" if view["final_outcome"] == "no_issue" else f"{len(view['findings'])} finding(s)"
    st.markdown(f"**Final outcome:** {outcome}"
                + (" (changed after the reveal)" if view["outcome_changed"] else ""))
    if view["findings"]:
        st.dataframe(
            [{"Finding": f["finding_id"], "Lane": store.LANES[f["lane"]], "What and where": f["what_where"],
              "Owner": f["owner_status"], "Decision": f["owner_decision"] or "–"} for f in view["findings"]],
            hide_index=True, width="stretch",
        )
    reactions = {}
    for p in view["checklist"]:  # one reaction per card (item)
        reactions.setdefault(store.CHECKLIST_ITEMS[p["item"]], p["reaction"] or "–")
    if reactions:
        st.markdown("**Your checklist reactions:** "
                    + ", ".join(f"{item}: {r}" for item, r in reactions.items()))
    cc = view["clinical_check"]
    if cc:
        st.markdown("**Clinical check:** " + cc["answer"].capitalize()
                    + (f" — {cc['comment']}" if cc["comment"] else ""))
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
    st.subheader(f"Blind review · {view['case_id']}")
    st.caption(f"{view['exam_type']} · {view['exam_date']}")
    report_box(view["report_text"])

    st.markdown("**Blind verdict**")
    option = st.radio(
        "Your verdict",
        list(store.BLIND_OPTIONS),
        format_func=lambda k: store.BLIND_OPTIONS[k],
        captions=[BLIND_HELP[k] for k in store.BLIND_OPTIONS],
        index=None,
        key=f"blind_option_{view['case_id']}",
    )
    missing = option == "information_missing"   # B3, section 2: "What is missing" for this option
    what_where = st.text_area(
        "What is missing" if missing else "What and where",
        placeholder=("E.g. 'Outside prior studies requested, not yet available'." if missing else
                     "E.g. 'Impression says right, findings say left (L5 nerve root)'. "
                     "Not needed for 'No concern'."),
        key=f"blind_ww_{view['case_id']}",
    )
    st.warning("The blind verdict cannot be changed after saving. The support is shown afterwards.")
    if st.button("Save blind verdict", type="primary", disabled=option is None):
        try:
            wf.save_blind_verdict(case, reviewer, option, what_where)
            store.save_case(case)
            st.rerun()
        except wf.WorkflowError as e:
            st.error(str(e))
