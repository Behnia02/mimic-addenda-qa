"""Screen 4 - Lane owner: act on forwarded findings (C1, C5; workflow step 7; B2, B3).

The owner of a lane (original reader, image import team, ...) sees the open
findings of that lane, records a decision and resolves them. A case becomes
closed when its last finding is resolved (core/workflow.resolve_finding).
Screen 4 never shows score, rank or queue/random share (reveal_view).
Open: catalogue pre-fill (U8, B4) and addendum draft (U10, B5).
"""
import streamlit as st

from core import cases as store
from core import workflow as wf
from screen1 import LANE_OWNERS
from screen2 import report_box

ADDENDUM_WRITTEN = "Addendum written"

# Decisions per lane, from "Closed when" in B2 and the B3 example decisions
DECISIONS = {
    "report_discrepancy": [ADDENDUM_WRITTEN, "No addendum needed"],
    "pending_images": [ADDENDUM_WRITTEN, "No addendum needed"],
    "clinical_history_missing": [ADDENDUM_WRITTEN, "No addendum needed"],
    "follow_up": ["Examination has taken place", "Examination deliberately cancelled"],
    "communication": ["Communication documented"],
    "planned_correlation": ["Correlation documented"],
}

# Lanes where the owner may write an addendum (screen-4 placeholders for U8/U10)
ADDENDUM_LANES = {"report_discrepancy", "pending_images", "clinical_history_missing"}


def _items(cases: list[dict], lane: str, status: str) -> list[tuple[dict, dict]]:
    return [(c, f) for c in cases if c["status"] in {"forwarded", "closed"}
            for f in c["findings"] if f["lane"] == lane and f["owner_status"] == status]


def finding_card(case: dict, f: dict, lane: str) -> None:
    view = store.reveal_view(case)
    tags = []
    if f["urgent"]:
        tags.append(":red-badge[Urgent]")
    if f["learning_case"]:
        tags.append(":blue-badge[Learning case]")
    if f["significance"]:
        tags.append(f":gray-badge[{f['significance'].replace('_', ' ')}]")

    with st.container(border=True):
        st.markdown(f"**{f['finding_id']}** · {view['exam_type']} · {view['exam_date']}  " + " ".join(tags))
        st.markdown(f"**What and where:** {f['what_where']}")
        if f["message_to_owner"]:
            st.markdown(f"**Message from the reviewer:** {f['message_to_owner']}")
        with st.expander("Report"):
            report_box(view["report_text"])

        # Urgent: the original reader is contacted the same day and the contact documented (B3, section 4)
        contact = f.get("contact")
        if f["urgent"]:
            if contact:
                st.success(f"Contact documented: {store.CONTACT_METHODS[contact['method']]}, "
                           f"{contact['at'][:16].replace('T', ' ')} UTC")
            else:
                st.warning("Urgent: the original reader must be contacted the same day, "
                           "and the contact documented before the finding can be resolved.")
                m, mb = st.columns([3, 1], vertical_alignment="bottom")
                method = m.selectbox("How was the original reader contacted?", list(store.CONTACT_METHODS),
                                     format_func=store.CONTACT_METHODS.get, index=None,
                                     placeholder="Select", key=f"cm_{f['finding_id']}")
                if mb.button("Document contact", disabled=method is None, key=f"cb_{f['finding_id']}"):
                    full = store.get_case(case["case_id"])
                    try:
                        wf.document_urgent_contact(full, f["finding_id"], method, by=LANE_OWNERS[lane])
                        store.save_case(full)
                        st.rerun()
                    except wf.WorkflowError as e:
                        st.error(str(e))

        if lane in ADDENDUM_LANES:
            st.caption("Catalogue pre-fill (U8) and addendum draft (U10): placeholders, designed in B4 and B5.")

        a, b = st.columns([3, 1], vertical_alignment="bottom")
        decision = a.selectbox("Decision", DECISIONS[lane], index=None,
                               placeholder="Select a decision", key=f"dec_{f['finding_id']}")
        blocked = f["urgent"] and not contact
        if b.button("Resolve", type="primary", disabled=decision is None or blocked,
                    key=f"res_{f['finding_id']}"):
            full = store.get_case(case["case_id"])
            try:
                wf.resolve_finding(full, f["finding_id"], decision, by=LANE_OWNERS[lane])
                store.save_case(full)
                st.toast(f"{f['finding_id']} resolved" +
                         (f" · {full['case_id']} closed" if full["status"] == "closed" else ""))
                st.rerun()
            except wf.WorkflowError as e:
                st.error(str(e))


def render(cases: list[dict], lane: str) -> None:
    st.header(f"Screen 4 · {store.LANES[lane]}")
    st.caption(f"Owner: {LANE_OWNERS[lane]}")

    open_items = _items(cases, lane, "open")
    st.subheader(f"Open findings ({len(open_items)})")
    if not open_items:
        st.info("Nothing to act on in this lane.")
    for case, f in sorted(open_items, key=lambda cf: (not cf[1]["urgent"], cf[1]["finding_id"])):
        finding_card(case, f, lane)

    resolved = _items(cases, lane, "resolved")
    if resolved:
        st.subheader(f"Resolved ({len(resolved)})")
        st.dataframe(
            [{"Finding": f["finding_id"], "Decision": f["owner_decision"],
              "Resolved": (f["resolved_at"] or "")[:10], "Case status": c["status"]}
             for c, f in resolved],
            hide_index=True, width="stretch",
        )
