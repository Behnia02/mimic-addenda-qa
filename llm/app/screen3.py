"""Screen 3 - Reviewer: reveal and decision (C1, C4, B2, B3 section 3).

Shows store.reveal_view(case): everything except score, rank and queue/random share.
Open: U1 panel (B9, C1 F1), final checklist content (B1), rule for
"outcome changed" (C1 F2: for now stated by the reviewer).
"""
import streamlit as st

from core import cases as store
from core import workflow as wf
from screen2 import report_box

# One-sentence lane definitions (B2, section 1)
LANE_HELP = {
    "report_discrepancy": "Something already in the report or images is wrong or missing (visible at signing).",
    "pending_images": "Prior images or additional imaging are needed before the report can be completed "
                      "(arrived after signing).",
    "clinical_history_missing": "The report cannot be fully judged without clinical information "
                                "(arrived after signing).",
    "follow_up": "A recommended further examination must be tracked until it happens.",
    "communication": "An important or unexpected finding whose communication is not documented.",
    "planned_correlation": "A planned comparison with a pathology result after a biopsy.",
}

# One example per lane, from "Reviewer recognises it by" and the definitions in B2 (rule 5)
LANE_EXAMPLE = {
    "report_discrepancy": "a left/right confusion, a word misrecognised by speech recognition, "
                          "a missed or misdescribed finding, wording that can be misunderstood",
    "pending_images": '"comparison not available", "prior requested", or BI-RADS 0',
    "clinical_history_missing": 'missing or very short history; "clinical correlation recommended" '
                                "in an emergency setting",
    "follow_up": "a recommendation for further imaging in the report",
    "communication": "a significant or unexpected finding without a note that it was communicated",
    "planned_correlation": "a biopsy report with an announced pathology correlation",
}

# Rule flags that may suggest a lane after the reveal (B2, "Pre-selection flags")
FLAG_TO_LANE = {
    "comparison_pending": "pending_images",
    "prior_retrieval": "pending_images",
    "birads_0": "pending_images",
    "clinical_correlation": "clinical_history_missing",
    "recommendation": "follow_up",
}

HOW_TO_ASSIGN = """
1. **One finding, one lane.** A report can have several findings in different lanes.
2. **You decide.** The lane field starts empty. A suggestion from a report flag is applied only when you click it.
3. **Report discrepancy first.** If a finding is both a discrepancy and waiting for information, record two findings.
4. **"Added finding" is split by cause.** Visible at signing → report discrepancy. Information arrived later → the lane of that information.
"""

REACTIONS = {"confirm": "Confirm", "dismiss": "Dismiss", "comment": "Comment"}
CHANGE_PROMPTS = {"checklist": "A checklist point", "u1": "The U1 explanation",
                  "own_reconsideration": "My own reconsideration", "other": "Something else"}


def _focus_key(case_id: str) -> str:
    return f"focus_{case_id}"


def _toggle_focus(case_id: str, item_id: str) -> None:
    """Callback: highlight this point's passage, or clear it if it is already highlighted."""
    key = _focus_key(case_id)
    st.session_state[key] = None if st.session_state.get(key) == item_id else item_id


def _findings_key(case_id: str) -> str:
    return f"findings_{case_id}"


def _add_finding(case_id: str, lane: str | None = None) -> None:
    lst = st.session_state.setdefault(_findings_key(case_id), [])
    st.session_state.setdefault("finding_counter", 0)
    st.session_state["finding_counter"] += 1
    lst.append({"uid": st.session_state["finding_counter"], "lane": lane})


def _remove_finding(case_id: str, uid: int) -> None:
    lst = st.session_state[_findings_key(case_id)]
    st.session_state[_findings_key(case_id)] = [f for f in lst if f["uid"] != uid]


def reveal(view: dict) -> None:
    """Blind verdict (read-only), report with highlights, U1 placeholder, checklist."""
    bv = view["blind_verdict"]
    st.info(f"**Your blind verdict (locked):** {store.BLIND_OPTIONS[bv['option']]}"
            + (f" — {bv['what_where']}" if bv["what_where"] else ""))

    # Click-to-highlight (C4): only the passage of the checklist point the reviewer clicked
    focus = st.session_state.get(_focus_key(view["case_id"]))
    item = next((i for i in view["checklist"] if i["item_id"] == focus), None)
    report_box(view["report_text"], [item["quote"]] if item and item["quote"] else [])
    if item:
        st.caption(f"Highlighted: the passage of {item['item_id']}.")
    elif any(i["quote"] for i in view["checklist"]):
        st.caption("Click 'Show in report' on a checklist point to highlight its passage.")

    with st.container(border=True):
        st.markdown("**Why in the queue (U1)**")
        st.caption("Placeholder. Content and placement are decided in B9 (C1, F1).")


def checklist(view: dict) -> dict:
    """One reaction per checklist point; returns {item_id: (reaction, comment)}."""
    st.markdown("**Second-look checklist**")
    st.caption("Questions for you, not findings. You decide.")
    answers = {}
    if not view["checklist"]:
        st.caption("No checklist points for this report.")
    for item in view["checklist"]:
        with st.container(border=True):
            src = "rule" if item["source"] == "rule" else "LLM"
            st.markdown(f"{item['question']}  \n:gray[Source: {src}]")
            if item["quote"]:
                st.markdown(f"> {item['quote']}")
                shown = st.session_state.get(_focus_key(view["case_id"])) == item["item_id"]
                st.button("Hide in report" if shown else "Show in report",
                          key=f"focus_btn_{view['case_id']}_{item['item_id']}",
                          on_click=_toggle_focus, args=(view["case_id"], item["item_id"]))
            reaction = st.radio("Your reaction", list(REACTIONS), format_func=REACTIONS.get,
                                horizontal=True, index=None,
                                key=f"react_{view['case_id']}_{item['item_id']}")
            comment = None
            if reaction == "comment":
                comment = st.text_input("Comment", key=f"comment_{view['case_id']}_{item['item_id']}")
            answers[item["item_id"]] = (reaction, comment)
    return answers


def findings_form(view: dict) -> list[dict]:
    """Findings with lanes and flags (B2, B3). Returns the findings as workflow dicts."""
    cid = view["case_id"]
    st.markdown("**Findings**")
    with st.expander("How to assign a lane"):
        st.markdown(HOW_TO_ASSIGN)
        st.dataframe(
            [{"Lane": store.LANES[k], "Definition": LANE_HELP[k], "Example": LANE_EXAMPLE[k]}
             for k in store.LANES],
            hide_index=True, width="stretch",
        )

    # Lane suggestions from rule flags, applied only on click (B2 rule 2, B3)
    suggested = sorted({FLAG_TO_LANE[f] for f in view["rule_flags"] if f in FLAG_TO_LANE})
    for lane in suggested:
        flags = [f for f in view["rule_flags"] if FLAG_TO_LANE.get(f) == lane]
        c1, c2 = st.columns([4, 1], vertical_alignment="center")
        c1.caption(f"Suggestion: **{store.LANES[lane]}** (report flag: {', '.join(flags)})")
        if c2.button("Add as finding", key=f"suggest_{cid}_{lane}"):
            _add_finding(cid, lane)
            st.rerun()

    lanes = list(store.LANES)
    out = []
    for n, f in enumerate(st.session_state.get(_findings_key(cid), []), start=1):
        uid = f["uid"]
        with st.container(border=True):
            head, rm = st.columns([5, 1])
            head.markdown(f"Finding {n}")
            if rm.button("Remove", key=f"rm_{cid}_{uid}"):
                _remove_finding(cid, uid)
                st.rerun()
            what = st.text_input("What and where", key=f"f_what_{cid}_{uid}")
            lane = st.selectbox("Lane", lanes, format_func=store.LANES.get,
                                index=lanes.index(f["lane"]) if f["lane"] else None,
                                placeholder="Select a lane from the list", key=f"f_lane_{cid}_{uid}")
            if lane:
                st.caption(f"{LANE_HELP[lane]}  \nExample: {LANE_EXAMPLE[lane]}")
            significance, urgent = None, False
            if lane == "report_discrepancy":
                significance = st.radio("Significance", ["minor", "possibly_significant"],
                                        format_func=lambda s: s.replace("_", " ").capitalize(),
                                        horizontal=True, index=None, key=f"f_sig_{cid}_{uid}")
                urgent = st.checkbox("Urgent: contact the original reader the same day",
                                     key=f"f_urg_{cid}_{uid}")
            learning = st.checkbox("Learning case: put forward for the peer-learning conference",
                                   key=f"f_learn_{cid}_{uid}")
            msg = st.text_input("Message to the owner", key=f"f_msg_{cid}_{uid}")
            out.append(wf.new_finding(what, lane, significance, urgent, learning, msg or None))

    if st.button("+ Add finding", key=f"add_{cid}"):
        _add_finding(cid)
        st.rerun()

    # Hint (B2 rule 3): blind verdict was a discrepancy but no finding in that lane
    if view["blind_verdict"]["option"] in {"minor_discrepancy", "possibly_significant"} \
            and not any(f["lane"] == "report_discrepancy" for f in out):
        st.warning("Your blind verdict was a discrepancy. Did you also find a report discrepancy?")
    return out


def change_reason(view: dict) -> tuple[bool, dict | None]:
    """F2: until B3 defines the rule, the reviewer states whether the outcome changed."""
    cid = view["case_id"]
    changed = st.checkbox("My final outcome differs from my blind verdict", key=f"changed_{cid}")
    if not changed:
        return False, None
    prompted = st.selectbox("What prompted the change?", list(CHANGE_PROMPTS),
                            format_func=CHANGE_PROMPTS.get, index=None, key=f"prompt_{cid}")
    text = st.text_input("Comment (optional)", key=f"prompt_text_{cid}")
    return True, ({"prompted_by": prompted, "text": text or None} if prompted else None)


def render(case: dict, reviewer: str) -> None:
    view = store.reveal_view(case)
    st.subheader(f"Reveal and decision · {view['case_id']}")
    st.caption(f"{view['exam_type']} · {view['exam_date']}")

    left, right = st.columns([3, 2], gap="large")
    with left:
        reveal(view)
    with right:
        answers = checklist(view)

    st.divider()
    findings = findings_form(view)
    st.divider()
    changed, reason = change_reason(view)

    label = "Submit: no issue" if not findings else f"Submit {len(findings)} finding(s)"
    if st.button(label, type="primary"):
        try:
            for item_id, (reaction, comment) in answers.items():
                if reaction is None:
                    raise wf.WorkflowError(f"react to every checklist point first: {item_id}")
                wf.react_to_checklist(case, reviewer, item_id, reaction, comment)
            wf.submit_review(case, reviewer, findings, changed, reason)
            store.save_case(case)
            st.session_state.pop(_findings_key(view["case_id"]), None)
            st.toast(f"{view['case_id']} submitted: {case['status']}")
            st.rerun()
        except wf.WorkflowError as e:
            st.error(str(e))
