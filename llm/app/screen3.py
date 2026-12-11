"""Screen 3 - Reviewer: reveal and decision (C1, C4, B2, B3 section 3).

Shows store.reveal_view(case): everything except score, rank and queue/random share.
Checklist as in B1: one card per item, cards with rule or flag support first,
the fixed clinical check last. Open: U1 panel (B9, C1 F1), rule for
"outcome changed" (C1 F2: for now stated by the reviewer).
"""
import streamlit as st

from core import cases as store
from core import workflow as wf
from screen2 import report_box
import report_panel
from screen1 import _date, _exam_name
import ui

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
1. **One finding, one type.** A report can have several findings of different types.
2. **You decide.** The finding type starts empty. A suggestion from a report flag is applied only when you click it.
3. **Report discrepancy first.** If a finding is both a discrepancy and waiting for information, record two findings.
4. **"Added finding" is split by cause.** Visible at signing → report discrepancy. Information arrived later → the type of that information.
"""

REACTIONS = {"confirm": "Confirm", "dismiss": "Dismiss", "comment": "Comment"}

# One colour per checklist item: card stripe and its passages in the report (B1 sketch)
ITEM_COLOURS = {
    "left_right": "#FDE68A",
    "dictation": "#FED7AA",
    "impression_findings": "#FBCFE8",
    "hedging": "#E9D5FF",
    "comparison": "#BFDBFE",
    "recommendation": "#BBF7D0",
    "communication": "#A5F3FC",
}

RULE_NAMES = {"left_right": "left/right check"}  # rule LAT-v1

CHECKLIST_CSS = "<style>" + "".join(
    f".st-key-cl_card_{item} {{border-left: 6px solid {colour} !important;}}"
    for item, colour in ITEM_COLOURS.items()
) + """
[class*="st-key-addfind_"] button {color: #C2410C; border-color: #C2410C;}
[class*="st-key-addfind_"] button:hover {color: #9A3412; border-color: #9A3412;}
.st-key-clinical_box {border: 2px solid #1f3a5f !important;}
.st-key-rules_box {background: #EEF2FA; border-radius: 8px; padding: 0.75rem 1rem;}
</style>"""

RULES = [
    "Points are questions, not findings. You decide; dismissing a point is a valid answer.",
    "One card per item; several hits of an item are listed in one card. "
    "Quoted passages are checked against the report.",
    "\"Add as finding\" opens a new finding with this text; the finding type stays empty until you choose.",
]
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


def _add_finding(case_id: str, lane: str | None = None, what: str = "") -> None:
    """New finding; 'what' pre-fills 'What and where' (B1 5.8: from a checklist card)."""
    lst = st.session_state.setdefault(_findings_key(case_id), [])
    st.session_state.setdefault("finding_counter", 0)
    st.session_state["finding_counter"] += 1
    uid = st.session_state["finding_counter"]
    lst.append({"uid": uid, "lane": lane})
    if what:
        st.session_state[f"f_what_{case_id}_{uid}"] = what


def _remove_finding(case_id: str, uid: int) -> None:
    lst = st.session_state[_findings_key(case_id)]
    st.session_state[_findings_key(case_id)] = [f for f in lst if f["uid"] != uid]


def reveal(view: dict) -> None:
    """Locked blind verdict and the report. Every checklist passage is shown in its card colour;
    the one the reviewer clicked is emphasised (B1 5.6 and sketch)."""
    bv = view["blind_verdict"]
    st.info(f"**Your blind verdict (locked):** {store.BLIND_OPTIONS[bv['option']]}"
            + (f" — {bv['what_where']}" if bv["what_where"] else ""))

    focus = st.session_state.get(_focus_key(view["case_id"]))
    marks = [(p["quote"], ITEM_COLOURS[p["item"]], p["item_id"] == focus)
             for p in view["checklist"] if p["quote"]]
    report_box(view["report_text"], marks=marks)
    st.caption("___ marks personal data removed from the report (de-identified MIMIC-IV text).")    
    if marks:
        st.caption("Clicking \"Show in report\" on a passage emphasises it in the report.")


def u1_panel() -> None:
    with st.container(border=True):
        st.html("<div class='qa-section' style='margin-top:0'>What the model reacted to</div>")
        st.caption("Not connected in this demo. This panel will show what the model reacted to in this report (B9).")


def _card_source(item: str, points: list[dict]) -> str:
    """Badge text, e.g. 'Rule: left/right check', 'Flag: prior retrieval', 'Flag: hedging + LLM' (B1 5.4)."""
    parts = []
    for p in points:
        if p["source"] == "rule":
            label = f"Rule: {RULE_NAMES.get(item, 'rule')}"
        elif p["source"] == "flag":
            label = f"Flag: {p['flag'].replace('_', ' ')}"
        else:
            continue
        if label not in parts:
            parts.append(label)
    if any(p["source"] == "llm" for p in points):
        parts.append("LLM")
    return " + ".join(parts)


def _cards(points: list[dict]) -> list[tuple[str, list[dict]]]:
    """Group points per item. Cards with rule or flag support first, then LLM cards,
    each in the order of B1 section 2 (B1 5.3)."""
    order = list(store.CHECKLIST_ITEMS)
    by_item: dict[str, list[dict]] = {}
    for p in points:
        by_item.setdefault(p["item"], []).append(p)
    supported = lambda pts: any(p["source"] in {"rule", "flag"} for p in pts)
    return sorted(by_item.items(), key=lambda kv: (not supported(kv[1]), order.index(kv[0])))


def checklist(view: dict) -> tuple[dict, tuple[str | None, str | None]]:
    """B1 checklist panel. Returns ({item: (reaction, comment)}, (clinical answer, comment))."""
    cid = view["case_id"]
    cards = _cards(view["checklist"])

    title, count = st.columns([3, 2], vertical_alignment="bottom")
    title.html("<div class='qa-section'>Second-look checklist</div>")
    status = view.get("checklist_status")
    if status is None:  # format 0.2: the LLM check has not run
        count.caption(f"{len(cards)} of {len(store.CHECKLIST_ITEMS)} items with points")
    else:
        with_points = {item for item, _ in cards}
        kinds = [(status.get(k) or {}).get("status") for k in store.CHECKLIST_ITEMS if k not in with_points]
        not_asked, failed = kinds.count("not_applicable"), kinds.count("error")
        checked = len(store.CHECKLIST_ITEMS) - not_asked - failed
        text = f"{len(cards)} of {checked} checked items have points"
        if not_asked:
            text += f" · {not_asked} not asked"
        if failed:
            text += f" · {failed} not checked (LLM error)"
        count.caption(text)

    answers = {}
    for item, points in cards:
        with st.container(border=True, key=f"cl_card_{item}"):
            name, badge = st.columns([3, 2], vertical_alignment="top")
            name.markdown(f"**{store.CHECKLIST_ITEMS[item]}**")
            badge.markdown(f":gray-badge[{_card_source(item, points)}]")
            # Points with the same question are shown once, with all their passages
            questions: dict[str, list[dict]] = {}
            for p in points:
                questions.setdefault(p["question"], []).append(p)
            for question, qpoints in questions.items():
                st.markdown(question)
                for p in qpoints:
                    if not p["quote"]:
                        continue
                    q, b = st.columns([4, 2], vertical_alignment="center")
                    q.markdown(f"> {p['quote']}")
                    shown = st.session_state.get(_focus_key(cid)) == p["item_id"]
                    b.button("Hide in report" if shown else "Show in report",
                             key=f"focus_btn_{cid}_{p['item_id']}",
                             on_click=_toggle_focus, args=(cid, p["item_id"]))

            react, add = st.columns([3, 2], vertical_alignment="center")
            reaction = react.pills("Your reaction", list(REACTIONS), format_func=REACTIONS.get,
                                   selection_mode="single", label_visibility="collapsed",
                                   key=f"react_{cid}_{item}")
            if add.button("Add as finding", key=f"addfind_{cid}_{item}"):
                _add_finding(cid, what=points[0]["question"])
                st.rerun()
            comment = None
            if reaction == "comment":
                comment = st.text_input("Comment", key=f"comment_{cid}_{item}")
            
            answers[item] = (reaction, comment)

        # Items without a point (B1 5.9). Only items the LLM step actually checked count as "no concern":
    # format 0.2 has no checklist_status (the step did not run); "error" is never shown as "no concern".
    status = view.get("checklist_status")
    if status is None:
        st.info("Checklist not available for this case: the LLM check has not been run.")
    else:
        def names(kind):
            return [label[0].lower() + label[1:] for key, label in store.CHECKLIST_ITEMS.items()
                    if key not in answers and (status.get(key) or {}).get("status") == kind]
        if names("no_concern"):
            st.success("No concern identified: " + ", ".join(names("no_concern")) + ".")
        if names("error"):
            st.warning("Check not available: " + ", ".join(names("error")) + ".")
        if names("not_applicable"):
            st.caption("Not asked for this report: " + ", ".join(names("not_applicable")) + ".")


    # Fixed clinical check, always last and never generated (B1 section 4)
    with st.container(border=True, key="clinical_box"):
        st.markdown("**Clinical check** (fixed, always shown)")
        st.markdown(store.CLINICAL_CHECK_QUESTION)
        st.caption("Images are not available in the demo.")
        cc = st.pills("Your answer", ["checked", "comment"], format_func=lambda a: a.capitalize(),
                      selection_mode="single", label_visibility="collapsed", key=f"clinical_{cid}")
        cc_comment = st.text_input("Comment", key=f"clinical_comment_{cid}") if cc == "comment" else None

    return answers, (cc, cc_comment)


def rules_box() -> None:
    """Rules shown with the panel (B1 sketch)."""
    with st.container(key="rules_box"):
        st.markdown("**Rules shown with the panel**  \n" + "  \n".join(f"• {r}" for r in RULES))


def findings_form(view: dict) -> list[dict]:
    """Findings with lanes and flags (B2, B3). Returns the findings as workflow dicts."""
    cid = view["case_id"]
    ui.section("Findings", "One finding per problem. Each finding goes to the owner of its type.")
    with st.expander("How to choose the finding type"):
        st.markdown(HOW_TO_ASSIGN)
        st.dataframe(
            [{"Finding type": store.LANES[k], "Definition": LANE_HELP[k], "Example": LANE_EXAMPLE[k]}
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
            lane = st.selectbox("Finding type", lanes, format_func=store.LANES.get,
                                index=lanes.index(f["lane"]) if f["lane"] else None,
                                placeholder="Select a finding type from the list", key=f"f_lane_{cid}_{uid}")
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
    ui.section_rule(f"Reveal and decision · {view['case_id']}", f"{_exam_name(view['exam_type'])} · {_date(view['exam_date'])}")
    

    st.html(CHECKLIST_CSS)
    # Report on the left; U1, how-to and the checklist on the right (B1: checklist below U1, above the findings)
    left, right = st.columns([1, 1], gap="large")
    with left:
        reveal(view)
    with right:
        u1_panel()
        with st.expander("How to use the checklist"):
            st.markdown("  \n".join(f"• {r}" for r in RULES))
        answers, (cc, cc_comment) = checklist(view)
        st.caption("Points are questions, not findings. You decide.")
    st.divider()
    findings = findings_form(view)
    st.divider()
    report_panel.render(view)
    st.divider()
    changed, reason = change_reason(view)

    # What is still missing before submitting, in one line (instead of one error at a time)
    n_cards = len(answers)
    n_done = sum(reaction is not None for reaction, _ in answers.values())
    clinical = "answered" if cc else "not answered"
    checklist_text = f"Checklist: {n_done} of {n_cards} cards answered" if n_cards else "No checklist points for this report"
    progress = f"{checklist_text} · Clinical check: {clinical}"
    if n_done == n_cards and cc:
        st.success(f"Ready to submit. {progress}")
    else:
        st.warning(f"Before submitting: {progress}")

    label = "Submit: no issue" if not findings else f"Submit {len(findings)} finding(s)"
    if st.button(label, type="primary"):
        try:
            # One reaction per card, applied to every point of the item (B1 5.2, 5.7)
            for item, (reaction, comment) in answers.items():
                if reaction is None:
                    raise wf.WorkflowError(f"react to every checklist card first: {store.CHECKLIST_ITEMS[item]}")
                for p in case["checklist"]:
                    if p["item"] == item:
                        wf.react_to_checklist(case, reviewer, p["item_id"], reaction, comment)
            if cc is None:
                raise wf.WorkflowError("answer the clinical check first")
            wf.answer_clinical_check(case, reviewer, cc, cc_comment)
            wf.submit_review(case, reviewer, findings, changed, reason)
            store.save_case(case)
            st.session_state.pop(_findings_key(view["case_id"]), None)
            st.session_state["flash"] = f"{view['case_id']} submitted ({ui.status_label(case['status'])}). It is now under \"Submitted by you\"."
            st.rerun()
        except wf.WorkflowError as e:
            st.error(str(e))