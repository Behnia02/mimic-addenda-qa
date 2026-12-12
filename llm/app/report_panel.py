"""Report data panel of screen 3 (B6, section 3): facts about the report and where each comes from.

Reads view["report_data"] (case format 0.3): {variable: {"value", "source", "quote", "reviewer_action"}}.
With the full case and the reviewer (screen 3, status 'revealed') the reviewer can confirm ("Correct")
or correct ("Change") each LLM or flag value, or confirm them all at once ("All correct"). Optional,
one click (B6). Saved with workflow.check_report_data; feeds the Data completeness card on screen 1.
Shown after the blind verdict, below the findings. Not shown on screen 4 (B4).
"""
import re

import streamlit as st

from core import cases as store
from core import workflow as wf

try:
    import ui                      # when run by streamlit (app/ is on the path)
except ImportError:                # when imported as app.report_panel (tests)
    from app import ui

LABELS = {
    "clinical_history": "Clinical history",
    "comparison_status": "Comparison with prior study",
    "contrast_stated": "Contrast, as stated in the report",
    "announced_addendum": "Addendum announced in the report",
    "side_mentions": "Left/right mentions",
    "time_block": "Time of reading",
    "earlier_exams": "Earlier exams of the patient",
    "reporting_radiologist": "Reporting radiologist",
    "trainee_involved": "Trainee involved",
    "workload": "Workload at reading",
    "subspecialty": "Subspecialty of the reader",
    "speech_recognition": "Speech recognition used",
    "contrast_given": "Contrast given",
    "outside_images_arrival": "Arrival of outside images",
}
SOURCE_LABELS = {"llm": "LLM", "flag": "Flag", "rule": "Rule", "system": "System"}
SOURCE_STYLE = {                                   # (background, text), same soft tints as the status badges
    "LLM": ("#E8E5EF", "#574C73"),
    "Flag": ("#F1EADC", "#7A5B2E"),
    "Rule": ("#E5EBF3", "#3E5878"),
    "System": ("#ECEEF1", "#5B6472"),
}
REMOVED_DATES = "Removed dates only"
# A quote made only of de-identification blanks ("___") and joining words, e.g. "___ and ___"
_ONLY_BLANKS = re.compile(r"^(?:[\s,.;:/()\-]|_{2,}|\b(?:and|to|or|from|on|of|dated)\b)*$", re.IGNORECASE)


def _label(key: str) -> str:
    return LABELS.get(key, key.replace("_", " ").capitalize())


def _value(value) -> str:
    """'Yes' / 'No' for flags, numbers as text, 'not_stated' -> 'Not stated'."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, float)):
        return str(value)
    return str(value).replace("_", " ").capitalize()


def _quote(quote: str | None) -> str:
    """The passage, or 'Removed dates only' when de-identification left nothing but blanks."""
    if not quote:
        return ""
    return REMOVED_DATES if "___" in quote and _ONLY_BLANKS.match(quote) else quote


def _check_text(entry: dict) -> str:
    """'Correct', 'Changed to Brief' or '' (not checked yet); '' for rule and system values."""
    act = entry.get("reviewer_action")
    if not act:
        return ""
    return "Correct" if act["action"] == "correct" else f"Changed to {_value(act.get('value'))}"


def _source_style(label: str) -> str:
    bg, fg = SOURCE_STYLE.get(label, ("#EEF1F5", "#4A5568"))
    return f"background:{bg}; color:{fg}; font-weight:600;"


def _check_style(text: str) -> str:
    if text == "Correct":
        return "color:#15803D; font-weight:600;"
    return "color:#7A5B2E; font-weight:600;" if text.startswith("Changed") else ""


def render(view: dict, show_quotes: bool = True, heading: bool = True,
           case: dict | None = None, reviewer: str | None = None) -> None:
    """The panel. Screen 3 (reviewer): with the passages from the report, and with Correct / Change when
    the full case and the reviewer are given. Open case (QA manager): show_quotes=False, so no report
    text is shown there, and heading=False inside its own expander."""
    if heading:
        ui.section("Report data", "Facts about this report and where each comes from.")
    data = view.get("report_data") or {}
    if not data:
        st.caption("No report data for this case.")
        return

    order = [k for k in store.REPORT_DATA_VARIABLES if k in data] + \
            [k for k in data if k not in store.REPORT_DATA_VARIABLES]
    recorded = [k for k in order if (data[k] or {}).get("source") != "not_recorded"]
    missing = [k for k in order if (data[k] or {}).get("source") == "not_recorded"]
    can_check = case is not None and reviewer is not None and case.get("status") == "revealed"
    show_checks = can_check or any((data[k] or {}).get("reviewer_action") for k in recorded)

    if recorded:
        rows = []
        for k in recorded:
            row = {"Variable": _label(k),
                   "Value": _value(data[k].get("value")),
                   "Source": SOURCE_LABELS.get(data[k].get("source"), data[k].get("source") or "")}
            if show_quotes:
                row["Passage in the report"] = _quote(data[k].get("quote"))
            if show_checks:
                row["Your check"] = _check_text(data[k])
            rows.append(row)
        if show_quotes:
            widths = ({"Variable": "22%", "Value": "13%", "Source": "9%", "Passage in the report": "40%",
                       "Your check": "16%"} if show_checks else
                      {"Variable": "26%", "Value": "16%", "Source": "10%", "Passage in the report": "48%"})
        else:
            widths = {"Variable": "45%", "Value": "30%", "Source": "25%"}
        ui.table(rows, styles={"Source": _source_style, "Your check": _check_style}, widths=widths)
    if missing:
        st.caption("Not recorded in this data, which a hospital would need to add: "
                   + ", ".join(_label(k).lower() for k in missing) + ".")
    if can_check:
        _checks(case, reviewer, [k for k in recorded if data[k].get("source") in store.CHECKABLE_SOURCES])


# --- Correct / Change (B6: optional, one click) ---------------------------------------

def _save(case_id: str, reviewer: str, action, message: str) -> None:
    """Apply one check to a fresh copy of the case, save it and show the message after the rerun."""
    full = store.get_case(case_id)
    try:
        action(full)
        store.save_case(full)
        st.session_state["flash"] = message
        st.rerun()
    except wf.WorkflowError as e:
        st.error(str(e))


def _editor(variable: str, current, key: str):
    """Input for the right value, in the type the case format allows for this variable."""
    spec = store.REPORT_DATA_VARIABLES[variable]
    if isinstance(spec, set):
        options = sorted(spec)
        return st.selectbox("Right value", options, format_func=_value, key=key,
                            index=options.index(current) if current in options else None,
                            placeholder="Select the right value")
    if spec is bool:
        choice = st.radio("Right value", ["Yes", "No"], horizontal=True, key=key, index=None)
        return None if choice is None else choice == "Yes"
    if spec is int:
        return int(st.number_input("Right value", min_value=0, step=1, key=key,
                                   value=current if isinstance(current, int) else 0))
    return st.text_input("Right value", key=key, value=current or "").strip() or None


def _checks(case: dict, reviewer: str, variables: list[str]) -> None:
    """Correct / Change per LLM or flag value, and 'All correct' for those not checked yet."""
    if not variables:
        return
    cid, data = case["case_id"], case["report_data"]
    open_ones = [k for k in variables if not data[k].get("reviewer_action")]
    with st.expander(f"Check the LLM and flag values (optional) · {len(variables) - len(open_ones)} "
                     f"of {len(variables)} checked"):
        if open_ones and st.button("All correct", key=f"rd_all_{cid}", type="primary"):
            _save(cid, reviewer, lambda c: wf.confirm_all_report_data(c, reviewer),
                  "Report data confirmed")
        for k in variables:
            entry = data[k]
            name, value = st.columns([3, 2], vertical_alignment="center")
            name.markdown(f"**{_label(k)}:** {_value(entry.get('value')) or '–'}")
            done = _check_text(entry)
            editing_key = f"rd_edit_{cid}_{k}"
            with value, st.container(horizontal=True, horizontal_alignment="right", gap="small"):
                if done:
                    st.caption(done)
                if st.button("Correct", key=f"rd_ok_{cid}_{k}", disabled=done == "Correct"):
                    _save(cid, reviewer, lambda c, k=k: wf.check_report_data(c, reviewer, k, "correct"),
                          f"{_label(k)}: confirmed")
                if st.button("Change", key=f"rd_change_{cid}_{k}"):
                    st.session_state[editing_key] = True
            if st.session_state.get(editing_key):
                new = _editor(k, entry.get("value"), key=f"rd_value_{cid}_{k}")
                if st.button("Save the right value", key=f"rd_save_{cid}_{k}", disabled=new is None):
                    st.session_state[editing_key] = False
                    _save(cid, reviewer, lambda c, k=k, new=new: wf.check_report_data(c, reviewer, k, "change", new),
                          f"{_label(k)}: changed to {_value(new)}")
