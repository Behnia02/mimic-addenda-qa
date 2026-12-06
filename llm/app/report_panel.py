"""Report data panel of screen 3 (B6, section 3): facts about the report and where each comes from.

Reads view["report_data"] (case format 0.3): {variable: {"value", "source", "quote", "reviewer_action"}}.
Read-only for now: the "Correct" / "Change" actions need a store function agreed with the case format owner.
Shown after the blind verdict, below the findings. Not shown on screen 4 (B4).
"""
import streamlit as st

from core import cases as store

try:
    import ui                      # when run by streamlit (app/ is on the path)
except ImportError:                # when imported as app.report_panel (tests)
    from app import ui

LABELS = {
    "clinical_history": "Clinical history",
    "comparison_status": "Comparison with prior images",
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


def _source_style(label: str) -> str:
    bg, fg = SOURCE_STYLE.get(label, ("#EEF1F5", "#4A5568"))
    return f"background:{bg}; color:{fg}; font-weight:600;"


def render(view: dict, show_quotes: bool = True, heading: bool = True) -> None:
    """The panel. Screen 3 (reviewer): with the passages from the report. Open case (QA manager):
    show_quotes=False, so no report text is shown there, and heading=False inside its own expander."""
    if heading:
        ui.section("Report data")
        st.caption("Facts about this report and where each one comes from. "
                   "Values read by the LLM come with the passage they rest on.")
    data = view.get("report_data") or {}
    if not data:
        st.caption("No report data for this case.")
        return

    order = [k for k in store.REPORT_DATA_VARIABLES if k in data] + \
            [k for k in data if k not in store.REPORT_DATA_VARIABLES]
    recorded = [k for k in order if (data[k] or {}).get("source") != "not_recorded"]
    missing = [k for k in order if (data[k] or {}).get("source") == "not_recorded"]

    if recorded:
        rows = []
        for k in recorded:
            row = {"Variable": _label(k),
                   "Value": _value(data[k].get("value")),
                   "Source": SOURCE_LABELS.get(data[k].get("source"), data[k].get("source") or "")}
            if show_quotes:
                row["Passage in the report"] = data[k].get("quote") or ""
            rows.append(row)
        widths = ({"Variable": "26%", "Value": "16%", "Source": "10%", "Passage in the report": "48%"}
                  if show_quotes else {"Variable": "45%", "Value": "30%", "Source": "25%"})
        ui.table(rows, styles={"Source": _source_style}, widths=widths)
    if missing:
        st.caption("Not recorded in this data, which a hospital would need to add: "
                   + ", ".join(_label(k).lower() for k in missing) + ".")