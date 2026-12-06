"""Entry point of the demo app.  Run from the llm/ folder:  streamlit run app/main.py"""
import sys
from pathlib import Path

import streamlit as st

# make "import core..." and "import screen1" work (same trick as tests/conftest.py)
APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent))
sys.path.insert(0, str(APP_DIR))

from core import cases as store  # noqa: E402
from core.demo_config import REVIEWERS  # noqa: E402
import screen1  # noqa: E402
import screen2  # noqa: E402
import screen3  # noqa: E402
import screen4  # noqa: E402
import ui  # noqa: E402

st.set_page_config(page_title="Report Review Assistant", layout="wide")

ROLES = ["QA manager", "Reviewer", "Lane owner"]
ROLE_HINTS = ["Dashboard, assignment and lanes", "Blind review and decision", "Act on forwarded findings"]

ui.page_style()

with st.sidebar:
    st.markdown("### Report Review Assistant")
    st.caption("Second-look review of radiology reports")
    role = st.radio("View as", ROLES, captions=ROLE_HINTS)
    if role == "Reviewer":
        reviewer = st.selectbox("Reviewer", REVIEWERS)
    if role == "Lane owner":
        lane = st.selectbox("Lane", list(store.LANES), format_func=store.LANES.get)
    st.divider()
    with st.expander("Demo tools"):
        st.caption("De-identified MIMIC-IV cases. Resetting clears all reviews and moves the dates to the present.")
        if st.button("Reset demo data", width="stretch"):
            store.reset_from_seed()
            st.rerun()

cases = store.load_cases()

if role == "QA manager":
    ui.top_bar("QA manager")
    screen1.render(cases, REVIEWERS)
elif role == "Lane owner":
    ui.top_bar("Lane owner", store.LANES[lane])
    screen4.render(cases, lane)
else:
    ui.top_bar("Reviewer", reviewer)
    case_id = screen2.my_cases(cases, reviewer)
    if case_id:
        st.divider()
        case = store.get_case(case_id)
        if case["status"] in {"assigned", "in_review"}:
            screen2.blind_review(case, reviewer)   # screen 2
        elif case["status"] == "revealed":
            screen3.render(case, reviewer)         # screen 3
