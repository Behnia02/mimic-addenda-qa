"""Entry point of the demo app.  Run from the llm/ folder:  streamlit run app/main.py"""
import sys
from pathlib import Path

import streamlit as st

# make "import core..." and "import screen1" work (same trick as tests/conftest.py)
APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent))
sys.path.insert(0, str(APP_DIR))

from core import cases as store  # noqa: E402
import screen1  # noqa: E402
import screen2  # noqa: E402
import screen3  # noqa: E402
import screen4  # noqa: E402

st.set_page_config(page_title="QA Review Copilot", layout="wide")

ROLES = ["QA manager", "Reviewer", "Lane owner"]
REVIEWERS = ["Reviewer A", "Reviewer B", "Reviewer C"]  # demo names, as in the seed and tests (C1, A)

with st.sidebar:
    st.title("QA Review Copilot")
    role = st.radio("Role", ROLES)
    if role == "Reviewer":
        reviewer = st.selectbox("I am", REVIEWERS)
    if role == "Lane owner":
        lane = st.selectbox("Lane", list(store.LANES), format_func=store.LANES.get)
    st.divider()
    if st.button("Reset demo data"):
        store.reset_from_seed()
        st.rerun()

cases = store.load_cases()

if role == "QA manager":
    screen1.render(cases, REVIEWERS)
elif role == "Lane owner":
    screen4.render(cases, lane)
else:
    st.header(f"Reviewer · {reviewer}")
    case_id = screen2.my_cases(cases, reviewer)
    if case_id:
        st.divider()
        case = store.get_case(case_id)
        if case["status"] in {"assigned", "in_review"}:
            screen2.blind_review(case, reviewer)   # screen 2
        elif case["status"] == "revealed":
            screen3.render(case, reviewer)         # screen 3
