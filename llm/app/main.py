"""Entry point of the demo app.  Run from the llm/ folder:  streamlit run app/main.py"""
import html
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

st.set_page_config(page_title="Report Review Assistant", layout="wide", initial_sidebar_state="expanded")

ROLES = ["QA manager", "Reviewer", "Finding owner"]
ROLE_HINTS = ["Dashboard and assignment", "Blind review and decision", "Act on forwarded findings"]

def _initials(name: str) -> str:
    """'AJ' for 'Dr. Afonso Joao' (title left out)."""
    parts = [p for p in name.replace(".", " ").split() if p.lower() not in ("dr", "dra", "prof")]
    return "".join(p[0] for p in parts[:2]).upper()


ui.page_style()

# Side bar: product name, the view (role) and the user. In a hospital the role comes from the login;
# in the demo it is switched here.
st.session_state.setdefault("role", ROLES[0])
st.session_state.setdefault("reviewer", REVIEWERS[0])
st.session_state.setdefault("lane", next(iter(store.LANES)))


def _reset_demo() -> None:
    """Runs before the rerun, so the confirmation box can be cleared here."""
    store.reset_from_seed()
    st.session_state["reset_confirm"] = False


current = st.session_state["role"]       # already holds a new choice made in the side bar
name = {"QA manager": "QA manager", "Reviewer": st.session_state["reviewer"],
        "Finding owner": store.LANES[st.session_state["lane"]]}[current]
detail = "Demo user" if current == "QA manager" else current
badge = {"QA manager": "QA", "Reviewer": _initials(st.session_state["reviewer"]), "Finding owner": "FO"}[current]
ui.app_bar(name, detail, badge)

with st.sidebar:
    st.html(ui.profile_html(name, detail, badge))
    st.html("<div class='qa-side-label'>View as (demo only)</div>")
    role = st.radio("View as", ROLES, captions=ROLE_HINTS, key="role", label_visibility="collapsed")
    if role == "Reviewer":
        st.selectbox("Reviewer", REVIEWERS, key="reviewer")
    if role == "Finding owner":
        st.selectbox("Finding type", list(store.LANES), format_func=store.LANES.get, key="lane")
    st.caption("In a hospital, the role comes from the login")
    st.html("<div class='qa-side-label'>Demo data</div>")
    with st.expander("Reset demo data"):
        st.caption("Clears all reviews and moves the dates to the present")
        sure = st.checkbox("Yes, clear all reviews", key="reset_confirm")
        st.button("Reset", width="stretch", disabled=not sure, on_click=_reset_demo)
reviewer, lane = st.session_state["reviewer"], st.session_state["lane"]

cases = store.load_cases()
DATA_TAGS = {"mimic": "Demo · de-identified MIMIC-IV cases",
             "public": "Demo · public Indiana University cases",
             "synthetic": "Demo · synthetic cases"}
ui.DEMO_TAG = DATA_TAGS.get(cases[0].get("data_mode") if cases else "synthetic", "Demo · synthetic cases") + (" · simulated reviews" if any(c.get("simulated_review") for c in cases) else "")


# greeting without numbers: the cards and lists under it already show them
if role == "QA manager":
    ui.top_bar("QA manager", who="QA manager")
    screen1.render(cases, REVIEWERS)
elif role == "Finding owner":
    ui.top_bar("Finding owner", store.LANES[lane], who=store.LANES[lane])
    screen4.render(cases, lane)
else:
    ui.top_bar("Reviewer", reviewer, who=reviewer)
    case_id = screen2.my_cases(cases, reviewer)
    if case_id:
        st.divider()
        case = store.get_case(case_id)
        if case["status"] in {"assigned", "in_review"}:
            screen2.blind_review(case, reviewer)   # screen 2
        elif case["status"] == "revealed":
            screen3.render(case, reviewer)         # screen 3