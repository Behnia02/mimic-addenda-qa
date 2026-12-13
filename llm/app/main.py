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

st.set_page_config(page_title="Report Review Assistant", layout="wide", initial_sidebar_state="collapsed")

ROLES = ["QA manager", "Reviewer", "Finding owner"]
ROLE_HINTS = ["Dashboard and assignment", "Blind review and decision", "Act on forwarded findings"]

PROFILE_CSS = """<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {display:none;}
.st-key-profile_row {margin-bottom:-0.4rem; align-items:center;}
.qa-who {text-align:right; line-height:1.25; font-size:0.78rem; color:#6B7280;}
.qa-who b {display:block; font-size:0.9rem; color:#1F3A5F;}
.st-key-profile_menu button {width:2.6rem; min-width:2.6rem; height:2.6rem; min-height:2.6rem; padding:0;
  border-radius:50%; background:#1F3A5F; border:none; box-shadow:0 1px 4px rgba(31,58,95,0.35);}
.st-key-profile_menu button:hover {background:#2B4A73; border:none;}
.st-key-profile_menu button p {color:#fff; font-weight:700; font-size:0.85rem; margin:0;
  overflow:visible; text-overflow:clip; white-space:nowrap;}
.st-key-profile_menu button svg,
.st-key-profile_menu button [data-testid="stIconMaterial"] {display:none;} .st-key-profile_menu [data-testid="stPopoverButton"], .st-key-profile_menu [data-testid="stPopoverButton"] > div, .st-key-profile_menu [data-testid="stPopoverButton"] > div > div:first-child {justify-content:center !important; flex:none !important; width:100% !important;} .st-key-profile_menu [data-testid="stPopoverButton"] p {text-align:center !important;} .st-key-profile_menu [data-testid="stPopoverButton"], .st-key-profile_menu [data-testid="stPopoverButton"] > div, .st-key-profile_menu [data-testid="stPopoverButton"] > div > div:first-child {justify-content:center !important; flex:none !important; width:100% !important;} .st-key-profile_menu [data-testid="stPopoverButton"] p {text-align:center !important;}
</style>"""


def _initials(name: str) -> str:
    """'AJ' for 'Dr. Afonso Joao' (title left out)."""
    parts = [p for p in name.replace(".", " ").split() if p.lower() not in ("dr", "dra", "prof")]
    return "".join(p[0] for p in parts[:2]).upper()


ui.page_style()
st.html(PROFILE_CSS)

# Profile menu, top right. In a hospital the role comes from the login; in the demo it is switched here.
st.session_state.setdefault("role", ROLES[0])
st.session_state.setdefault("reviewer", REVIEWERS[0])
st.session_state.setdefault("lane", next(iter(store.LANES)))
current = st.session_state["role"]
name = {"QA manager": "QA manager", "Reviewer": st.session_state["reviewer"],
        "Finding owner": store.LANES[st.session_state["lane"]]}[current]
detail = "Demo user" if current == "QA manager" else current
badge = {"QA manager": "QA", "Reviewer": _initials(st.session_state["reviewer"]), "Finding owner": "FO"}[current]

def _reset_demo() -> None:
    """Runs before the rerun, so the confirmation box can be cleared here."""
    store.reset_from_seed()
    st.session_state["reset_confirm"] = False


with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center",
                  gap="small", key="profile_row"):
    st.html(f"<div class='qa-who'><b>{html.escape(name)}</b>{html.escape(detail)}</div>")
    with st.popover(badge, key="profile_menu"):
        st.markdown("**Switch role (demo only)**")
        st.caption("In a hospital, the role comes from the login.")
        role = st.radio("View as", ROLES, captions=ROLE_HINTS, key="role", label_visibility="collapsed")
        if role == "Reviewer":
            st.selectbox("Reviewer", REVIEWERS, key="reviewer")
        if role == "Finding owner":
            st.selectbox("Finding type", list(store.LANES), format_func=store.LANES.get, key="lane")
        st.divider()
        with st.expander("Reset demo data"):
            st.caption("Clears all reviews and moves the dates to the present.")
            sure = st.checkbox("Yes, clear all reviews", key="reset_confirm")
            st.button("Reset", width="stretch", disabled=not sure, on_click=_reset_demo)
reviewer, lane = st.session_state["reviewer"], st.session_state["lane"]

cases = store.load_cases()
DATA_TAGS = {"mimic": "Demo · de-identified MIMIC-IV cases",
             "public": "Demo · public Indiana University cases",
             "synthetic": "Demo · synthetic cases"}
ui.DEMO_TAG = DATA_TAGS.get(cases[0].get("data_mode") if cases else "synthetic", "Demo · synthetic cases") + (" · simulated reviews" if any(c.get("simulated_review") for c in cases) else "")

if role == "QA manager":
    ui.top_bar("QA manager")
    screen1.render(cases, REVIEWERS)
elif role == "Finding owner":
    ui.top_bar("Finding owner", store.LANES[lane])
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