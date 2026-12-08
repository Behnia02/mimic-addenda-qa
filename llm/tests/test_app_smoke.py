"""Smoke tests for the Streamlit app (start of D14).

1. The app opens without errors in every role.
2. The blind review (screen 2) shows no score, rank, queue/random share,
   rule flags or checklist (workflow section 4, B3).

Synthetic seed cases only. The working copy goes to a temporary folder.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core import cases as store
from core import workflow as wf
from core.demo_config import REVIEWERS

APP = str(Path(__file__).resolve().parents[1] / "app" / "main.py")
CASE = "DEMO-002"  # seed case with a score, a rank, rule flags and a checklist point
REVIEWER = REVIEWERS[0]


@pytest.fixture(autouse=True)
def temp_state(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_STATE_DIR", str(tmp_path))


def _app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=30).run()


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label.startswith(label))


def _all_text(at: AppTest) -> str:
    """Everything the page shows as text, tables and widget labels/options."""
    parts = []
    for kind in ("title", "header", "subheader", "markdown", "caption", "text",
                 "info", "warning", "error", "success"):
        parts += [str(e.value) for e in getattr(at, kind)]
    parts += [h.proto.body for h in at.get("html")]
    parts += [d.value.to_string() for d in at.dataframe]
    for w in list(at.radio) + list(at.selectbox):
        parts.append(str(w.label))
        parts += [str(o) for o in w.options]
    return "\n".join(parts)


@pytest.mark.parametrize("role", ["QA manager", "Reviewer", "Finding owner"])
def test_app_opens_in_every_role(role):
    at = _app()
    at.radio(key="role").set_value(role).run()
    assert not at.exception


def test_blind_review_shows_no_selection_flags_or_checklist():
    case = next(c for c in store.reset_from_seed() if c["case_id"] == CASE)

    # QA manager assigns the case (on screen 1 this is a row click in the table,
    # which AppTest cannot simulate, so the same workflow function is called directly)
    wf.assign_case(case, REVIEWER)
    store.save_case(case)

    at = _app()
    # Reviewer opens it: screen 2
    at.radio(key="role").set_value("Reviewer").run()
    at.selectbox(key="reviewer").set_value(REVIEWER).run()
    at.selectbox(key="reviewer_case").set_value(CASE).run()
    _button(at, "Start blind review").click().run()
    assert not at.exception
    assert any("Blind review" in h.proto.body for h in at.get("html"))

    text = _all_text(at)
    sel = case["selection"]
    forbidden = [
        f"{sel['score']:.3f}", str(sel["score"]),   # score
        "Rank", "Score",                            # rank / score columns
        "queue", "random",                          # queue or random share (any case)
        *case["rule_flags"],                        # rule flags
        *(i["question"] for i in case["checklist"]),  # checklist
        "Suggestion",                               # lane suggestions from flags
        "Why in the queue",                         # U1
    ]
    shown = [f for f in forbidden if f.lower() in text.lower()]
    assert not shown, f"screen 2 reveals: {shown}"
