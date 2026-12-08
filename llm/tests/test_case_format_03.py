"""Case format 0.3 (fields of the LLM step): 0.2 cases stay valid, 0.3 fields are checked, and the internal
fields never reach the reviewer. Synthetic cases only."""
import copy
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core import cases as store

APP = str(Path(__file__).resolve().parents[1] / "app" / "main.py")


@pytest.fixture(autouse=True)
def temp_state(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_STATE_DIR", str(tmp_path))


def seed(case_id="DEMO-001"):
    return copy.deepcopy(next(c for c in store.reset_from_seed() if c["case_id"] == case_id))


def bad(case):
    with pytest.raises(store.CaseFormatError):
        store.validate_case(case)


def status_with(**override):
    st = {k: {"status": "not_applicable", "reason": None, "triggers": []} for k in store.CHECKLIST_ITEMS}
    for k, v in override.items():
        st[k] = {"status": v, "reason": "transport" if v == "error" else None, "triggers": []}
    return st


def enriched(case):
    """A 0.2 case with the five LLM fields, consistent with its checklist."""
    c = copy.deepcopy(case)
    items = {p["item"] for p in c["checklist"]}
    c["schema_version"] = store.ENRICHED_SCHEMA_VERSION
    c["text_source"] = store.TEXT_SOURCE_BY_MODE[c["data_mode"]]
    c["checklist_status"] = status_with(**{i: "points" for i in items})
    c["checklist_dropped"] = []
    c["report_data"] = {}
    c["llm_run"] = {"run_id": "r1", "model": "qwen3:8b", "digest": "abc", "at": "2026-12-06T00:00:00+00:00",
                    "prompt_versions": {}, "purpose": "demo"}
    return c


# --- 0.2 stays valid -------------------------------------------------------------------------------------

def test_seed_is_unchanged_format_02():
    for c in store.reset_from_seed():
        assert c["schema_version"] == "0.2"
        assert not set(store.LLM_FIELDS) & set(c)


def test_02_case_with_an_llm_field_is_refused():
    c = seed()
    c["report_data"] = {}
    bad(c)


def test_unknown_version_refused():
    c = seed()
    c["schema_version"] = "0.4"
    bad(c)


# --- 0.3 --------------------------------------------------------------------------------------------------

def test_enriched_case_is_valid_and_needs_all_fields():
    c = enriched(seed())
    store.validate_case(c)
    for key in store.LLM_FIELDS:
        c2 = copy.deepcopy(c)
        del c2[key]
        bad(c2)


def test_text_source_must_match_the_mode():
    c = enriched(seed())
    c["text_source"] = "text_clean_R1"
    bad(c)


def test_mimic_needs_cleaned_text_and_note_id():
    c = enriched(seed())
    c["data_mode"], c["text_source"] = "mimic", "text_clean_R1"
    bad(c)                                       # no selection.note_id
    c["selection"]["note_id"] = "synthetic-note-1"
    store.validate_case(c)
    c["text_source"] = "synthetic"
    bad(c)


def test_status_must_match_the_points():
    c = enriched(seed("DEMO-001"))               # left/right points
    c["checklist_status"]["left_right"]["status"] = "no_concern"
    bad(c)
    c = enriched(seed("DEMO-001"))
    c["checklist_status"]["hedging"]["status"] = "points"
    bad(c)


def test_status_needs_all_items_and_a_reason_for_errors():
    c = enriched(seed())
    del c["checklist_status"]["hedging"]
    bad(c)
    c = enriched(seed())
    c["checklist_status"]["dictation"] = {"status": "error", "reason": None, "triggers": []}
    bad(c)


def test_dropped_points_need_item_and_reason():
    c = enriched(seed())
    c["checklist_dropped"] = [{"item": "hedging", "reason": "not_found", "quote": "x y"}]
    store.validate_case(c)
    c["checklist_dropped"] = [{"item": "hedging"}]
    bad(c)


def test_span_must_match_the_quote():
    c = enriched(seed("DEMO-001"))
    p = c["checklist"][0]
    start = c["report_text"].index(p["quote"])
    p["span"], p["wording"], p["occurrences"] = [start, start + len(p["quote"])], "template", 1
    store.validate_case(c)
    p["span"] = [start + 1, start + len(p["quote"])]
    bad(c)
    p["span"], p["wording"] = None, "free"
    bad(c)


def test_report_data_values_and_sources():
    c = enriched(seed("DEMO-001"))
    c["report_data"] = {
        "clinical_history": {"value": "brief", "source": "llm", "quote": "Flank pain.", "reviewer_action": None},
        "side_mentions": {"value": 2, "source": "rule", "quote": None, "reviewer_action": None},
        "reporting_radiologist": {"value": None, "source": "not_recorded", "quote": None, "reviewer_action": None},
    }
    store.validate_case(c)
    for var, change in [("clinical_history", {"value": "long"}), ("clinical_history", {"quote": "Chest pain."}),
                        ("side_mentions", {"value": True}), ("reporting_radiologist", {"value": "Dr X"}),
                        ("clinical_history", {"reviewer_action": {"action": "maybe"}})]:
        c2 = copy.deepcopy(c)
        c2["report_data"][var].update(change)
        bad(c2)
    c2 = copy.deepcopy(c)
    c2["report_data"]["unknown_fact"] = {"value": 1, "source": "llm", "quote": None, "reviewer_action": None}
    bad(c2)


def test_llm_run_keys_and_purpose():
    c = enriched(seed())
    del c["llm_run"]["digest"]
    bad(c)
    c = enriched(seed())
    c["llm_run"]["purpose"] = "test"
    bad(c)


def test_u1_needs_text_and_wording():
    c = enriched(seed())
    c["u1"] = {"text": "The text model reacts most to 'comparison'."}
    bad(c)
    c["u1"]["wording"] = "template_fallback"
    store.validate_case(c)


# --- what the screens may see ------------------------------------------------------------------------------

def test_blind_view_has_no_llm_field():
    view = store.blind_view(enriched(seed()))
    assert not set(store.LLM_FIELDS + ("checklist", "u1", "rule_flags", "selection", "ground_truth")) & set(view)


def test_reveal_view_hides_internal_fields():
    c = enriched(seed())
    c["blind_verdict"] = {"option": "no_concern", "what_where": None, "saved_at": "2026-01-01T00:00:00+00:00"}
    view = store.reveal_view(c)
    for hidden in ("selection", "ground_truth", "checklist_dropped", "llm_run"):
        assert hidden not in view
    assert "report_data" in view and "checklist_status" in view


# QA manager (screen 1) is covered by test_app_smoke.py; screens 2 to 4 are the ones that read reveal_view
@pytest.mark.parametrize("role", ["Reviewer", "Finding owner"])
def test_app_opens_with_enriched_cases(tmp_path, role):
    cases = [enriched(c) for c in store.reset_from_seed()]
    (tmp_path / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    assert [c["case_id"] for c in store.load_cases()] == [c["case_id"] for c in cases]
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.radio(key="role").set_value(role).run()
    assert not at.exception
