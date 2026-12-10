"""Public demo candidates (scripts/27_public_cases.py): text kept unchanged, sections found, base case valid.
Made-up rows only; header names are built at run time (leak guard)."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from addenda.config import REPO_ROOT
from addenda.demo import gates as G
from addenda.demo.enrich import _cases_module

spec = importlib.util.spec_from_file_location("public_cases", REPO_ROOT / "scripts" / "27_public_cases.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def row(**changes):
    base = {"uid": 1, "image": "Xray Chest PA and Lateral", "indication": "Cough.", "comparison": "None.",
            "findings": "The lungs are clear. Heart size is normal.", "impression": "No acute cardiopulmonary process."}
    base.update(changes)
    return base


def test_text_keeps_every_field_unchanged_and_in_order():
    r = row(findings="  Small left effusion.  ")
    text = P.compose(r)
    for value in ("Xray Chest PA and Lateral", "Cough.", "None.", "Small left effusion.", "No acute"):
        assert value in text
    assert text.index("Cough.") < text.index("Small left effusion.") < text.index("No acute")


def test_missing_fields_are_left_out():
    text = P.compose(row(comparison=float("nan"), indication=""))
    assert "None." not in text and "Cough." not in text


def test_section_rules_find_findings_and_impression():
    spans = G.section_spans(P.compose(row()))
    assert spans.get("findings") and spans.get("impression")


def test_base_case_is_valid_public_mode():
    case = P.build_case(1, 42, "Xray Chest PA and Lateral", P.compose(row()))
    _cases_module().validate_case(case)
    assert case["data_mode"] == "public" and case["case_id"] == "IU-001"
    assert case["selection"]["note_id"] == "IU-42" and "score" not in case["selection"]


def test_choice_is_seeded_and_prefers_rarer_items():
    fired = [frozenset({"impression_findings"})] * 50 + [frozenset({"recommendation"})] * 10
    a = P.choose(fired, 20, 1)
    assert a == P.choose(fired, 20, 1)
    assert sum(bool(fired[i] & set(P.RARER_ITEMS)) for i in a) == 10        # all 10 rarer ones, the rest random
    assert len(set(a)) == 20


def test_run_end_to_end_and_refuses_the_repository(tmp_path):
    csv = tmp_path / "reports.csv"
    pd.DataFrame([row(uid=k, impression=f"No acute process {k}.") for k in range(12)]).to_csv(csv, index=False)
    out = tmp_path / "out" / "candidates.json"
    summary = P.run(csv, out, n=5, echo=lambda *a: None)
    assert summary["candidates"] == 5 and out.exists()
    with pytest.raises(SystemExit):
        P.run(csv, REPO_ROOT / "llm" / "should_not_exist.json", n=5, echo=lambda *a: None)
    assert not (REPO_ROOT / "llm" / "should_not_exist.json").exists()
