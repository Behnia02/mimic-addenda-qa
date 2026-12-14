"""LLM step end to end with a fake model: synthetic seed in, format 0.3 out. No Ollama, no MIMIC text."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from addenda.demo import enrich as E
from addenda.demo import items as I
from addenda.demo import llm_client as C
from addenda.demo import report_data as D

REPO = Path(__file__).resolve().parents[1]
SEED = REPO / "llm" / "examples" / "demo_cases.json"
PASSAGE = re.compile(r"^\[\d+\] \([^)]*\) (.+)$", re.MULTILINE)


def fake_preflight(model, host):
    return {"host": host, "ollama_version": "0.0-test", "model": model, "digest": "sha256:test", "size_bytes": 1}


def result(content):
    return C.ChatResult(content=content, raw=json.dumps(content), prompt_eval_count=10, eval_count=5,
                        total_duration_ns=1, attempts=1, request_sha256="x")


class FakeModel:
    """Answers like a cooperative model: quotes the first passage it was given. Records every prompt."""

    def __init__(self, mode="quote"):
        self.mode, self.prompts = mode, []

    def __call__(self, model, messages, schema, **kw):
        user = messages[-1]["content"]
        self.prompts.append("\n".join(m["content"] for m in messages))
        if self.mode == "fail":
            raise C.TransportError("down")
        if schema in D.SCHEMAS.values():
            body = user.split("Passage:\n", 1)[1].split("\n\nTask:", 1)[0]
            words = body.split()
            value = schema["properties"]["value"]["enum"][0]
            return result({"value": value, "quote": " ".join(words[:2]) if body != "(no passage)" else ""})
        passages = PASSAGE.findall(user)
        if self.mode == "invent":
            quote = "words that are not in the report"
        elif self.mode == "empty":
            return result({"points": []})
        else:
            quote = " ".join(passages[0].split()[:4])
        point = {"quote": quote}
        if schema is I.SCHEMAS["dictation"]:
            m = re.search(r"\b(one|none)\b", passages[0], re.IGNORECASE)
            words = passages[0].split()[:8] if self.mode == "quote" else quote.split()
            point = {"quote": " ".join(words), "word": m.group(1).lower()}
        if schema is I.SCHEMAS["impression_findings"]:
            point["kind"] = "missing_in_impression"
        return result({"points": [point]})


def run(tmp_path, chat, purpose="demo", **kw):
    out = tmp_path / "out.json"
    summary = E.run(SEED, out, "test-model", purpose, chat=chat, preflight=fake_preflight, echo=lambda *a: None,
                    **kw)
    return json.loads(out.read_text(encoding="utf-8")), summary, out


def test_seed_enriched_to_format_03(tmp_path):
    cases, summary, out = run(tmp_path, FakeModel())
    seed = json.loads(SEED.read_text(encoding="utf-8"))
    assert len(cases) == len(seed) == summary["cases"]
    for c in cases:
        assert c["schema_version"] == "0.3" and c["text_source"] == "synthetic"
        assert c["llm_run"]["purpose"] == "demo" and c["llm_run"]["digest"] == "sha256:test"
        assert set(c["checklist_status"]) == {
            "left_right", "dictation", "impression_findings", "hedging", "comparison", "recommendation",
            "communication"}
        assert c["report_data"]["reporting_radiologist"] == {"value": None, "source": "not_recorded", "quote": None,
                                                             "reviewer_action": None}
        for p in c["checklist"]:
            assert c["report_text"][p["span"][0]:p["span"][1]] == p["quote"]
            assert p["question"].endswith("?")
    lr = next(c for c in cases if c["case_id"] == "DEMO-001")
    assert lr["checklist_status"]["left_right"]["status"] == "points"
    assert {p["source"] for p in lr["checklist"] if p["item"] == "left_right"} == {"rule"}
    logs = list((out.parent / "llm_logs").glob("*.jsonl"))
    assert len(logs) == 1 and logs[0].read_text(encoding="utf-8").strip()


def test_input_file_is_not_changed(tmp_path):
    before = SEED.read_bytes()
    run(tmp_path, FakeModel())
    assert SEED.read_bytes() == before


def test_failed_calls_are_errors_never_no_concern(tmp_path):
    cases, summary, _ = run(tmp_path, FakeModel("fail"))
    for c in cases:
        for name, st in c["checklist_status"].items():
            if name in ("left_right", "comparison"):
                assert st["status"] in ("points", "not_applicable")       # rules need no LLM
            else:
                assert st["status"] in ("error", "not_applicable")
                if st["status"] == "error":
                    assert st["reason"] == "transport"
    assert any(k.startswith("error") for k in summary["status"]["impression_findings"])


def test_invented_quotes_are_dropped(tmp_path):
    cases, summary, _ = run(tmp_path, FakeModel("invent"))
    assert all(p["source"] != "llm" for c in cases for p in c["checklist"])
    assert any(k.endswith(":not_found") for k in summary["dropped"])
    for c in cases:
        st = c["checklist_status"]["hedging"]
        assert st["status"] in ("error", "not_applicable")
        if st["status"] == "error":
            assert st["reason"] == "all_points_dropped"


def test_empty_answer_is_no_concern(tmp_path):
    cases, _, _ = run(tmp_path, FakeModel("empty"))
    imp = [c["checklist_status"]["impression_findings"]["status"] for c in cases]
    assert "no_concern" in imp and "points" not in imp


def test_prompts_never_contain_selection_labels_or_context(tmp_path):
    seed = json.loads(SEED.read_text(encoding="utf-8"))
    for c in seed:
        c["selection"]["note_hint"] = "SENTINEL-SELECTION"
        c["ground_truth"] = {"addendum": "SENTINEL-LABEL"}
        c["context"] = {"age_group": "SENTINEL-CONTEXT", "time_block": "Night", "n_prior_reports": 3}
    src = tmp_path / "in.json"
    src.write_text(json.dumps(seed), encoding="utf-8")
    model = FakeModel()
    E.run(src, tmp_path / "out.json", "m", "demo", chat=model, preflight=fake_preflight, echo=lambda *a: None)
    text = "\n".join(model.prompts)
    assert model.prompts and "SENTINEL" not in text
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert out[0]["report_data"]["time_block"]["source"] == "system"      # context used by code only


@pytest.mark.parametrize("problem", ["inside_repo", "same_file", "enriched_input", "mixed_modes", "purpose"])
def test_refusals(tmp_path, problem):
    seed = json.loads(SEED.read_text(encoding="utf-8"))
    src, out, purpose = tmp_path / "in.json", tmp_path / "out.json", "demo"
    if problem == "inside_repo":
        out = REPO / "llm" / "examples" / "should_not_exist.json"
    if problem == "same_file":
        out = src
    if problem == "enriched_input":
        seed[0]["schema_version"] = "0.3"
    if problem == "mixed_modes":
        seed[1]["data_mode"] = "public"
    if problem == "purpose":
        purpose = "thesis"
    src.write_text(json.dumps(seed), encoding="utf-8")
    with pytest.raises((E.EnrichError, Exception)):
        E.run(src, out, "m", purpose, chat=FakeModel(), preflight=fake_preflight, echo=lambda *a: None)
    assert not (REPO / "llm" / "examples" / "should_not_exist.json").exists()


# --- MIMIC checks (made-up identifiers and texts) ----------------------------------------------------------------

def mimic_setup(tmp_path, split="validation", text_override=None, rule="R1"):
    case = json.loads(SEED.read_text(encoding="utf-8"))[0]
    case["data_mode"], case["selection"]["note_id"] = "mimic", "900-XX-1"
    processed = tmp_path / "processed"
    processed.mkdir(parents=True)
    pd.DataFrame({"subject_id": [900], "split": [split]}).to_parquet(processed / "subject_split.parquet")
    pd.DataFrame({"note_id": ["900-XX-1"], "text_clean": [text_override or case["report_text"]],
                  "cleaning_rule": [rule]}).to_parquet(processed / "text_clean.parquet")
    return [case], processed


def test_mimic_demo_accepts_test_reports_and_counts_splits(tmp_path):
    cases, processed = mimic_setup(tmp_path, split="test")
    assert E.check_mimic(cases, processed, "demo") == {"test": 1}


def test_mimic_analysis_refuses_test_reports(tmp_path):
    cases, processed = mimic_setup(tmp_path, split="test")
    with pytest.raises(E.EnrichError, match="validation only"):
        E.check_mimic(cases, processed, "analysis")


def test_mimic_text_must_be_the_cleaned_text(tmp_path):
    cases, processed = mimic_setup(tmp_path, text_override="a different text")
    with pytest.raises(E.EnrichError, match="R1 text"):
        E.check_mimic(cases, processed, "demo")
    cases, processed = mimic_setup(tmp_path / "b", rule="R2")
    with pytest.raises(E.EnrichError, match="not the R1"):
        E.check_mimic(cases, processed, "demo")


def test_mimic_needs_note_ids(tmp_path):
    cases, processed = mimic_setup(tmp_path)
    del cases[0]["selection"]["note_id"]
    with pytest.raises(E.EnrichError):
        E.check_mimic(cases, processed, "demo")


# --- dry run ------------------------------------------------------------------------------------------------------

def test_dry_run_makes_no_call():
    seed = json.loads(SEED.read_text(encoding="utf-8"))
    out = E.dry_run(seed)
    assert out["cases"] == len(seed) and out["llm_calls"] > 0
    assert set(out["items_fired"]) == set(I.SCHEMAS) | {"left_right", "comparison"}
