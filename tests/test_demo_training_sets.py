"""Training sets of the LLM step: training split only, disjoint, seeded, minimums met, drawn once. Made-up texts."""
import json

import numpy as np
import pandas as pd
import pytest

from _models_synthetic import COLON
from addenda.config import REPO_ROOT
from addenda.demo import training_sets as S
from addenda.demo.enrich import _cases_module


def report(**sections):
    """Sections in the given order, headers built at run time (leak guard)."""
    return "\n\n".join(f"{name.upper()}{COLON} {body}" for name, body in sections.items())


def made_up_pool(n=400, exams=30):
    pool = []
    for k in range(n):
        fired = {"impression_findings"} if k % 2 == 0 else set()
        if k % 10 == 0:
            fired.add("left_right")
        if k % 7 == 0:
            fired.add("comparison")
        pool.append(S.Candidate(f"{1000 + k}-XX-1", f"EXAM{k % exams}", frozenset(fired)))
    return pool


SMALL = (("development", "DEV", 20, {"left_right": 5, "comparison": 5}),
         ("choice", "CHO", 20, {"left_right": 5, "comparison": 5}),
         ("wording", "WRD", 15, {"left_right": 8}))


def test_sets_meet_minimums_and_sizes_and_are_disjoint():
    pool = made_up_pool()
    sets = S.draw_sets(pool, SMALL, seed=1, max_per_exam=0)
    every = [i for idx in sets.values() for i in idx]
    assert len(every) == len(set(every))
    for name, _code, size, minimums in SMALL:
        assert len(sets[name]) == size
        for item, m in minimums.items():
            assert sum(item in pool[i].fired for i in sets[name]) >= m


def test_sets_hold_ordinary_reports_too():
    pool = made_up_pool()
    sets = S.draw_sets(pool, SMALL, seed=1, max_per_exam=0)
    assert any(not pool[i].fired for i in sets["development"])


def test_draw_is_seeded():
    pool = made_up_pool()
    assert S.draw_sets(pool, SMALL, seed=3, max_per_exam=0) == S.draw_sets(pool, SMALL, seed=3, max_per_exam=0)
    assert S.draw_sets(pool, SMALL, seed=3, max_per_exam=0) != S.draw_sets(pool, SMALL, seed=4, max_per_exam=0)


def test_cap_per_exam_name():
    pool = made_up_pool(exams=12)
    sets = S.draw_sets(pool, SMALL, seed=2, max_per_exam=2)
    for idx in sets.values():
        exams = [pool[i].exam for i in idx]
        assert max(exams.count(e) for e in set(exams)) <= 2


def test_minimum_that_cannot_be_met_is_refused():
    with pytest.raises(S.SetsError, match="draw more candidates"):
        S.draw_sets(made_up_pool(), (("development", "DEV", 200, {"left_right": 100}),), seed=1, max_per_exam=0)


def test_minimums_larger_than_the_size_are_refused():
    with pytest.raises(S.SetsError, match="more than the size"):
        S.draw_sets(made_up_pool(), (("development", "DEV", 3, {"left_right": 5}),), seed=1, max_per_exam=0)


def test_one_report_per_patient():
    ids = ["1-XX-1", "1-XX-2", "2-XX-1", "3-XX-1", "3-XX-9"]
    out = S.one_per_subject(ids, np.random.default_rng(0))
    assert sorted(n.split("-")[0] for n in out) == ["1", "2", "3"]


def test_case_is_a_base_case_without_labels_or_context():
    case = S.build_case("DEV", 1, "900-XX-1", "CT CHEST", "A made-up sentence for this test.", "development")
    _cases_module().validate_case(case)
    assert case["schema_version"] == "0.2" and case["data_mode"] == "mimic"
    assert case["selection"]["note_id"] == "900-XX-1" and case["selection"]["source"] == "random"
    assert "ground_truth" not in case and "context" not in case


# --- end to end on made-up files ---------------------------------------------------------------------------------

LEFT_RIGHT = report(findings="Simple cyst in the left kidney.", impression="Simple cyst in the right kidney.")
COMPARISON = report(comparison="Outside films requested.", findings="Normal.", impression="Normal.")
PLAIN = report(findings="The lungs are clear.", impression="No acute process.")
E2E_SPECS = (("development", "DEV", 8, {"left_right": 3, "comparison": 3}),
             ("choice", "CHO", 8, {"left_right": 3, "comparison": 3}),
             ("wording", "WRD", 5, {"left_right": 2}))


def made_up_processed(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    notes, texts, splits = [], [], []
    for k in range(70):
        notes.append(f"{k}-XX-1")
        texts.append(LEFT_RIGHT if k < 10 or k >= 60 else COMPARISON if k < 20 else PLAIN)
        splits.append("train" if k < 50 else "validation" if k < 60 else "test")
    pd.DataFrame({"subject_id": list(range(70)), "split": splits}).to_parquet(processed / "subject_split.parquet")
    pd.DataFrame({"note_id": notes, "main_exam_unknown": [False] * 70, "short_report": [k == 21 for k in range(70)],
                  "main_exam_name": ["CT ABDOMEN"] * 70}).to_parquet(processed / "dataset.parquet")
    pd.DataFrame({"note_id": notes, "text_clean": texts, "cleaning_rule": ["R1"] * 70}).to_parquet(
        processed / "text_clean.parquet")
    return processed


def test_run_end_to_end(tmp_path):
    processed, out_dir = made_up_processed(tmp_path), tmp_path / "out"
    manifest = S.run(processed, out_dir, seed=5, n_candidates=1000, specs=E2E_SPECS, max_per_exam=0,
                     echo=lambda *a: None)
    subjects = []
    for name, _code, size, minimums in E2E_SPECS:
        cases = json.loads((out_dir / f"{name}_cases.json").read_text(encoding="utf-8"))
        assert len(cases) == size == manifest["sets"][name]["cases"]
        for c in cases:
            _cases_module().validate_case(c)
            subjects.append(int(c["selection"]["note_id"].split("-")[0]))
        for item, m in minimums.items():
            assert manifest["sets"][name]["items_fired"][item] >= m
    assert len(subjects) == len(set(subjects))                 # no patient in two sets
    assert all(s < 50 and s != 21 for s in subjects)           # training split only, short report left out
    shown = json.dumps(manifest)
    assert "XX" not in shown and "kidney" not in shown          # no identifier or text in the manifest


def test_drawn_once(tmp_path):
    processed, out_dir = made_up_processed(tmp_path), tmp_path / "out"
    S.run(processed, out_dir, seed=5, n_candidates=1000, specs=E2E_SPECS, max_per_exam=0, echo=lambda *a: None)
    with pytest.raises(S.SetsError, match="drawn once"):
        S.run(processed, out_dir, seed=6, n_candidates=1000, specs=E2E_SPECS, max_per_exam=0, echo=lambda *a: None)


def test_output_inside_the_repository_is_refused(tmp_path):
    inside = REPO_ROOT / "llm" / "should_not_exist_sets"
    with pytest.raises(S.SetsError, match="outside the repository"):
        S.run(tmp_path, inside, echo=lambda *a: None)
    assert not inside.exists()
