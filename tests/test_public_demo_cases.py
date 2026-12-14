"""Public demo cases (scripts/28_public_demo_cases.py): fixed case lists, illustrative priority, lead cases kept
pending. Made-up reports only."""
import copy
import importlib.util
import json

import numpy as np
import pytest

from addenda.config import REPO_ROOT

spec = importlib.util.spec_from_file_location("public_demo", REPO_ROOT / "scripts" / "28_public_demo_cases.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)
spec27 = importlib.util.spec_from_file_location("public_cases", REPO_ROOT / "scripts" / "27_public_cases.py")
P = importlib.util.module_from_spec(spec27)
spec27.loader.exec_module(P)

COLON = ":"                      # section labels joined at run time (leak guard)
TEXT = f"FINDINGS{COLON} The lungs are clear.\n\nIMPRESSION{COLON} No acute process."


def test_case_lists_are_fixed_and_disjoint():
    assert D.LEAD_CASES == ("IU-193", "IU-198", "IU-200")
    assert len(D.TABLE_CASES) == len(set(D.TABLE_CASES)) == 30
    assert not set(D.TABLE_CASES) & set(D.EXCLUDED)


def test_illustrative_priority_rule():
    scores = [D.illustrative_score(r) for r in (1, 10, 100, 333, 3000)]
    assert scores == sorted(scores, reverse=True) and scores[-1] > 0
    queue, outside = D.illustrative_ranks(30, 3, 6, np.random.default_rng(1))
    capacity = int(D.CAPACITY * D.POOL_SIZE)
    assert queue[:3] == [1, 2, 3] and queue == sorted(queue) and len(set(queue)) == 30
    assert max(queue) <= capacity < min(outside) and max(outside) <= D.POOL_SIZE


def test_finish_puts_lead_cases_back_to_pending(tmp_path):
    base = [P.build_case(k, k, "Chest radiograph", TEXT) for k in (193, 198, 200, 5)]
    seeded = copy.deepcopy(base)
    for case in seeded:
        case["exam_date"] = "2026-12-01"
        case["status"] = "assigned"
        case["assigned_reviewer"] = "Dr. Test"
        case["timestamps"]["assigned_at"] = "2026-12-01T10:00:00+00:00"
        case["history"] = [{"at": "2026-12-01T10:00:00+00:00", "action": "assign", "by": "QA manager",
                            "from": "pending", "to": "assigned"}]
    (tmp_path / "base.json").write_text(json.dumps(base), encoding="utf-8")
    (tmp_path / "seeded.json").write_text(json.dumps(seeded), encoding="utf-8")
    summary = D.finish(tmp_path / "base.json", tmp_path / "seeded.json", echo=lambda *a: None)
    after = {c["case_id"]: c for c in json.loads((tmp_path / "seeded.json").read_text(encoding="utf-8"))}
    assert summary["restored"] == 3
    for cid in D.LEAD_CASES:
        assert after[cid]["status"] == "pending" and after[cid]["assigned_reviewer"] is None
        assert after[cid]["history"] == [] and after[cid]["exam_date"] == "2026-12-01"
    assert after["IU-005"]["status"] == "assigned"


def test_refuses_to_write_inside_the_repository(tmp_path):
    with pytest.raises(SystemExit):
        D._write(REPO_ROOT / "llm" / "should_not_exist.json", [])
    assert not (REPO_ROOT / "llm" / "should_not_exist.json").exists()
