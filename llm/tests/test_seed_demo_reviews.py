"""seed_demo_reviews.py on the synthetic seed with a small plan: runs, cases stay valid, the same seed gives
the same result, it never writes inside the repository, and the workflow clock is restored afterwards."""
import importlib.util
import json
from pathlib import Path

import pytest

from core import cases as store
from core import workflow as wf

LLM_DIR = Path(__file__).resolve().parents[1]
SYNTHETIC = LLM_DIR / "examples" / "demo_cases.json"


def _module():
    spec = importlib.util.spec_from_file_location("seed_demo_reviews", LLM_DIR / "pipeline" / "seed_demo_reviews.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def seed(monkeypatch):
    mod = _module()
    pending = [c for c in json.loads(SYNTHETIC.read_text(encoding="utf-8"))
               if c["status"] == "pending" and c["selection"].get("source") == "queue"]
    if len(pending) < 2:
        pytest.skip("the synthetic seed has fewer than 2 pending queue cases")
    monkeypatch.setattr(mod, "PLAN", {"done": (1, 0), "forwarded": (1, 0)})
    return mod


def test_runs_and_cases_stay_valid(seed, tmp_path):
    out = tmp_path / "seeded.json"
    assert seed.main(["--in", str(SYNTHETIC), "--out", str(out)]) == 0
    cases = json.loads(out.read_text(encoding="utf-8"))
    for c in cases:
        store.validate_case(c)
    simulated = [c for c in cases if c.get("simulated_review")]
    assert sorted(c["status"] for c in simulated) == ["done", "forwarded"]


def test_same_seed_same_result(seed, tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    seed.main(["--in", str(SYNTHETIC), "--out", str(a)])
    seed.main(["--in", str(SYNTHETIC), "--out", str(b)])
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")


def test_refuses_to_write_inside_the_repository(seed):
    with pytest.raises(SystemExit):
        seed.main(["--in", str(SYNTHETIC), "--out", str(LLM_DIR / "seeded.json")])


def test_workflow_clock_is_restored(seed, tmp_path):
    before = wf._now
    seed.main(["--in", str(SYNTHETIC), "--out", str(tmp_path / "seeded.json")])
    assert wf._now is before