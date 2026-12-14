"""Round-2 candidates of scripts/20_validation_evaluation.py (amendment 1.9h), on synthetic data."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
spec = importlib.util.spec_from_file_location("validation_eval_r2", ROOT / "scripts" / "20_validation_evaluation.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
from test_validation_evaluation import synthetic  # noqa: E402


def test_round2_candidates_in_tie_rule_order():
    assert [c["name"] for c in V.CANDIDATES] == ["B3", "GBM+text", "RadBERT", "Stacking"]
    assert [c["family"] for c in V.CANDIDATES] == ["B3", "GBM", "ENC", "FUS"]
    files = {c["name"]: c["file"] for c in V.CANDIDATES}
    assert "abf19e48ca06" in files["RadBERT"] and "7f1a0f767292" in files["Stacking"]      # RadBERT final fits
    assert V.ENCODER_NAME == "RadBERT" and V.ENCODER_BASE_MODEL == "radbert"
    assert V.TRAIN_ENC_KEY == "db82039a5c32"                                               # RadBERT CV run


def test_round1_models_are_descriptive_only():
    names = [m["name"] for m in V.DESCRIPTIVE_MODELS]
    assert names == ["ENC", "Stacking (B3 + ENC)"]
    assert all(m["family"] == "descriptive" for m in V.DESCRIPTIVE_MODELS)
    assert {m["file"] for m in V.DESCRIPTIVE_MODELS}.isdisjoint({c["file"] for c in V.CANDIDATES})
    assert [m["name"] for m in V.all_models()][:len(V.CANDIDATES)] == [c["name"] for c in V.CANDIDATES]


def test_a_real_round_needs_amendment_19h():
    assert V.AMENDMENT_MARKERS == ("1.8t", "1.8u", "1.9h")
    assert V.SCRIPT_VERSION == "0.2.0"


def test_a_strong_descriptive_model_is_never_selected():
    y, subject, scores, groups = synthetic(n=6000, n_subjects=1500, seed=21)
    scores = {"B3": scores["B3"], "GBM+text": scores["GBM+text"], "RadBERT": scores["ENC"], "Stacking": scores["Stacking"]}
    scores["ENC"] = y * 5.0                                                       # descriptive, near perfect
    scores["Stacking (B3 + ENC)"] = y * 5.0
    scores[V.DESCRIPTIVE_FUSION] = V.rank_fusion(scores["B3"], scores["RadBERT"])
    prep = V.Prepared(y, subject, scores, groups, V.TIE_SEED, n_selectable=len(V.CANDIDATES))
    res = V.evaluate(prep, 20, 5, log=lambda *_: None)
    out = V.analyse(res, prep, binding=True)
    assert out["selection"]["selected"] in [c["name"] for c in V.CANDIDATES]
    assert out["fairness_guard"]["decision"]["final"] in [c["name"] for c in V.CANDIDATES]
    assert {r["candidate"] for r in out["fairness_guard"]["rows"]} <= {c["name"] for c in V.CANDIDATES}
    rows = V.result_rows(res, prep.names, prep.n_sel)
    assert rows["descriptive_only"] == ["ENC", "Stacking (B3 + ENC)", V.DESCRIPTIVE_FUSION]
    assert {r["candidate"] for r in rows["recall"]} == set(prep.names)            # descriptive models are reported


def test_read_scores_reads_candidates_then_descriptive_models(tmp_path):
    pd = pytest.importorskip("pandas")
    (tmp_path / "scores").mkdir()
    ids = [f"n{i}" for i in range(50)]
    rng = np.random.default_rng(0)
    for m in V.all_models():
        pd.DataFrame({"note_id": ids, **{c: rng.random(50) for c in V.SCORE_COLUMNS}}).to_parquet(
            tmp_path / "scores" / m["file"])
    scores, got = V.read_scores(tmp_path, V.all_models(), expected_n=50)
    assert list(scores) == [m["name"] for m in V.all_models()] and list(got) == ids
