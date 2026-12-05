"""scripts/22_test_scoring.py: names, gates and checks, on synthetic files (no report, label or score is used)."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("test_scoring_t", ROOT / "scripts" / "22_test_scoring.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def test_file_names_map_to_test_files_with_the_same_key():
    parsed = T.parse_file("stacking_final_133ff4e0639e_7f1a0f767292_full_validation.parquet")
    assert parsed == {"prefix": "stacking_final", "order": "133ff4e0639e", "key": "7f1a0f767292"}
    assert T.split_file("b3_final_133ff4e0639e_308acb8807b1_full_validation.parquet", "test") == \
        "b3_final_133ff4e0639e_308acb8807b1_full_test.parquet"
    with pytest.raises(ValueError):
        T.parse_file("b3_final_133ff4e0639e_eab981557773_debug_validation.parquet")


def test_roles_are_the_round2_candidates():
    c = T.candidates()
    assert [c[r]["name"] for r in ("B3", "GBM+text", "encoder", "Stacking")] == ["B3", "GBM+text", "RadBERT", "Stacking"]
    assert c["encoder"]["key"] == "abf19e48ca06" and c["Stacking"]["key"] == "7f1a0f767292"
    assert all(c[r]["order"] == "133ff4e0639e" for r in c)


def test_table_has_the_columns_of_the_validation_files():
    pytest.importorskip("pandas")
    t = T.table_of(["a", "b"], "test", np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]))
    assert list(t.columns) == ["note_id", "split"] + T.V20.SCORE_COLUMNS
    assert set(t["split"]) == {"test"}


def test_compare_accepts_equal_scores_and_stops_on_a_difference(tmp_path):
    pd = pytest.importorskip("pandas")
    ref = T.table_of(["a", "b", "c"], "validation", np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]))
    path = tmp_path / "ref.parquet"
    ref.to_parquet(path, index=False)
    got = ref.iloc[[2, 0]].reset_index(drop=True)
    assert T.compare("B3", got, path) == 0.0
    got.loc[0, "score_c1"] += 0.01
    with pytest.raises(SystemExit):
        T.compare("B3", got, path)
    with pytest.raises(SystemExit):
        T.compare("B3", T.table_of(["zz"], "validation", np.array([[0.1, 0.2, 0.3]])), path)


def _repo(tmp_path):
    def run(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)
    run("init", "-q")
    run("config", "user.email", "t@t")
    run("config", "user.name", "t")
    return run


def test_gate_refuses_without_a_committed_closure(tmp_path):
    run = _repo(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "modelling_protocol.md").write_text("## 6aa. round 2\n")
    run("add", ".")
    run("commit", "-qm", "p")
    with pytest.raises(SystemExit, match="not closed"):
        T.test_gate(tmp_path)
    closure = T.V20.closure_path(tmp_path)
    closure.parent.mkdir(parents=True)
    closure.write_text("{}")
    with pytest.raises(SystemExit, match="Commit"):
        T.test_gate(tmp_path)                                       # exists but not committed


def test_committed_and_unchanged(tmp_path):
    run = _repo(tmp_path)
    (tmp_path / "a.txt").write_text("x")
    assert not T.committed_and_unchanged(["a.txt"], tmp_path)
    run("add", "a.txt")
    run("commit", "-qm", "a")
    assert T.committed_and_unchanged(["a.txt"], tmp_path)
    (tmp_path / "a.txt").write_text("y")
    assert not T.committed_and_unchanged(["a.txt"], tmp_path)


def test_existing_test_file_must_pass_the_checks(tmp_path):
    pytest.importorskip("pandas")
    good = T.table_of(["a", "b"], "test", np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]))
    path = tmp_path / "x_test.parquet"
    good.to_parquet(path, index=False)
    assert len(T.read_existing(path, "test")) == 2
    with pytest.raises(SystemExit):
        T.read_existing(path, "validation")
