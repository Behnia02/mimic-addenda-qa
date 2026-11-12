"""Core modelling modules: folds, metrics, bootstrap, loader, text reader, results writer (synthetic data only)."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from _models_synthetic import make_reports, write_processed
from addenda.models import bootstrap as BT
from addenda.models import data as D
from addenda.models import folds as F
from addenda.models import metrics as M
from addenda.models import results as R


# ---------- folds ----------
def test_fold_assignment_is_deterministic_and_grouped_by_patient():
    subjects = pd.Series(["7", "8", "7", "9", "8"])
    a, b = F.assign_folds(subjects), F.assign_folds(subjects)
    assert a.equals(b)
    assert a["subject_id"].is_unique and set(a["fold"]) <= set(range(5))
    assert F.fold_of("7") == int.from_bytes(hashlib.sha256(b"mimic-radiology-addenda-cv-v1|7").digest()[:8], "big") % 5


def test_fold_hash_ignores_row_order_and_order_hash_does_not():
    s = F.assign_folds([str(i) for i in range(50)])
    assert F.fold_hash(s) == F.fold_hash(s.iloc[::-1])
    assert F.order_hash(["a", "b"]) != F.order_hash(["b", "a"])


def test_fold_file_written_then_checked_and_mismatch_raises(tmp_path):
    s = F.assign_folds([str(i) for i in range(30)])
    path = tmp_path / "cv_folds.parquet"
    assert F.check_or_write_fold_file(path, s, write=False).startswith("fold file not written")
    assert F.check_or_write_fold_file(path, s, write=True) == "fold file written"
    assert "matches" in F.check_or_write_fold_file(path, s, write=False)
    changed = s.copy()
    changed.loc[0, "fold"] = (changed.loc[0, "fold"] + 1) % 5
    with pytest.raises(F.FoldFileMismatch):
        F.check_or_write_fold_file(path, changed, write=False)


# ---------- metrics ----------
def test_fractional_k_counts_the_last_report_with_its_fraction():
    y = np.array([1, 1] + [0] * 48)                 # 50 reports, 3 % -> k = 1.5
    tp, k, positives, n = M.topk_counts(y, np.ones(50), capacities=(0.03,))
    assert k[0] == pytest.approx(1.5) and tp[0] == pytest.approx(1.5) and positives == 2 and n == 50
    y2 = np.array([1, 0, 1] + [0] * 47)
    tp2, _, _, _ = M.topk_counts(y2, np.ones(50), capacities=(0.03,))
    assert tp2[0] == pytest.approx(1.0)


def test_ties_are_broken_by_the_seed_not_by_row_order():
    score = np.zeros(20)
    assert (M.rank_order(score, 1) == M.rank_order(score, 1)).all()
    assert not (M.rank_order(score, 1) == np.arange(20)).all()
    assert not (M.rank_order(score, 1) == M.rank_order(score, 2)).all()


def test_summarise_hides_small_counts_and_pools_folds():
    rows = [{"model": "m", "outcome": "o", "fold": f, "n": 1000, "P": 4, "auprc": 0.1,
             **{f"k@{c}": c * 1000 for c in (0.03, 0.05, 0.1)}, **{f"tp@{c}": 2.0 for c in (0.03, 0.05, 0.1)}} for f in range(2)]
    table = M.summarise(rows)
    assert (table["recall_%"] == "<10").all() and (table["precision_%"] == "<10").all()
    rows = [dict(r, P=40, **{f"tp@{c}": 20.0 for c in (0.03, 0.05, 0.1)}) for r in rows]
    table = M.summarise(rows)
    assert table.loc[table["capacity_%"] == 3, "recall_%"].iloc[0] == 50.0


# ---------- bootstrap ----------
def test_bootstrap_point_equals_pooled_metrics_and_self_difference_is_zero():
    rng = np.random.default_rng(0)
    n = 3000
    y, folds = (rng.random(n) < 0.05).astype(float), rng.integers(0, 5, n)
    subjects = rng.integers(0, 800, n)
    score = y + rng.normal(scale=1.5, size=n)
    codes, n_subjects = BT.subject_codes(subjects)
    rows = M.fold_rows("m", "o", y, score, folds, seed=7)
    pooled_recall = 100 * sum(r["tp@0.03"] for r in rows) / sum(r["P"] for r in rows)
    out = BT.paired_table({"a": score, "b": score}, y, folds, codes, n_subjects, "o", ["a", "b"], [("a", "b")], 50, 7)
    recall3 = [r for r in out if r["metric"] == "recall_%" and r["capacity_%"] == 3][0]
    assert recall3["a"][0] == pytest.approx(round(pooled_recall, 2))
    assert recall3["a - b"] == (0.0, 0.0, 0.0) and recall3["a - b excludes 0"] is False


# ---------- loader ----------
def test_loader_keeps_train_only_excludes_addendum_only_and_aligns_columns(tmp_path):
    frame = make_reports()
    df, versions = D.load_train_cohort(write_processed(tmp_path, frame))
    expected = frame[(frame["split"] == "train") & (frame["addendum_only_report"] == 0)]
    assert len(df) == len(expected) and set(df["note_id"]) == set(expected["note_id"])
    merged = df.merge(frame[["note_id", "lang_hedging", "has_unannounced_unplanned_addendum"]], on="note_id", suffixes=("", "_true"))
    assert (merged["lang_hedging"] == merged["lang_hedging_true"]).all()
    assert (merged["has_unannounced_unplanned_addendum"] == merged["has_unannounced_unplanned_addendum_true"]).all()
    assert "split" not in df.columns and versions["clean.cleaning_rule"] == ["R1"]


def test_loader_refuses_wrong_versions_and_provisional_features(tmp_path):
    frame = make_reports(n=500)
    with pytest.raises(D.CheckFailed, match="rules_version"):
        D.load_train_cohort(write_processed(tmp_path / "a", frame, rules_version="C1-v0"))
    with pytest.raises(D.CheckFailed, match="provisional"):
        D.load_train_cohort(write_processed(tmp_path / "b", frame, provisional=1))


def test_text_reader_returns_each_selected_report_once_in_df_positions(tmp_path):
    frame = make_reports(n=1500)
    folder = write_processed(tmp_path, frame)
    df, _ = D.load_train_cohort(folder)
    reader = D.TextReader(folder / "text_clean.parquet", df["note_id"], "text_clean", batch_size=300)
    mask = np.zeros(len(df), dtype=bool)
    mask[::3] = True
    seen = {}
    for pos, texts in reader.batches(mask):
        for p, t in zip(pos, texts):
            seen[int(p)] = t
    assert sorted(seen) == list(np.flatnonzero(mask))
    truth = frame.set_index("note_id")["text_clean"]
    assert all(seen[p] == truth[df["note_id"].iloc[p]] for p in list(seen)[:50])


# ---------- results writer ----------
def ok_provenance():
    return {"data_tag": "data-v1.1", "data_tag_is_ancestor": True, "clean_tree": True, "check_local_data_returncode": 0}


def test_writer_skips_debug_runs_and_refuses_dirty_trees_and_overwrites(tmp_path):
    path = tmp_path / "x.json"
    kw = dict(settings={}, data_versions={}, fold_hash="f", log=lambda *a: None)
    assert R.write_results(path, {"a": 1.5}, prov=ok_provenance(), debug=True, overwrite=False, **kw) is None
    assert not path.exists()
    with pytest.raises(R.RefusedToWrite):
        R.write_results(path, {}, prov=dict(ok_provenance(), clean_tree=False), debug=False, overwrite=False, **kw)
    R.write_results(path, {"a": 1.5}, prov=ok_provenance(), debug=False, overwrite=False, **kw)
    assert json.loads(path.read_text())["a"] == 1.5 and json.loads(path.read_text())["fold_assignment_sha256"] == "f"
    with pytest.raises(FileExistsError):
        R.write_results(path, {}, prov=ok_provenance(), debug=False, overwrite=False, **kw)
    assert not (tmp_path / "x.json.partial").exists()


def test_dirty_tree_parsing_keeps_an_unstaged_first_line():
    from addenda.models.results import changed_outside
    status = " M results/models/baselines_cv.json\n M src/addenda/x.py\n?? notebooks/a.ipynb\nM  results/ablation_b2.json\n"
    assert changed_outside(status) == ["src/addenda/x.py"]
    assert changed_outside(" M results/a.json\n") == []
