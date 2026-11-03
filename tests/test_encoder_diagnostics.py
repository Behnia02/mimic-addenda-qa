"""Synthetic tests for tools/encoder_diagnostics.py (no MIMIC data; run from the repository root with pytest)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tools():
    spec = importlib.util.spec_from_file_location("encoder_diagnostics", REPO_ROOT / "tools" / "encoder_diagnostics.py")
    diag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diag)
    bc, ft = diag.load_tools()
    ft.N_BOOT = 200                    # module constant read by components(); smaller for speed
    return diag, bc, ft


def fake_cohort(n_subjects=3000, reports_per_subject=4, prevalence=0.05, seed=1):
    rng = np.random.default_rng(seed)
    code = np.repeat(np.arange(n_subjects), reports_per_subject)
    n = len(code)
    fold = (code % 5).astype(np.int8)
    y = (rng.random((n, 3)) < [prevalence, prevalence * 0.6, prevalence * 0.4]).astype(np.float32)
    return SimpleNamespace(n=n, fold=fold, y=y, subject_code=code.astype(np.int64), n_subjects=n_subjects,
                           fold_hash="f" * 64, order_hash="o" * 64, subject_hash="s" * 64)


def noisy_scores(cohort, signal, seed):
    rng = np.random.default_rng(seed)
    s = signal * cohort.y + rng.normal(size=cohort.y.shape)
    return {f: s[cohort.fold == f].astype(np.float64) for f in range(5)}


def test_subgroup_recall_uses_the_global_queue(tools):
    """Hand-checkable case: 100 reports per fold, k = 3 at 3 %; tp of a subgroup = its positives among the top 3."""
    diag, bc, ft = tools
    n_per, n = 100, 500
    code = np.arange(n)
    fold = (code // n_per).astype(np.int8)
    y = np.zeros((n, 3), dtype=np.float32)
    score = np.zeros((n, 3))
    sub = np.zeros(n, dtype=bool)
    for f in range(5):
        base = f * n_per
        score[base:base + n_per] = np.arange(n_per, 0, -1)[:, None]      # first report of the fold ranks first
        y[base + 0] = y[base + 1] = y[base + 50] = 1                       # two positives in the top 3, one outside
        sub[base + 1] = sub[base + 50] = True                              # subgroup: one in the queue, one not
    cohort = SimpleNamespace(n=n, fold=fold, y=y, subject_code=code.astype(np.int64), n_subjects=n,
                             fold_hash="f" * 64, order_hash="o" * 64, subject_hash="s" * 64)
    scores = {f: score[fold == f] for f in range(5)}
    comps = diag.fold_components(ft, diag.with_labels(cohort, sub), scores)
    tp, p, rec, _ = diag.pooled_recall(comps)
    assert np.allclose(tp[:, 0], 5)            # one subgroup positive in the top 3 of each of 5 folds
    assert np.allclose(p, 10)                  # two subgroup positives per fold
    assert np.allclose(rec[:, 0], 50)
    assert np.allclose(sum(c["point_k"] for c in comps.values())[:, 0], 15)   # queue unchanged: 3 per fold


def test_subgroups_add_up_and_keep_the_draws(tools):
    diag, bc, ft = tools
    cohort = fake_cohort()
    scores = noisy_scores(cohort, 2.0, 2)
    long = np.random.default_rng(3).random(cohort.n) < 0.3
    whole = diag.fold_components(ft, cohort, scores)
    parts = [diag.fold_components(ft, diag.with_labels(cohort, m), scores) for m in (long, ~long)]
    assert diag.additivity_problems(parts, whole) == []
    assert np.array_equal(cohort.y, fake_cohort().y)        # the original labels are untouched


def test_did_is_zero_for_identical_models(tools):
    diag, bc, ft = tools
    cohort = fake_cohort()
    scores = noisy_scores(cohort, 2.0, 4)
    long = np.random.default_rng(5).random(cohort.n) < 0.3
    t = diag.fold_components(ft, diag.with_labels(cohort, long), scores)
    nt = diag.fold_components(ft, diag.with_labels(cohort, ~long), scores)
    for row in diag.did_rows(t, t, nt, nt, ft.LABELS, ft.CAPACITIES):
        assert row["difference of differences"] == [0.0, 0.0, 0.0]


def test_did_detects_a_loss_on_truncated_reports(tools):
    """ENC = B3 except that truncated positives lose half their signal: the DiD must be negative with CI below 0."""
    diag, bc, ft = tools
    cohort = fake_cohort(n_subjects=6000)
    rng = np.random.default_rng(6)
    long = rng.random(cohort.n) < 0.3
    noise = rng.normal(size=cohort.y.shape)
    b3_all = 3.0 * cohort.y + noise
    enc_all = np.where(long[:, None], 1.5, 3.0) * cohort.y + noise
    b3 = {f: b3_all[cohort.fold == f] for f in range(5)}
    enc = {f: enc_all[cohort.fold == f] for f in range(5)}
    c = {(m, g): diag.fold_components(ft, diag.with_labels(cohort, keep), s)
         for m, s in (("ENC", enc), ("B3", b3)) for g, keep in (("t", long), ("n", ~long))}
    rows = diag.did_rows(c[("ENC", "t")], c[("B3", "t")], c[("ENC", "n")], c[("B3", "n")], ft.LABELS, ft.CAPACITIES)
    ref3 = next(r for r in rows if r["outcome"] == "reference" and r["capacity_%"] == 3)
    est, lo, hi = ref3["difference of differences"]
    assert est < 0 and hi < 0
    assert ref3["folds_did_below_0"] == 5


def test_fusion_is_rank_based_and_symmetric(tools):
    diag, bc, ft = tools
    rng = np.random.default_rng(7)
    a, b = rng.normal(size=(500, 3)), rng.normal(size=(500, 3))
    fused = diag.rank_fusion(a, b)
    assert np.allclose(fused, diag.rank_fusion(np.exp(a), 10 * b - 4))     # monotone transforms do not matter
    assert np.allclose(fused, diag.rank_fusion(b, a))
    same = diag.rank_fusion(a, a)
    assert np.array_equal(np.argsort(-same[:, 0], kind="stable"), np.argsort(-a[:, 0], kind="stable"))


def test_overlap_counts_add_up(tools):
    diag, bc, ft = tools
    cohort = fake_cohort()
    a, b = noisy_scores(cohort, 2.0, 8), noisy_scores(cohort, 2.0, 9)
    long = np.random.default_rng(10).random(cohort.n) < 0.3
    for row in diag.overlap_rows(ft, cohort, a, b, long):
        n = row["_counts"]
        assert n["both"] + n["only_a"] + n["only_b"] + n["neither"] == n["P"]
        assert n["queue_both"] <= n["queue"]
    same = diag.overlap_rows(ft, cohort, a, a, long)
    assert all(r["_counts"]["only_a"] == 0 and r["_counts"]["only_b"] == 0 for r in same)
    assert all(r["queue overlap_%"] == 100.0 for r in same)


def test_small_cells_are_hidden(tools):
    diag, _, _ = tools
    assert diag.count_or_hidden(0) == 0
    assert diag.count_or_hidden(9) == "<10"
    assert diag.count_or_hidden(10) == 10
    assert diag.pct_or_hidden(5, 100) == "<10"
    assert diag.pct_or_hidden(10, 100) == 10.0


def test_encoder_reader_rejects_a_wrong_fold_file(tools, tmp_path):
    import pandas as pd
    diag, bc, ft = tools
    files = []
    for k in range(5):
        f = tmp_path / f"enc_fold{k}.parquet"
        pd.DataFrame({"note_id": [f"n{k}"], "fold": [1 if k == 0 else k], "score_reference": [0.0],
                      "score_c1": [0.0], "score_c3": [0.0]}).to_parquet(f, index=False)
        files.append(f)
    with pytest.raises(SystemExit, match="fold column is not 0"):
        diag.encoder_scores(files, None, bc, ft.LABELS)


def test_token_cache_key_changes_with_the_text(tools, tmp_path):
    import os
    diag, _, ft = tools
    cohort = SimpleNamespace(order_hash="o" * 64)
    f = tmp_path / "text_clean.parquet"
    f.write_bytes(b"version one")
    first = diag.text_key(tmp_path, cohort, ft)
    assert first == diag.text_key(tmp_path, cohort, ft)
    f.write_bytes(b"version two, longer")
    os.utime(f, ns=(1, 1))
    assert diag.text_key(tmp_path, cohort, ft) != first
