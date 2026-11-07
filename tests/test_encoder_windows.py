"""Synthetic tests for tools/encoder_windows.py and tools/windows_pilot_analysis.py (no MIMIC data, no GPU)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def win():
    return load("encoder_windows")


@pytest.fixture(scope="module")
def ana():
    return load("windows_pilot_analysis")


@pytest.mark.parametrize("n, expected", [(1, [0]), (510, [0]), (511, [0, 1]), (765, [0, 255]),
                                         (766, [0, 128, 256]), (1019, [0, 254, 509]), (1020, [0, 255, 510]),
                                         (1021, [0, 170, 341, 511]), (1530, [0, 255, 510, 765, 1020])])
def test_window_starts(win, n, expected):
    assert win.window_starts(n) == expected


@pytest.mark.parametrize("n", range(512, 6000, 7))
def test_overlap_at_least_half_and_no_near_copies(win, n):
    """Starts are at most 255 apart (>= 50 % overlap). From 766 tokens on they are more than 127 apart, so no two
    windows are near copies; below that a report has exactly two windows (unavoidable)."""
    starts = win.window_starts(n)
    gaps = np.diff(starts)
    assert gaps.max() <= 255
    if n >= 766:
        assert gaps.min() >= 128
    else:
        assert len(starts) == 2


@pytest.mark.parametrize("n", [511, 600, 766, 1020, 1021, 2500, 4097, 9999])
def test_windows_cover_every_token_and_fit_the_model(win, n):
    ids = list(range(1000, 1000 + n))
    ws = win.make_windows(ids, cls=1, sep=2)
    assert len(ws) >= 2                                        # a truncated report always has two windows or more
    assert all(len(w) == 512 and w[0] == 1 and w[-1] == 2 for w in ws)
    covered = set().union(*[set(w[1:-1].tolist()) for w in ws])
    assert covered == set(ids)


def test_top2_mean(win):
    logits = np.array([[0.0, 5.0], [3.0, 1.0], [1.0, 4.0]])
    assert np.allclose(win.top2_mean(logits), [2.0, 4.5])     # per outcome, its own two highest windows
    assert np.allclose(win.top2_mean(logits[:1]), [0.0, 5.0])


def test_score_windowed_maps_windows_to_their_report(win):
    """Fake model: the logit of a window is its largest token id; report i holds ids that identify it."""
    rng = np.random.default_rng(0)
    reports = [list(rng.integers(10, 100, size=n)) for n in (520, 900, 1500, 3000)]
    reports[2][700] = 5000                                     # a strong signal in the middle of report 2
    fake = lambda arrays: np.array([[a.max(), -a.max()] for a in arrays], dtype=float)
    out, n_windows = win.score_windowed(reports, fake, cls=1, sep=2, batch=3)
    assert list(out) == ["top2", "max", "meanall"]             # primary rule first
    assert n_windows == sum(len(win.window_starts(len(r))) for r in reports)
    per_report = [np.array([[w.max(), -w.max()] for w in win.make_windows(r, 1, 2)]) for r in reports]
    assert np.allclose(out["top2"], np.vstack([win.top2_mean(l) for l in per_report]))
    assert np.allclose(out["max"], np.vstack([l.max(axis=0) for l in per_report]))
    assert np.allclose(out["meanall"], np.vstack([l.mean(axis=0) for l in per_report]))
    assert out["top2"][2, 0] == 5000                           # two overlapping windows both contain token 700
    assert out["max"][2, 0] == 5000 and out["meanall"][2, 0] < 5000


def test_merge_keeps_other_rows_exactly(win):
    stored = np.arange(30, dtype=np.float32).reshape(10, 3) / 7
    out = win.merge(stored, np.array([2, 5]), np.full((2, 3), -1.0))
    assert np.array_equal(out[[0, 1, 3, 4, 6, 7, 8, 9]], stored[[0, 1, 3, 4, 6, 7, 8, 9]].astype(np.float64))
    assert (out[[2, 5]] == -1).all()


def test_check_rows_mixes_groups_and_is_seeded(win):
    a, b = np.arange(0, 100), np.arange(100, 1000)
    rows = win.check_rows(a, b, seed=3)
    assert len(rows) == 64 and (rows < 100).sum() == 32
    assert np.array_equal(rows, win.check_rows(a, b, seed=3))


def test_bands_partition_the_cohort(ana):
    lengths = np.array([1, 510, 511, 1000, 1001, 2000, 2001, 9000])
    masks = ana.band_masks(lengths)
    total = sum(m.astype(int) for m in masks.values())
    assert (total == 1).all()
    assert masks["<= 510"].tolist() == [True, True, False, False, False, False, False, False]


def test_decision_and_adoption(ana):
    rows = [{"pair": "A - B", "outcome": o, "capacity_%": c, "recall_%_difference": d}
            for o, c, d in [("reference", 3, [0.6, 0.2, 1.0]), ("c1", 3, [1.2, 0.5, 1.9]),
                            ("c3", 3, [1.1, 0.1, 2.0]), ("reference", 10, [-1, -2, 0])]]
    assert ana.decision(rows, "A - B")["ci_entirely_above_0"] is True
    a = ana.adoption(rows, "A - B")
    assert a["candidate"] and a["outcomes_meeting_1_point"] == 2 and a["adopted_by_6i_rule"]
    rows[0]["recall_%_difference"] = [0.6, -0.1, 1.0]
    assert ana.decision(rows, "A - B")["ci_entirely_above_0"] is False
    assert not ana.adoption(rows, "A - B")["adopted_by_6i_rule"]


def test_queue_precision_on_a_hand_case(ana):
    diag = load("encoder_diagnostics")
    _, ft = diag.load_tools()
    n = 500
    fold = (np.arange(n) // 100).astype(np.int8)
    y = np.zeros((n, 3), dtype=np.float32)
    sub = np.zeros(n, dtype=bool)
    score = np.zeros((n, 3))
    for f in range(5):
        b = 100 * f
        score[b:b + 100] = np.arange(100, 0, -1)[:, None]      # first 3 rows form the 3 % queue
        sub[b:b + 2] = True                                    # two of them truncated
        y[b] = 1                                               # one of those is positive
    cohort = SimpleNamespace(n=n, fold=fold, y=y)
    sc = {f: score[fold == f] for f in range(5)}
    rows = ana.queue_precision_rows(ft, diag, cohort, (sc,), sub, ("M",))
    r = next(r for r in rows if r["outcome"] == "reference" and r["capacity_%"] == 3)
    assert r["truncated share of queue_%"] == round(100 * 10 / 15, 2)
    assert r["precision within truncated in queue_%"] == "<10"   # 5 positives: hidden as a small cell


def test_window_count_rows(ana):
    diag = load("encoder_diagnostics")
    _, ft = diag.load_tools()
    n = 500
    fold = (np.arange(n) // 100).astype(np.int8)
    y = np.zeros((n, 3), dtype=np.float32)
    score = np.zeros((n, 3))
    groups = np.array(["1"] * n, dtype=object)
    for f in range(5):
        b = 100 * f
        score[b:b + 100] = np.arange(100, 0, -1)[:, None]      # first 3 rows of each fold form the 3 % queue
        groups[b:b + 3] = ["5+", "5+", "2"]
    cohort = SimpleNamespace(n=n, fold=fold, y=y)
    rows = ana.window_count_rows(ft, diag, cohort, ({f: score[fold == f] for f in range(5)},), groups, ("M",))
    allr = rows[0]
    assert allr["model"] == "all reports" and allr["5+ windows_%"] == 2.0 and allr["1 windows_%"] == 97.0
    r = next(r for r in rows if r["model"] == "M" and r["outcome"] == "reference" and r["capacity_%"] == 3)
    assert r["5+ windows_%"] == round(100 * 10 / 15, 2) and r["2 windows_%"] == "<10"    # 5 reports: hidden
    assert ana.window_group(np.array([1, 2, 4, 5, 9])).tolist() == ["1", "2", "4", "5+", "5+"]
