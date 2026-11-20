"""Tests of scripts/20_validation_evaluation.py on synthetic data (no real report, label or score is used)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("validation_eval", ROOT / "scripts" / "20_validation_evaluation.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)

CAPS = V.CAPACITIES


def reference_topk(y_sorted, w_sorted):
    """Copy of topk_counts of scripts/14_encoder_finetune.py (the definition the committed results use)."""
    cum_n = np.cumsum(w_sorted, dtype=np.float64)
    cum_tp = np.cumsum(w_sorted * y_sorted, dtype=np.float64)
    n_total = cum_n[-1]
    tp = np.empty(len(CAPS))
    for i, f in enumerate(CAPS):
        k = f * n_total
        j = int(np.searchsorted(cum_n, k, side="left"))
        before_n = cum_n[j - 1] if j > 0 else 0.0
        before_tp = cum_tp[j - 1] if j > 0 else 0.0
        tp[i] = before_tp + (k - before_n) * y_sorted[j]
    return tp, cum_tp[-1]


def synthetic(n=6000, n_subjects=1500, seed=1, weak_group=None):
    rng = np.random.default_rng(seed)
    subject = rng.integers(0, n_subjects, n)
    sex = rng.integers(0, 2, n)
    age = rng.integers(0, 6, n)
    race = rng.integers(0, 6, n)
    base = rng.normal(size=n)
    y = np.column_stack([(base + rng.normal(size=n) > 1.2), (base + rng.normal(size=n) > 1.5),
                         (base + rng.normal(size=n) > 1.8)]).astype(float)
    scores = {}
    for name, noise in (("B3", 1.0), ("GBM+text", 0.8), ("ENC", 0.6), ("Stacking", 0.4)):
        s = np.column_stack([base * 0 + y[:, o] * 1.5 + rng.normal(scale=noise, size=n) for o in range(3)])
        if weak_group is not None and name == "Stacking":
            s[race == weak_group] -= 3.0                   # the candidate misses this group
        scores[name] = s
    groups = {"gender": (sex, ["F", "M"]), "age_group": (age, [str(i) for i in range(6)]),
              "race_group_def": (race, [str(i) for i in range(6)]),
              "language_group_def": (rng.integers(0, 2, n), ["a", "b"]),
              "insurance": (rng.integers(0, 4, n), list("abcd")),
              "marital_status": (rng.integers(0, 6, n), list("abcdef"))}
    return y, subject, scores, groups


def test_point_estimate_equals_reference_topk():
    y, subject, scores, groups = synthetic()
    prep = V.Prepared(y, subject, scores, groups, V.TIE_SEED)
    rec, _ = V.one_pass(prep, np.ones(prep.n))
    for ci, name in enumerate(prep.names):
        for o in range(3):
            order = V.rank_order(scores[name][:, o], V.TIE_SEED)
            tp, p = reference_topk(y[order, o], np.ones(prep.n))
            assert np.allclose(rec[ci, o], 100 * tp / p)


def test_weighted_draw_equals_reference_topk():
    y, subject, scores, groups = synthetic()
    prep = V.Prepared(y, subject, scores, groups, V.TIE_SEED)
    rng = np.random.default_rng(7)
    w_subject = np.bincount(rng.integers(0, prep.n_subjects, prep.n_subjects), minlength=prep.n_subjects)
    w = w_subject[prep.subject_code].astype(float)
    rec, _ = V.one_pass(prep, w)
    for ci, name in enumerate(prep.names):
        for o in range(3):
            order = V.rank_order(scores[name][:, o], V.TIE_SEED)
            tp, p = reference_topk(y[order, o], w[order])
            assert np.allclose(rec[ci, o], 100 * tp / p)


def test_group_recalls_add_up_to_overall():
    y, subject, scores, groups = synthetic()
    prep = V.Prepared(y, subject, scores, groups, V.TIE_SEED)
    rec, grp = V.one_pass(prep, np.ones(prep.n))
    k = V.cap_index(V.GUARD_CAPACITY)
    for ci in range(len(prep.names)):
        for oi, o in enumerate(prep.guard_idx):
            cell = 0
            for col in prep.cols:
                n_levels = len(prep.levels[col])
                tp_sum = (grp[ci, oi, cell:cell + n_levels] / 100 * prep.positives[o][col]).sum()
                assert np.isclose(tp_sum, rec[ci, o, k] / 100 * prep.total_positives[o])
                cell += n_levels


def test_bootstrap_is_deterministic_and_paired():
    y, subject, scores, groups = synthetic(n=2000, n_subjects=500)
    prep = V.Prepared(y, subject, scores, groups, V.TIE_SEED)
    a = V.evaluate(prep, 30, 123, log=lambda *_: None)
    b = V.evaluate(prep, 30, 123, log=lambda *_: None)
    assert np.array_equal(a["boot_rec"], b["boot_rec"])
    assert np.nanmean(a["boot_rec"][:, 3, 0, 2] - a["boot_rec"][:, 0, 0, 2]) > 0       # better scores, same draws


def fake_result(diffs_lo, names=("B3", "GBM+text", "ENC", "Stacking")):
    """Result whose reference recall at 10 % is 50 for B3 and 50 + shift for the others, with controlled spread."""
    n_boot, nc = 400, len(names)
    rng = np.random.default_rng(0)
    point = np.full((nc, 3, 3), 50.0)
    boot = np.full((n_boot, nc, 3, 3), 50.0) + rng.normal(scale=0.05, size=(n_boot, nc, 3, 3))
    for i, shift in enumerate(diffs_lo):
        point[i] += shift
        boot[:, i] += shift
    return {"point_rec": point, "boot_rec": boot, "point_grp": np.zeros((nc, 2, 1)), "boot_grp": np.zeros((n_boot, nc, 2, 1))}


def test_tie_rule_keeps_the_simpler_model_unless_the_interval_is_above_zero():
    names = ["B3", "GBM+text", "ENC", "Stacking"]
    assert V.select(fake_result([0, 0.0, 0.0, 0.0]), names)["selected"] == "B3"
    assert V.select(fake_result([0, 0.0, 3.0, 3.0]), names)["selected"] == "ENC"      # Stacking does not beat ENC
    assert V.select(fake_result([0, 0.0, 3.0, 6.0]), names)["selected"] == "Stacking"
    assert V.select(fake_result([0, 3.0, 0.0, 0.0]), names)["selected"] == "GBM+text"  # ENC/FUS not above GBM


def test_adoption_needs_one_point_and_two_outcomes():
    res = fake_result([0, 0, 0, 2.0])
    assert V.adoption(res, 3)["adopted"] is True
    res = fake_result([0, 0, 0, 0.5])
    assert V.adoption(res, 3)["adopted"] is False
    assert V.adoption(res, 0)["adopted"] is False


def test_guard_flags_a_weak_group_only_when_assessed_and_in_both_outcomes():
    y, subject, scores, groups = synthetic(n=60000, n_subjects=15000, seed=3, weak_group=2)
    prep = V.Prepared(y, subject, scores, groups, V.TIE_SEED)
    res = V.evaluate(prep, 100, 5, log=lambda *_: None)
    rows, failing = V.guard_table(res, prep)
    assert any(r["breach"] for r in rows if r["candidate"] == "Stacking" and r["level"] == "2" and "breach" in r)
    assert failing["Stacking"] == ["race_group_def=2"]
    assert failing["B3"] == []
    assert all(r["group"] in V.GUARD_GROUPS.values() for r in rows)            # descriptive groups are not in the guard


def test_guard_does_not_assess_groups_below_100_positives():
    y, subject, scores, groups = synthetic(n=6000, n_subjects=1500, seed=4)
    prep = V.Prepared(y, subject, scores, groups, V.TIE_SEED)
    res = V.evaluate(prep, 20, 5, log=lambda *_: None)
    rows, _ = V.guard_table(res, prep)
    for r in rows:
        if not r["assessed"]:
            assert "breach" not in r


def test_guard_reports_without_binding_and_falls_back_when_binding():
    y, subject, scores, groups = synthetic(n=60000, n_subjects=15000, seed=3, weak_group=2)
    prep = V.Prepared(y, subject, scores, groups, V.TIE_SEED)
    res = V.evaluate(prep, 100, 5, log=lambda *_: None)
    selected = prep.names.index("Stacking")
    _, failing = V.guard_table(res, prep)
    early = V.final_choice(res, prep, selected, failing, binding=False)
    assert early["final"] == "Stacking" and "not binding" in early["outcome"]
    final = V.final_choice(res, prep, selected, failing, binding=True)
    assert final["final"] != "Stacking" or "no candidate" in final["outcome"]


def test_round_control(tmp_path):
    with pytest.raises(SystemExit):
        V.check_round(0, tmp_path)
    with pytest.raises(SystemExit):
        V.check_round(V.MAX_ROUNDS + 1, tmp_path)
    with pytest.raises(SystemExit):
        V.check_round(2, tmp_path)                                              # round 1 not logged
    V.check_round(1, tmp_path)
    path = V.round_path(1, tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({}))
    with pytest.raises(SystemExit):
        V.check_round(1, tmp_path)                                              # never overwritten
    V.check_round(2, tmp_path)


def test_read_scores_stops_on_different_order_or_nulls(tmp_path):
    pd = pytest.importorskip("pandas")
    (tmp_path / "scores").mkdir()
    cands = ({"name": "A", "family": "A", "file": "a.parquet"}, {"name": "B", "family": "B", "file": "b.parquet"})

    def write(file, ids, nan=False):
        t = pd.DataFrame({"note_id": ids, **{c: np.linspace(0, 1, len(ids)) for c in V.SCORE_COLUMNS}})
        if nan:
            t.loc[0, V.SCORE_COLUMNS[0]] = np.nan
        t.to_parquet(tmp_path / "scores" / file)

    ids = [str(i) for i in range(50)]
    write("a.parquet", ids)
    write("b.parquet", ids)
    scores, got = V.read_scores(tmp_path, cands, expected_n=50)
    assert list(scores) == ["A", "B"] and list(got) == ids
    write("b.parquet", ids[::-1])
    with pytest.raises(SystemExit):
        V.read_scores(tmp_path, cands, expected_n=50)
    write("b.parquet", ids, nan=True)
    with pytest.raises(SystemExit):
        V.read_scores(tmp_path, cands, expected_n=50)
    write("b.parquet", ids)
    with pytest.raises(SystemExit):
        V.read_scores(tmp_path, cands, expected_n=51)
    table = pd.read_parquet(tmp_path / "scores" / "b.parquet")
    table["split"] = "test"
    table.to_parquet(tmp_path / "scores" / "b.parquet")
    with pytest.raises(SystemExit):
        V.read_scores(tmp_path, cands, expected_n=50)


def test_train_point_rates_matches_reference():
    rng = np.random.default_rng(9)
    n = 3000
    fold = rng.integers(0, 5, n)
    y = (rng.random((n, 3)) < 0.1).astype(float)
    per_fold = {f: rng.normal(size=(int((fold == f).sum()), 3)) + y[fold == f] for f in range(5)}
    rates = V.train_point_rates(per_fold, fold, y, 5)
    tp = np.zeros((3, 3))
    p = np.zeros(3)
    for f in range(5):
        member = np.flatnonzero(fold == f)
        for o in range(3):
            order = V.rank_order(per_fold[f][:, o], V.S.SEED + f)
            t, pos = reference_topk(y[member[order], o], np.ones(len(member)))
            tp[o] += t
            p[o] += pos
    assert np.isclose(rates[("reference", 3)][0], 100 * tp[0, 0] / p[0])
    assert np.isclose(rates[("c3", 10)][0], 100 * tp[2, 2] / p[2])


def test_recall_rows_check_reports_differences():
    rates = {("reference", 3): (45.95, 1.0)}
    rows = [{"model": "Stacking", "outcome": "reference", "capacity_%": 3, "recall_%": [45.95, 45.1, 46.7]}]
    assert V.check_recall_rows(rates, rows, "Stacking") == []
    rows[0]["recall_%"][0] = 46.5
    assert V.check_recall_rows(rates, rows, "Stacking")


def test_adoption_gate_returns_to_b3_when_the_selected_candidate_is_not_one_point_better(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(V, "ADOPTION_BINDING", True)

    names = ["B3", "GBM+text", "ENC", "Stacking"]
    prep = SimpleNamespace(names=names, n_sel=4)
    res = fake_result([0, 0, 0, 0.5])                                  # above 0, but not +1 point
    selected = V.select(res, names)["selected_index"]
    assert names[selected] == "Stacking"
    adopted = V.adopted_indices(res, 4)
    assert adopted == {0}
    choice = V.final_choice(res, prep, selected, {n: [] for n in names}, binding=True, adopted=adopted)
    assert choice["selected_by_performance"] == "Stacking" and choice["final"] == "B3"
    assert choice["adoption_changed_the_selection"] is True and choice["guard_passed"] is True
    res = fake_result([0, 0, 0, 2.0])
    assert V.adopted_indices(res, 4) == {0, 3}


def test_guard_fallback_never_returns_a_candidate_that_was_not_adopted(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(V, "ADOPTION_BINDING", True)

    names = ["B3", "GBM+text", "ENC", "Stacking"]
    prep = SimpleNamespace(names=names, n_sel=4)
    res = fake_result([0, 0, 3.0, 3.1])
    failing = {"B3": [], "GBM+text": [], "ENC": [], "Stacking": ["race_group_def=2"]}
    choice = V.final_choice(res, prep, 3, failing, binding=True, adopted={0, 3})     # ENC is not adopted
    assert choice["final"] == "Stacking" and choice["guard_passed"] is False
    assert choice["unresolved_fairness_violations"] == ["race_group_def=2"]
    choice = V.final_choice(res, prep, 3, failing, binding=True, adopted={0, 2, 3})
    assert choice["final"] == "ENC"                                                    # within the interval and passes


def test_closing_the_validation_records_the_last_round_and_stops_later_rounds(tmp_path):
    with pytest.raises(SystemExit):
        V.closing_payload(tmp_path)                                                    # nothing to close yet
    for n in (1, 2):
        path = V.round_path(n, tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"fairness_guard": {"decision": {"final": f"cand{n}"}}, "candidates": []}))
    assert V.last_round(tmp_path) == 2
    payload = V.closing_payload(tmp_path)
    assert payload["closed_after_round"] == 2 and payload["final_decision"]["final"] == "cand2"
    V.check_round(3, tmp_path)                                                         # still open before closing
    V.closure_path(tmp_path).write_text(json.dumps(payload))
    with pytest.raises(SystemExit):
        V.check_round(3, tmp_path)


def test_descriptive_candidate_is_not_part_of_selection_or_guard():
    y, subject, scores, groups = synthetic(n=6000, n_subjects=1500, seed=11)
    scores[V.DESCRIPTIVE_FUSION] = V.rank_fusion(scores["B3"], scores["ENC"])
    prep = V.Prepared(y, subject, scores, groups, V.TIE_SEED, n_selectable=4)
    res = V.evaluate(prep, 20, 5, log=lambda *_: None)
    out = V.analyse(res, prep, binding=True)
    assert V.DESCRIPTIVE_FUSION not in out["fairness_guard"]["failing_groups"]
    assert out["selection"]["selected"] in prep.names[:4]
    assert all(r["candidate"] != V.DESCRIPTIVE_FUSION for r in out["fairness_guard"]["rows"])
    rows = V.result_rows(res, prep.names)
    assert any(r["candidate"] == V.DESCRIPTIVE_FUSION for r in rows["recall"])
    assert V.DESCRIPTIVE_FUSION in rows["descriptive_only"]


def test_adoption_is_only_reported_by_default():
    assert V.ADOPTION_BINDING is False
    res = fake_result([0, 0, 0, 0.5])
    assert V.adopted_indices(res, 4) == {0, 1, 2, 3}                                   # nothing is vetoed
    assert V.adoption(res, 3)["adopted"] is False                                      # but it is reported


def test_auprc_treats_tied_scores_like_scikit_learn():
    pytest.importorskip("sklearn")
    from sklearn.metrics import average_precision_score

    y = np.array([1.0, 0.0, 0.0, 1.0, 0.0])
    score = np.array([0.9, 0.9, 0.5, 0.2, 0.2])                                        # two tied pairs, different labels
    assert np.isclose(V.auprc(y, score), average_precision_score(y, score))
    y, subject, scores, groups = synthetic(n=2000, n_subjects=500, seed=2)
    prep = V.Prepared(y, subject, scores, groups, V.TIE_SEED)
    res = V.evaluate(prep, 5, 1, log=lambda *_: None)
    assert np.isclose(res["point_auprc"][0, 0], average_precision_score(y[:, 0], scores["B3"][:, 0]))


def test_rank_fusion():
    a = np.array([[1.0], [2.0], [3.0]])
    b = np.array([[3.0], [2.0], [1.0]])
    assert np.allclose(V.rank_fusion(a, b), 2 / 3)                    # ranks 1,2,3 and 3,2,1 average to 2 / 3


def test_result_rows_report_every_pair():
    y, subject, scores, groups = synthetic(n=2000, n_subjects=500, seed=6)
    prep = V.Prepared(y, subject, scores, groups, V.TIE_SEED)
    res = V.evaluate(prep, 10, 1, log=lambda *_: None)
    rows = V.result_rows(res, prep.names)["paired_differences"]
    assert len(rows) == 6 * 3 * len(CAPS)                                       # 6 pairs of 4 candidates
    assert {r["pair"] for r in rows} >= {"Stacking - ENC", "Stacking - B3", "ENC - GBM+text", "GBM+text - B3"}


def test_stacking_can_win_without_beating_enc_significantly():
    # the selection compares each candidate with the one selected so far; there is no extra condition against ENC
    names = ["B3", "GBM+text", "ENC", "Stacking"]
    res = fake_result([0, 0.0, 0.1, 0.2])
    out = V.select(res, names)
    assert out["selected"] == "Stacking"
    assert all("also_against_component" not in step for step in out["steps"])
