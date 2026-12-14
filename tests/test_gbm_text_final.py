"""Synthetic tests for scripts/18_gbm_text_final.py (no MIMIC data; run from the repository root with pytest)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from addenda.models import checkpoints as CK
from addenda.models import data as D
from addenda.models import design as DS
from addenda.models import gbm as G
from addenda.models import settings as S

REPO_ROOT = Path(__file__).resolve().parents[1]

# the choices of results/models/gbm_text_cv.json (fields used by rule A), as read on 2026-11-19
CHOICES = [
    ("reference", 0, 8, 333, 43.88), ("reference", 1, 8, 449, 42.71), ("reference", 2, 1, 216, 44.24),
    ("reference", 3, 6, 344, 44.85), ("reference", 4, 6, 216, 43.2),
    ("c1", 0, 8, 340, 30.0), ("c1", 1, 0, 271, 29.14), ("c1", 2, 8, 273, 30.03), ("c1", 3, 4, 317, 30.61),
    ("c1", 4, 6, 187, 29.31),
    ("c3", 0, 8, 29, 24.22), ("c3", 1, 5, 215, 23.61), ("c3", 2, 9, 204, 24.61), ("c3", 3, 4, 307, 24.16),
    ("c3", 4, 5, 196, 23.45),
]
ROWS = [{"outcome": o, "fold": f, "config": c, "trees_full": t, "inner_recall@3_best": r} for o, f, c, t, r in CHOICES]


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def final():
    return load("gbm_text_final", "18_gbm_text_final.py")


def test_rule_a_numbers_of_the_cv_run(final):
    ref, c1, c3 = (final.rule_a_for(ROWS, label) for label in ("reference", "c1", "c3"))
    assert (ref["config"], ref["trees"], ref["tied"]) == (6, 416, [6, 8])      # 2-2 tie, higher mean inner recall wins
    assert (c1["config"], c1["trees"]) == (8, 341)
    assert (c3["config"], c3["trees"]) == (5, 255)
    assert ref["median_trees_full"] == 333 and c3["median_trees_full"] == 204


def test_rule_a_tie_then_lowest_index_and_rounding(final):
    rows = [{"outcome": "x", "fold": f, "config": c, "trees_full": t, "inner_recall@3_best": 40.0}
            for f, c, t in [(0, 3, 100), (1, 3, 100), (2, 7, 100), (3, 7, 100), (4, 1, 101)]]
    one = final.rule_a_for(rows, "x")
    assert one["config"] == 3                                                    # same mean: lower index
    assert one["trees"] == 125                                                   # 100 x 5/4
    with pytest.raises(D.CheckFailed):
        final.rule_a_for(rows[:4], "x")                                          # a fold is missing


def write_rule_file(path, fold_hash, selected, **changes):
    configs = G.draw_configs()
    choices = [{**r, **configs[r["config"]]} for r in ROWS]
    saved = {"fold_assignment_sha256": fold_hash, "choices": choices,
             "settings": {"variant": "text", "gbm_configs": configs,
                          "selected_b2": {o: selected[o] for o in S.OUTCOMES}}}     # keyed by outcome column, as in the real json
    saved.update(changes)
    path.write_text(json.dumps(saved), encoding="utf-8")


SELECTED = {"has_addendum": {"use_f5": True, "use_f7": False}, "has_unplanned_addendum": {"use_f5": True, "use_f7": False},
            "has_unannounced_unplanned_addendum": {"use_f5": False, "use_f7": False}}


def test_frozen_rule_checks_the_json(final, tmp_path):
    path = tmp_path / "gbm_text_cv.json"
    write_rule_file(path, "fh", SELECTED)
    rule = final.frozen_rule(path, "fh", SELECTED)
    assert rule["has_addendum"]["config"] == 6 and rule["has_addendum"]["params"] == G.draw_configs()[6]
    assert rule["has_unannounced_unplanned_addendum"]["trees"] == 255
    with pytest.raises(D.CheckFailed, match="other folds"):
        final.frozen_rule(path, "other", SELECTED)
    other = {**SELECTED, "has_addendum": {"use_f5": False, "use_f7": False}}
    with pytest.raises(D.CheckFailed, match="selected B2"):
        final.frozen_rule(path, "fh", other)
    write_rule_file(path, "fh", SELECTED, settings={"variant": "structured"})
    with pytest.raises(D.CheckFailed, match="not the GBM\\+text"):
        final.frozen_rule(path, "fh", SELECTED)
    write_rule_file(path, "fh", SELECTED)
    saved = json.loads(path.read_text())
    saved["choices"][0]["num_leaves"] = 999                                      # parameters that do not match the config
    path.write_text(json.dumps(saved))
    with pytest.raises(D.CheckFailed, match="do not match"):
        final.frozen_rule(path, "fh", SELECTED)


def real_rule_file():
    return REPO_ROOT / "results" / "models" / "gbm_text_cv.json"


@pytest.mark.skipif(not real_rule_file().is_file(), reason="results/models/gbm_text_cv.json not in this checkout")
def test_rule_a_on_the_committed_json(final):
    saved = json.loads(real_rule_file().read_text(encoding="utf-8"))
    selected = {o: saved["settings"]["selected_b2"][o] for o in S.OUTCOMES}
    rule = final.frozen_rule(real_rule_file(), saved["fold_assignment_sha256"], selected)
    assert [(rule[o]["config"], rule[o]["trees"]) for o in S.OUTCOMES] == [(6, 416), (8, 341), (5, 255)]


# ------------------------------------------------------------------------------------------ data for the fit

def make_data(n_train=1500, n_val=300, seed=0):
    rng = np.random.default_rng(seed)
    n = n_train + n_val
    df = pd.DataFrame({
        "note_id": [f"n{i}" for i in range(n)],
        "main_exam_name": rng.choice(["CT HEAD", "XR CHEST", "MR KNEE", "US ABD"], n, p=[.4, .3, .2, .1]),
        "n_regular_exam_lines": rng.integers(1, 4, n),
        "time_block": rng.choice(["night", "day"], n),
        "comparison_category": rng.choice(["none", "pending", "available"], n),
        "age_at_report": rng.uniform(20, 95, n),
        "rel_log_length": rng.normal(size=n),
        "n_core_sections": rng.integers(1, 5, n).astype(float),
        "weak_struct": rng.integers(0, 2, n).astype(float),
    })
    for c in S.LANGUAGE_COLUMNS + S.F5_COLUMNS:
        df[c] = rng.integers(0, 2, n).astype(float)
    p = 0.05 + 0.25 * df["weak_struct"].to_numpy()
    ref = (rng.random(n) < p).astype(float)
    df["has_addendum"] = ref
    df["has_unplanned_addendum"] = ref * (rng.random(n) < 0.6)
    df["has_unannounced_unplanned_addendum"] = df["has_unplanned_addendum"] * (rng.random(n) < 0.6)
    train, val = df.iloc[:n_train].reset_index(drop=True), df.iloc[n_train:].drop(columns=list(S.OUTCOMES)).reset_index(drop=True)
    train["fold"] = np.arange(n_train) % S.N_FOLDS
    b3_oof = {o: np.clip(0.02 + 0.5 * train[o].to_numpy() * rng.random(n_train) + 0.05 * rng.random(n_train), 1e-4, .99)
              for o in S.OUTCOMES}
    b3_val = {o: DS.logit(np.clip(0.03 + 0.1 * rng.random(n_val), 1e-4, .99)) for o in S.OUTCOMES}
    return train, val, b3_oof, b3_val


def small_rule(trees=8):
    configs = G.draw_configs()
    return {o: {"config": 0, "params": configs[0], "trees": trees} for o in S.OUTCOMES}


def test_fit_final_scores_and_inputs(final):
    train, val, b3_oof, b3_val = make_data()
    models, scores, levels = final.fit_final(train, val, b3_oof, b3_val, SELECTED, small_rule(), log=lambda *_: None)
    for o in S.OUTCOMES:
        assert len(scores[o]) == len(val) and np.isfinite(scores[o]).all() and 0 <= scores[o].min() <= scores[o].max() <= 1
        assert models[o].n_estimators == 8                                      # trees fixed by rule A, no early stopping
        assert list(models[o].feature_name_)[-2:] == ["b3_logit", "exam_rate_logit"]
    assert "b3_logit" in models["has_addendum"].feature_name_
    assert "marker_announced" in models["has_addendum"].feature_name_            # F5 only where selected ...
    assert "marker_announced" not in models["has_unannounced_unplanned_addendum"].feature_name_   # ... not under c3
    assert levels == G.category_levels(train)


def test_train_text_inputs_are_the_out_of_fold_scores(final):
    train, val, b3_oof, b3_val = make_data()
    rate_train, rate_val = DS.exam_rate_nested(train, val, "has_addendum")
    X = final.make_matrix(train, True, G.category_levels(train), DS.logit(b3_oof["has_addendum"]), rate_train)
    assert np.allclose(X["b3_logit"], DS.logit(b3_oof["has_addendum"]))
    assert np.allclose(X["exam_rate_logit"], rate_train)
    own = train["fold"].to_numpy() == 0                                          # a train row's rate never uses its own fold
    exam = DS.as_category(train["main_exam_name"])
    y = train["has_addendum"].astype(float)
    expected = DS.logit(DS.smoothed_rate(exam[~own], y[~own], exam[own]))
    assert np.allclose(X.loc[own, "exam_rate_logit"], expected)


def test_scores_do_not_depend_on_other_validation_rows_or_labels(final):
    """The validation frame has no outcome; scoring a report alone or with the others gives the same score."""
    train, val, b3_oof, b3_val = make_data()
    assert not (set(S.OUTCOMES) & set(val.columns))
    models, scores, _ = final.fit_final(train, val, b3_oof, b3_val, SELECTED, small_rule(), log=lambda *_: None)
    half = val.iloc[:50].reset_index(drop=True)
    _, scores_half, _ = final.fit_final(train, half, b3_oof, {o: v[:50] for o, v in b3_val.items()}, SELECTED, small_rule(),
                                        log=lambda *_: None)
    for o in S.OUTCOMES:
        assert np.allclose(scores[o][:50], scores_half[o], atol=1e-12)


def test_unseen_exam_in_validation_is_scored(final):
    train, val, b3_oof, b3_val = make_data()
    val.loc[:4, "main_exam_name"] = "NEVER SEEN IN TRAIN"
    _, scores, _ = final.fit_final(train, val, b3_oof, b3_val, SELECTED, small_rule(), log=lambda *_: None)
    assert all(np.isfinite(scores[o]).all() for o in S.OUTCOMES)


# ------------------------------------------------------------------------------------------ B3 inputs

def test_load_b3_oof_and_final_scores(final, tmp_path):
    train, val, _, _ = make_data(200, 30)
    base = CK.run_dir(tmp_path, "baselines", "f" * 64, "o" * 64, S.settings_dict(), False)
    rng = np.random.default_rng(1)
    for k in range(S.N_FOLDS):
        CK.save(base / f"b3_fold{k}.npz", {o: rng.random(int((train["fold"] == k).sum())) for o in S.OUTCOMES})
    oof = final.load_b3_oof(tmp_path, train, "f" * 64, "o" * 64)
    part = CK.load(base / "b3_fold2.npz")
    assert np.array_equal(oof["has_addendum"][train["fold"].to_numpy() == 2], part["has_addendum"])
    CK.save(base / "b3_fold3.npz", {o: np.zeros(3) for o in S.OUTCOMES})            # wrong length
    with pytest.raises(D.CheckFailed, match="b3_fold3"):
        final.load_b3_oof(tmp_path, train, "f" * 64, "o" * 64)

    scores = tmp_path / "scores"
    scores.mkdir()
    table = pd.DataFrame({"note_id": val["note_id"][::-1].to_numpy(), "split": "validation"})
    for label in S.OUTCOMES.values():
        table[f"score_{label}"] = np.linspace(0.01, 0.9, len(table))
    table.to_parquet(scores / f"b3_final_{'o' * 12}_k_full_validation.parquet")
    path = final.find_b3_final(tmp_path, "o" * 64)
    logits = final.b3_validation_logits(path, val["note_id"].to_numpy())             # joined by note_id, not by row order
    expected = DS.logit(table.set_index("note_id").loc[val["note_id"], "score_reference"].to_numpy())
    assert np.allclose(logits["has_addendum"], expected)
    with pytest.raises(D.CheckFailed, match="lacks"):
        final.b3_validation_logits(path, np.append(val["note_id"].to_numpy(), "unknown"))
    table.to_parquet(scores / f"b3_final_{'o' * 12}_k2_full_validation.parquet")
    with pytest.raises(D.CheckFailed, match="exactly one"):
        final.find_b3_final(tmp_path, "o" * 64)


# ------------------------------------------------------------------------------------------ guards

def test_check_bundle_and_split_refusal(final, tmp_path):
    ctx = {"rule_a": {"a": 1}, "selected_b2": {}, "data_versions": {}, "fold_hash": "f", "train_order_hash": "t",
           "lightgbm_version": "x"}
    final.check_bundle({"fit_context": ctx}, ctx)
    with pytest.raises(RuntimeError, match="rule_a"):
        final.check_bundle({"fit_context": {**ctx, "rule_a": {"a": 2}}}, ctx)
    with pytest.raises(RuntimeError):
        final.check_bundle({}, ctx)
    with pytest.raises(D.CheckFailed, match="not scored here"):
        final.run(tmp_path, tmp_path, tmp_path, split="test")
    with pytest.raises(SystemExit):
        final.main(["--split", "test"])
    for bad in ("0", "1", "-1"):
        with pytest.raises(SystemExit):
            final.parse_args(["--debug-frac", bad])


def test_assert_allowed(final):
    from addenda.models import results as R

    good = {"code_files_committed_and_unchanged": True, "data_tag_is_ancestor": True, "check_local_data_returncode": 0,
            "data_tag": "data-v1.1"}
    final.assert_allowed(good)
    for key, value in (("code_files_committed_and_unchanged", False), ("data_tag_is_ancestor", False),
                       ("check_local_data_returncode", 1)):
        with pytest.raises(R.RefusedToWrite):
            final.assert_allowed({**good, key: value})


def test_script_17_offers_what_script_18_uses(final):
    b3f = final.load_script_17()
    for name in ("load_split_features", "debug_subsample", "check_scores_file", "peak_memory_gb"):
        assert callable(getattr(b3f, name)), f"scripts/17_b3_final.py has no {name}: wrong version?"


def test_invalid_scores_are_refused_before_the_logit(final, tmp_path):
    for bad in (np.nan, np.inf, -0.1, 1.5):
        values = np.array([0.1, 0.5, bad])
        with pytest.raises(D.CheckFailed, match="not finite or outside"):
            final.check_probabilities(values, "x")
    final.check_probabilities(np.array([0.0, 0.3, 1.0]), "x")

    train, val, _, _ = make_data(200, 30)
    base = CK.run_dir(tmp_path, "baselines", "f" * 64, "o" * 64, S.settings_dict(), False)
    rng = np.random.default_rng(1)
    for k in range(S.N_FOLDS):
        part = {o: rng.random(int((train["fold"] == k).sum())) for o in S.OUTCOMES}
        if k == 2:
            part["has_unplanned_addendum"][0] = np.inf                                 # corrupted checkpoint
        CK.save(base / f"b3_fold{k}.npz", part)
    with pytest.raises(D.CheckFailed, match="out-of-fold"):
        final.load_b3_oof(tmp_path, train, "f" * 64, "o" * 64)

    table = pd.DataFrame({"note_id": val["note_id"], "split": "validation"})
    for label in S.OUTCOMES.values():
        table[f"score_{label}"] = np.linspace(0.01, 0.9, len(table))
    table.loc[3, "score_c3"] = 2.0                                                      # corrupted final scores
    path = tmp_path / "b3.parquet"
    table.to_parquet(path)
    with pytest.raises(D.CheckFailed, match="score_c3"):
        final.b3_validation_logits(path, val["note_id"].to_numpy())
