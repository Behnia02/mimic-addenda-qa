"""Synthetic tests for scripts/19_stacking_final.py (no MIMIC data, no tokenizer; run from the repository root)."""
from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from addenda.models import results as R

REPO_ROOT = Path(__file__).resolve().parents[1]
LABELS = ("reference", "c1", "c3")


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def final():
    return load("stacking_final", REPO_ROOT / "scripts" / "19_stacking_final.py")


@pytest.fixture(scope="module")
def fs():
    return load("fusion_stacking", REPO_ROOT / "tools" / "fusion_stacking.py")


def make_train(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    fold = np.arange(n) % 5
    latent = rng.normal(size=n)
    truncated = rng.random(n) < 0.2
    y = np.column_stack([(latent + rng.normal(size=n) > 2.0) for _ in range(3)]).astype(float)
    b3 = latent + rng.normal(size=n)
    enc = latent + rng.normal(size=n) + 0.5 * truncated
    members = {f: np.flatnonzero(fold == f) for f in range(5)}
    cols = lambda a: {f: np.column_stack([a[members[f]]] * 3) for f in range(5)}      # noqa: E731
    return cols(b3), cols(enc), truncated, fold, y


def test_weights_have_the_expected_shape_and_sign(final, fs):
    b3, enc, truncated, fold, y = make_train()
    weights = final.fit_weights(fs, b3, enc, truncated, fold, y)
    assert len(weights) == 3
    for intercept, w in weights:
        assert w.shape == (5,) and np.isfinite(w).all() and np.isfinite(intercept)
        assert w[0] > 0 and w[1] > 0                                           # both base scores carry signal
    table = final.weights_table(fs, weights)
    assert [t["outcome"] for t in table] == list(LABELS) and "truncated * x_ENC" in table[0]


def test_fit_equals_the_cv_design_on_all_folds(final, fs):
    """fit_weights is fusion_stacking's fit on the stacked five folds (no extra step, no label from elsewhere)."""
    b3, enc, truncated, fold, y = make_train(1500, 1)
    weights = final.fit_weights(fs, b3, enc, truncated, fold, y)
    members = {f: np.flatnonzero(fold == f) for f in range(5)}
    X = np.vstack([fs.design(fs.rank_feature(b3[f])[:, 0], fs.rank_feature(enc[f])[:, 0], truncated[members[f]])
                   for f in range(5)])
    target = np.concatenate([y[members[f], 0] for f in range(5)])
    intercept, w = fs.fit_logistic(X, target)
    assert np.allclose(weights[0][1], w) and np.isclose(weights[0][0], intercept)


def test_apply_ranks_within_the_split_and_ignores_order(final, fs):
    b3, enc, truncated, fold, y = make_train()
    weights = final.fit_weights(fs, b3, enc, truncated, fold, y)
    rng = np.random.default_rng(3)
    n = 400
    b3_val, enc_val = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    t_val = rng.random(n) < 0.2
    scores = final.apply_weights(fs, weights, b3_val, enc_val, t_val)
    assert scores.shape == (n, 3) and np.isfinite(scores).all()
    order = rng.permutation(n)
    shuffled = final.apply_weights(fs, weights, b3_val[order], enc_val[order], t_val[order])
    assert np.allclose(shuffled, scores[order])                                  # order of the reports does not matter
    manual = fs.design(fs.rank_feature(b3_val)[:, 1], fs.rank_feature(enc_val)[:, 1], t_val) @ weights[1][1] + weights[1][0]
    assert np.allclose(scores[:, 1], manual)
    monotone = final.apply_weights(fs, weights, b3_val * 5 + 2, enc_val, t_val)  # a monotone change of B3 keeps the ranks
    assert np.allclose(monotone, scores)


def test_truncated_flag_changes_the_score_through_the_interactions(final, fs):
    b3, enc, truncated, fold, y = make_train()
    weights = final.fit_weights(fs, b3, enc, truncated, fold, y)
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=(200, 3)), rng.normal(size=(200, 3))
    plain = final.apply_weights(fs, weights, a, b, np.zeros(200, dtype=bool))
    long = final.apply_weights(fs, weights, a, b, np.ones(200, dtype=bool))
    assert not np.allclose(plain, long)


def write_scores(path, ids, split="validation", scale=1.0, seed=0, **changes):
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({"note_id": ids, "split": split})
    for label in LABELS:
        table[f"score_{label}"] = rng.random(len(ids)) * scale
    for column, value in changes.items():
        table[column] = value
    table.to_parquet(path)
    return table


def test_validation_inputs_join_by_note_id_and_check_files(final, tmp_path):
    ids = np.array([f"n{i}" for i in range(50)])
    enc = write_scores(tmp_path / "enc.parquet", ids, seed=1)
    b3 = write_scores(tmp_path / "b3.parquet", ids[::-1], seed=2)                 # other row order
    got, b3_scores, enc_scores = final.validation_inputs(tmp_path / "b3.parquet", tmp_path / "enc.parquet")
    assert list(got) == list(ids)
    assert np.allclose(enc_scores[:, 0], enc["score_reference"])
    assert np.allclose(b3_scores[:, 2], b3.set_index("note_id").loc[ids, "score_c3"])
    got_debug, _, _ = final.validation_inputs(tmp_path / "b3.parquet", tmp_path / "enc.parquet", keep_ids=ids[:10])
    assert list(got_debug) == list(ids[:10])

    write_scores(tmp_path / "b3x.parquet", np.append(ids[:-1], "other"))
    with pytest.raises(final.CheckFailed, match="same reports"):
        final.validation_inputs(tmp_path / "b3x.parquet", tmp_path / "enc.parquet")
    for name, kwargs in {"nan": {"score_c1": np.nan}, "split": {"split": "test"}}.items():
        write_scores(tmp_path / f"{name}.parquet", ids, **kwargs)
        with pytest.raises(final.CheckFailed):
            final.validation_inputs(tmp_path / f"{name}.parquet", tmp_path / "enc.parquet")
    pd.read_parquet(tmp_path / "enc.parquet").drop(columns="score_c3").to_parquet(tmp_path / "cols.parquet")
    with pytest.raises(final.CheckFailed, match="columns"):
        final.read_scores(tmp_path / "cols.parquet")


def test_find_final_needs_exactly_one_file(final, tmp_path):
    scores = tmp_path / "scores"
    scores.mkdir()
    with pytest.raises(final.CheckFailed, match="exactly one"):
        final.find_final(tmp_path, "b3_final", "a" * 64)
    (scores / f"b3_final_{'a' * 12}_k1_full_validation.parquet").write_bytes(b"x")
    (scores / f"b3_final_{'a' * 12}_k1_debug_validation.parquet").write_bytes(b"x")      # debug files never count
    assert final.find_final(tmp_path, "b3_final", "a" * 64).name.endswith("k1_full_validation.parquet")
    (scores / f"b3_final_{'a' * 12}_k2_full_validation.parquet").write_bytes(b"x")
    with pytest.raises(final.CheckFailed, match="exactly one"):
        final.find_final(tmp_path, "b3_final", "a" * 64)


def test_debug_ids_are_seeded_and_a_subset(final):
    ids = np.array([f"n{i}" for i in range(300)])
    a, b = final.debug_ids(ids, 0.1), final.debug_ids(ids, 0.1)
    assert np.array_equal(a, b) and len(a) == 30 and set(a) <= set(ids)


def test_validation_truncated_uses_the_train_routine(final):
    ids = np.array(["a", "b", "c"])

    class Diag:
        def token_lengths(self, processed, cohort, ft, cache):
            assert cohort.n == 3 and list(cohort.position.index) == ["a", "b", "c"] and len(cohort.order_hash) == 64
            return np.array([100, 510, 511])

    ft = SimpleNamespace(MAX_LENGTH=512)
    flags = final.validation_truncated(Diag(), Path("."), ft, ids, Path("."))
    assert list(flags) == [False, False, True]                                    # more than 510 tokens

    class Missing(Diag):
        def token_lengths(self, *args):
            return np.array([100, -1, 3])

    with pytest.raises(final.CheckFailed, match="token lengths"):
        final.validation_truncated(Missing(), Path("."), ft, ids, Path("."))


def git(repo, *args):
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=repo, check=True, capture_output=True)


def test_code_committed_guard(final, tmp_path):
    for f in (*final.GUARDED, "src/addenda/a.py"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("x = 1\n")
    git(tmp_path, "init", "-q")
    assert final.code_committed(tmp_path) is False
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "c")
    assert final.code_committed(tmp_path) is True
    (tmp_path / "tools" / "encoder_diagnostics.py").write_text("x = 2\n")          # an imported tool changed
    assert final.code_committed(tmp_path) is False


def test_assert_allowed_and_arguments(final):
    good = {"code_files_committed_and_unchanged": True, "data_tag_is_ancestor": True, "check_local_data_returncode": 0,
            "data_tag": "data-v1.1"}
    final.assert_allowed(good)
    for key, value in (("code_files_committed_and_unchanged", False), ("data_tag_is_ancestor", False),
                       ("check_local_data_returncode", 1)):
        with pytest.raises(R.RefusedToWrite):
            final.assert_allowed({**good, key: value})
    for bad in ("0", "1", "-1"):
        with pytest.raises(SystemExit):
            final.parse_args(["--debug-frac", bad])
    assert final.parse_args([]).debug_frac is None
