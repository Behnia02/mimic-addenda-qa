"""Synthetic tests for scripts/17_b3_final.py (no MIMIC data; run from the repository root with pytest)."""
from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from addenda.models import data as D
from addenda.models import results as R
from addenda.models import settings as S
from addenda.models import text as T

REPO_ROOT = Path(__file__).resolve().parents[1]
WORDS = [f"w{i}" for i in range(30)]


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def final():
    return load("b3_final", "17_b3_final.py")


class Reader:
    """Same interface as data.TextReader, from an in-memory array."""

    def __init__(self, texts, size=70):
        self.texts, self.size = np.asarray(texts, dtype=object), size

    def batches(self, mask):
        pos = np.flatnonzero(mask)
        for start in range(0, len(pos), self.size):
            part = pos[start:start + self.size]
            yield part, self.texts[part]


def make_frame(n_train=500, n_val=120, seed=0):
    rng = np.random.default_rng(seed)
    n = n_train + n_val
    df = pd.DataFrame({
        "note_id": [f"n{i}" for i in range(n)],
        "main_exam_name": rng.choice(["CT HEAD", "XR CHEST", "MR KNEE"], n),
        "n_regular_exam_lines": rng.integers(1, 4, n),
        "time_block": rng.choice(["night", "day"], n),
        "comparison_category": rng.choice(["none", "pending", "available"], n),
        "age_at_report": rng.uniform(20, 95, n),
        "rel_log_length": rng.normal(size=n),
        "n_core_sections": rng.integers(1, 5, n).astype(float),
        "weak_struct": rng.integers(0, 2, n).astype(float),
        "n_prior_reports": rng.integers(0, 9, n),
    })
    for c in S.LANGUAGE_COLUMNS + S.F5_COLUMNS:
        df[c] = rng.integers(0, 2, n).astype(float)
    texts = [" ".join(rng.choice(WORDS, 12)) for _ in range(n)]
    p = 0.1 + 0.4 * df["weak_struct"].to_numpy()
    ref = (rng.random(n) < p).astype(float)
    df["has_addendum"] = ref
    df["has_unplanned_addendum"] = ref * (rng.random(n) < 0.6)
    df["has_unannounced_unplanned_addendum"] = df["has_unplanned_addendum"] * (rng.random(n) < 0.6)
    # a word that only occurs in positives, so the text matters
    texts = [t + " signal" if r == 1 else t for t, r in zip(texts, ref)]
    is_train = np.arange(n) < n_train
    return df, np.array(texts, dtype=object), is_train


SELECTED = {o: {"use_f5": o != "has_unannounced_unplanned_addendum", "use_f7": False} for o in S.OUTCOMES}


def test_final_fit_equals_cv_code(final):
    """fit_final + score_reports reproduce text.fit_score on the same frame, seed and masks."""
    df, texts, is_train = make_frame()
    df.loc[~is_train, list(S.OUTCOMES)] = np.nan
    reader = Reader(texts)
    c = {o: S.B3_C for o in S.OUTCOMES}
    ref = T.fit_score(df, reader, SELECTED, is_train, final.FINAL_SEED, {"validation": ~is_train}, c, "ref",
                      log=lambda *_: None)["validation"]
    bundle = final.fit_final(df, reader, SELECTED, is_train, final.FINAL_SEED, c, "mine", log=lambda *_: None)
    mine = final.score_reports(bundle, df, reader, SELECTED, ~is_train, "v", log=lambda *_: None)
    for o in S.OUTCOMES:
        assert np.allclose(mine[o], ref[o], atol=1e-9)
        assert mine[o].min() >= 0 and mine[o].max() <= 1 and len(mine[o]) == (~is_train).sum()


def test_saved_model_scores_identically(final, tmp_path):
    df, texts, is_train = make_frame()
    df.loc[~is_train, list(S.OUTCOMES)] = np.nan
    reader = Reader(texts)
    bundle = final.fit_final(df, reader, SELECTED, is_train, final.FINAL_SEED, {o: 1.0 for o in S.OUTCOMES}, "m",
                             log=lambda *_: None)
    final.save_bundle(tmp_path / "m.joblib", bundle)
    assert not (tmp_path / "m.joblib.partial").exists()
    again = joblib.load(tmp_path / "m.joblib")
    a = final.score_reports(bundle, df, reader, SELECTED, ~is_train, "a", log=lambda *_: None)
    b = final.score_reports(again, df, reader, SELECTED, ~is_train, "b", log=lambda *_: None)
    for o in S.OUTCOMES:
        assert np.array_equal(a[o], b[o])


def test_validation_scores_do_not_depend_on_validation_labels(final):
    """Even if validation labels existed in the frame, the fit must ignore them (they are NaN in the real run)."""
    df, texts, is_train = make_frame()
    clean, dirty = df.copy(), df.copy()
    clean.loc[~is_train, list(S.OUTCOMES)] = np.nan
    dirty.loc[~is_train, "has_addendum"] = 1.0                       # all validation reports "positive"
    c = {o: 1.0 for o in S.OUTCOMES}
    out = []
    for frame in (clean, dirty):
        bundle = final.fit_final(frame, Reader(texts), SELECTED, is_train, final.FINAL_SEED, c, "x", log=lambda *_: None)
        out.append(final.score_reports(bundle, frame, Reader(texts), SELECTED, ~is_train, "x", log=lambda *_: None))
    for o in S.OUTCOMES:
        assert np.array_equal(out[0][o], out[1][o])


def test_build_frame_order_and_nan_labels(final):
    df, _, is_train = make_frame(50, 20)
    train, val = df[is_train].reset_index(drop=True), df[~is_train].drop(columns=list(S.OUTCOMES)).reset_index(drop=True)
    both, tr, va = final.build_frame(train, val)
    assert tr[:50].all() and va[50:].all() and len(both) == 70
    assert both.loc[va, "has_addendum"].isna().all() and both.loc[tr, "has_addendum"].notna().all()
    assert list(both["note_id"]) == list(train["note_id"]) + list(val["note_id"])
    assert "_is_train" not in both.columns


def test_read_without_labels_refuses_outcome_column(final, tmp_path):
    ok, bad = tmp_path / "ok.parquet", tmp_path / "bad.parquet"
    pd.DataFrame({"note_id": ["a"], "x": [1]}).to_parquet(ok)
    pd.DataFrame({"note_id": ["a"], "x": [1], "has_unplanned_addendum": [1]}).to_parquet(bad)
    assert list(final.read_without_labels(ok).columns) == ["note_id", "x"]
    with pytest.raises(D.CheckFailed, match="outcome columns"):
        final.read_without_labels(bad)


def test_test_split_is_refused(final, tmp_path):
    with pytest.raises(D.CheckFailed, match="not scored here"):
        final.load_split_features(tmp_path, "test")
    with pytest.raises(D.CheckFailed, match="not scored here"):
        final.run(tmp_path, tmp_path, tmp_path, split="test")
    with pytest.raises(SystemExit):
        final.main(["--split", "test"])


def test_debug_subsample_is_seeded_and_ordered(final):
    val = pd.DataFrame({"note_id": [f"n{i}" for i in range(200)]})
    a, b = final.debug_subsample(val, 0.1), final.debug_subsample(val, 0.1)
    assert a.equals(b) and len(a) == 20
    assert list(a["note_id"]) == sorted(a["note_id"], key=lambda s: int(s[1:]))


def test_parse_args_rejects_bad_fraction(final):
    for bad in ("0", "1", "-0.5"):
        with pytest.raises(SystemExit):
            final.parse_args(["--debug-frac", bad])
    assert final.parse_args([]).debug_frac is None


def git(repo, *args):
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=repo, check=True, capture_output=True)


def test_code_committed_guard(final, tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "addenda").mkdir(parents=True)
    for f in ("scripts/17_b3_final.py", "tests/test_b3_final.py", "src/addenda/a.py"):
        (tmp_path / f).write_text("x = 1\n")
    git(tmp_path, "init", "-q")
    assert final.code_committed(tmp_path) is False                  # untracked
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "c")
    assert final.code_committed(tmp_path) is True
    (tmp_path / "src" / "addenda" / "a.py").write_text("x = 2\n")
    assert final.code_committed(tmp_path) is False                  # package changed
    git(tmp_path, "checkout", "--", "src")
    (tmp_path / "scripts" / "17_b3_final.py").write_text("x = 3\n")
    assert final.code_committed(tmp_path) is False                  # script changed


def test_assert_allowed(final):
    good = {"code_files_committed_and_unchanged": True, "data_tag_is_ancestor": True, "check_local_data_returncode": 0,
            "data_tag": "data-v1.1"}
    final.assert_allowed(good)
    for key, value in (("code_files_committed_and_unchanged", False), ("data_tag_is_ancestor", False),
                       ("check_local_data_returncode", 1)):
        with pytest.raises(R.RefusedToWrite):
            final.assert_allowed({**good, key: value})


def scores_table(ids):
    n = len(ids)
    p = np.linspace(0.01, 0.9, n)
    return pd.DataFrame({"note_id": ids, "split": "validation", "score_reference": p, "score_c1": p / 2, "score_c3": p / 3})


def test_check_scores_file_accepts_good_and_rejects_bad(final, tmp_path):
    ids = np.array([f"n{i}" for i in range(10)])
    f = tmp_path / "s.parquet"
    scores_table(ids).to_parquet(f)
    final.check_scores_file(f, ids)
    cases = {
        "missing report": scores_table(ids[:-1]),
        "other order": scores_table(ids[::-1]),
        "duplicate id": scores_table(np.append(ids[:-1], ids[0])),
        "nan score": scores_table(ids).assign(score_c1=lambda t: t["score_c1"].where(t.index != 3)),
        "score above 1": scores_table(ids).assign(score_c3=lambda t: t["score_c3"] + 1),
        "missing column": scores_table(ids).drop(columns="score_c3"),
    }
    for name, table in cases.items():
        table.to_parquet(f)
        with pytest.raises(RuntimeError):
            final.check_scores_file(f, ids)


def test_check_bundle_requires_same_context(final):
    selected, versions = {"a": {"use_f5": True}}, {"x.y": ["1"]}
    bundle = {"fit_context": {"selected_b2": selected, "data_versions": versions, "fold_hash": "f", "train_order_hash": "t"}}
    final.check_bundle(bundle, selected, versions, "f", "t")
    for args in (({"a": {"use_f5": False}}, versions, "f", "t"), (selected, {"x.y": ["2"]}, "f", "t"),
                 (selected, versions, "g", "t"), (selected, versions, "f", "u")):
        with pytest.raises(RuntimeError, match="other"):
            final.check_bundle(bundle, *args)
    with pytest.raises(RuntimeError):                                  # a model without context is never reused
        final.check_bundle({}, selected, versions, "f", "t")


def write_real_layout(tmp_path, with_outcome_in_features=False):
    """Six patients (2 train, 2 validation, 2 test), two reports each, in the file layout of data.files()."""
    df, texts, _ = make_frame(12, 0)
    df["subject_id"] = np.repeat([f"s{i}" for i in range(6)], 2)
    split = pd.DataFrame({"subject_id": [f"s{i}" for i in range(6)],
                          "split": ["train", "train", "validation", "validation", "test", "test"]})
    f = D.files(tmp_path)
    versions = dict(D.EXPECTED_VERSIONS)
    ids = df["note_id"].to_numpy()
    shuffled = ids[::-1]                                               # other files in another row order
    df[["note_id", "subject_id", "main_exam_name", "n_regular_exam_lines", "age_at_report", "has_addendum",
        "has_unplanned_addendum"]].assign(**versions).to_parquet(f["dataset"])
    split.to_parquet(f["split"])
    addendum_only = np.zeros(12, dtype=int)
    addendum_only[5] = 1                                               # n5: a validation report without regular text
    pd.DataFrame({"note_id": ids, "addendum_only_report": addendum_only, "cleaning_rule": "R1",
                  "text_clean": texts}).to_parquet(f["clean"])
    tf_cols = ["note_id", "rel_log_length", "n_core_sections", "weak_struct"] + S.LANGUAGE_COLUMNS + S.F5_COLUMNS \
        + ["n_prior_reports"]
    tf = df[tf_cols].set_index("note_id").loc[shuffled].reset_index().assign(text_rule="R1", provisional="0")
    if with_outcome_in_features:
        tf["has_addendum"] = 1
    tf.to_parquet(f["text_feat"])
    df[["note_id", "time_block", "comparison_category"]].to_parquet(f["time_feat"])
    df[["note_id", "has_unannounced_unplanned_addendum"]].to_parquet(f["c3"])
    return df


def test_loader_selects_validation_and_aligns_by_note_id(final, tmp_path):
    df = write_real_layout(tmp_path)
    val, versions = final.load_split_features(tmp_path, "validation")
    assert list(val["note_id"]) == ["n4", "n6", "n7"]                  # n5 is addendum-only; dataset order kept
    assert not (set(S.OUTCOMES) & set(val.columns))
    row = val.set_index("note_id")
    base = df.set_index("note_id")
    for n in row.index:                                                # features joined by note_id, not by row order
        assert row.loc[n, "rel_log_length"] == base.loc[n, "rel_log_length"]
        assert row.loc[n, "time_block"] == base.loc[n, "time_block"]
        assert row.loc[n, "n_core_sections"] == base.loc[n, "n_core_sections"]
    assert versions["dataset.rules_version"] == [D.EXPECTED_VERSIONS["rules_version"]]


def test_loader_stops_on_outcome_in_features_and_on_wrong_version(final, tmp_path):
    write_real_layout(tmp_path, with_outcome_in_features=True)
    with pytest.raises(D.CheckFailed, match="outcome columns"):
        final.load_split_features(tmp_path, "validation")
    other = tmp_path / "b"
    other.mkdir()
    write_real_layout(other)
    ds = pd.read_parquet(D.files(other)["dataset"]).assign(rules_version="old")
    ds.to_parquet(D.files(other)["dataset"])
    with pytest.raises(D.CheckFailed, match="rules_version"):
        final.load_split_features(other, "validation")
