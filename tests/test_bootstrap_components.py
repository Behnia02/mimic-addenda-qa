"""Synthetic tests for tools/bootstrap_components.py (no MIMIC data, no torch).

The cohort is a small made-up train cohort with the attributes of scripts/14_encoder_finetune.py `Cohort`; the
components are computed with the real `components` function of that script, so the tests also cover the scheme the
fine-tuned encoder used.
"""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bootstrap_components", REPO / "tools" / "bootstrap_components.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)
ft = tool.load_ft()
LABELS = tuple(ft.LABELS)


def make_cohort(n_subjects=400, seed=1):
    rng = np.random.default_rng(seed)
    per_subject = rng.integers(1, 9, n_subjects)
    subject = np.repeat(np.arange(n_subjects), per_subject)
    rng.shuffle(subject)
    n = len(subject)
    y_ref = (rng.random(n) < 0.15).astype(np.float32)
    y_c1 = y_ref * (rng.random(n) < 0.7)
    y_c3 = y_c1 * (rng.random(n) < 0.7)
    code, labels = pd.factorize(pd.Series(subject.astype(str)))
    note_id = np.array([f"r{i}" for i in range(n)])
    return SimpleNamespace(
        n=n, note_id=note_id, fold=(np.asarray(subject) % 5).astype(np.int8),
        y=np.column_stack([y_ref, y_c1, y_c3]).astype(np.float32), subject_code=code.astype(np.int64),
        n_subjects=len(labels), subject_hash="s" * 64, fold_hash="f" * 64, order_hash="o" * 64,
        position=pd.Series(np.arange(n), index=note_id))


def informative_scores(cohort, strength, seed):
    rng = np.random.default_rng(seed)
    return cohort.y * strength + rng.normal(size=cohort.y.shape)


def per_fold(cohort, scores):
    return {f: scores[cohort.fold == f] for f in range(5)}


def export(cohort, scores, folder):
    return tool.export_components(cohort, per_fold(cohort, scores), ft, folder, {"model": folder.name,
                                  "code_committed_and_unchanged": True}, log=lambda *_: None)


@pytest.fixture(scope="module")
def cohort():
    return make_cohort()


def test_export_writes_the_scheme_of_script_14(cohort, tmp_path):
    scores = informative_scores(cohort, 2.0, 0)
    comps = export(cohort, scores, tmp_path / "m")
    for f in range(5):
        test_pos = np.flatnonzero(cohort.fold == f)
        direct = ft.components(f, cohort, test_pos, scores[test_pos])
        with np.load(tmp_path / "m" / f"fold{f}_components.npz") as z:
            for key in tool.COMPONENT_KEYS:
                assert np.array_equal(z[key], direct[key]) and np.array_equal(comps[f][key], direct[key])
            assert list(z["outcomes"]) == list(LABELS) and int(z["seed"]) == ft.SEED
            assert str(z["fold_hash"]) == cohort.fold_hash and str(z["subject_hash"]) == cohort.subject_hash
    assert json.loads((tmp_path / "m" / "export_meta.json").read_text())["model"] == "m"


def test_npz_checkpoints_of_b3_and_gbm_are_read_in_cohort_order(cohort, tmp_path):
    scores = informative_scores(cohort, 1.0, 1)
    b3, gbm = tmp_path / "b3", tmp_path / "gbm"
    b3.mkdir(), gbm.mkdir()
    for f in range(5):
        part = scores[cohort.fold == f]
        np.savez(b3 / f"b3_fold{f}.npz", **{o: part[:, j] for j, o in enumerate(ft.OUTCOMES)})
        for j, label in enumerate(LABELS):
            np.savez(gbm / f"{label}_fold{f}.npz", full=part[:, j], additive=-part[:, j])
    for layout, folder in (("b3", b3), ("gbm", gbm)):
        got = tool.scores_from_npz(folder, cohort, ft.OUTCOMES, LABELS, layout)
        for f in range(5):
            assert np.array_equal(got[f], scores[cohort.fold == f])


def test_npz_with_another_fold_size_is_refused(cohort, tmp_path):
    for f in range(5):
        size = int((cohort.fold == f).sum()) - (1 if f == 2 else 0)
        np.savez(tmp_path / f"b3_fold{f}.npz", **{o: np.zeros(size) for o in ft.OUTCOMES})
    with pytest.raises(SystemExit):
        tool.scores_from_npz(tmp_path, cohort, ft.OUTCOMES, LABELS, "b3")


def test_parquet_is_matched_by_note_id_whatever_its_row_order(cohort, tmp_path):
    scores = informative_scores(cohort, 1.0, 2)
    frame = pd.DataFrame({"note_id": cohort.note_id, "fold": cohort.fold,
                          **{f"score_{label}": scores[:, j] for j, label in enumerate(LABELS)}})
    frame.sample(frac=1, random_state=3).to_parquet(tmp_path / "oof.parquet", index=False)
    got = tool.scores_from_parquet(tmp_path / "oof.parquet", cohort, LABELS)
    for f in range(5):
        assert np.array_equal(got[f], scores[cohort.fold == f])


def test_parquet_with_missing_reports_or_other_folds_is_refused(cohort, tmp_path):
    scores = informative_scores(cohort, 1.0, 2)
    frame = pd.DataFrame({"note_id": cohort.note_id, "fold": cohort.fold,
                          **{f"score_{label}": scores[:, j] for j, label in enumerate(LABELS)}})
    frame.iloc[1:].to_parquet(tmp_path / "short.parquet", index=False)
    other = frame.copy()
    other["fold"] = (other["fold"] + 1) % 5
    other.to_parquet(tmp_path / "other.parquet", index=False)
    for name in ("short.parquet", "other.parquet"):
        with pytest.raises(SystemExit):
            tool.scores_from_parquet(tmp_path / name, cohort, LABELS)


def test_folder_names_must_carry_the_hashes_of_a_full_run():
    fh, oh = "7b4d7ed69a978ca4" + "0" * 48, "133ff4e0639e" + "0" * 52
    tool.check_name_matches(Path("baselines_7b4d7ed69a97_133ff4e0639e_abc123def456_full"), fh, oh)
    tool.check_name_matches(Path("encoder_frozen_X_oof_7b4d7ed69a97_133ff4e0639e_full.parquet"), fh, oh)
    for bad in ("baselines_7b4d7ed69a97_999999999999_abc123def456_full",
                "baselines_7b4d7ed69a97_133ff4e0639e_abc123def456_debug"):
        with pytest.raises(SystemExit):
            tool.check_name_matches(Path(bad), fh, oh)


def test_compare_of_a_model_with_itself_gives_zero(cohort, tmp_path):
    scores = informative_scores(cohort, 2.0, 4)
    export(cohort, scores, tmp_path / "a")
    a, _ = tool.read_folder(tmp_path / "a")
    assert tool.line_up_problems({"A": a, "A again": a}) == []
    _, paired = tool.compare_rows({"A": a, "A again": a})
    for row in paired:
        assert row["recall_%_difference"] == [0.0, 0.0, 0.0]
        assert row["folds_first_higher"] == 0


def test_compare_finds_the_better_model_with_an_interval_above_zero(cohort, tmp_path):
    export(cohort, informative_scores(cohort, 4.0, 5), tmp_path / "strong")
    export(cohort, informative_scores(cohort, 0.0, 6), tmp_path / "random")
    strong, _ = tool.read_folder(tmp_path / "strong")
    weak, _ = tool.read_folder(tmp_path / "random")
    recall, paired = tool.compare_rows({"strong": strong, "random": weak})
    reference_3 = next(r for r in paired if r["outcome"] == "reference" and r["capacity_%"] == 10)
    estimate, low, high = reference_3["recall_%_difference"]
    assert low > 0 and low <= estimate <= high
    assert reference_3["folds_first_higher"] == 5
    for row in recall:
        if row["recall_%"] != "<10":
            assert row["recall_%"][1] <= row["recall_%"][0] <= row["recall_%"][2]


def test_paired_difference_equals_the_difference_of_pooled_recalls(cohort, tmp_path):
    export(cohort, informative_scores(cohort, 2.0, 7), tmp_path / "a")
    export(cohort, informative_scores(cohort, 1.0, 8), tmp_path / "b")
    a, _ = tool.read_folder(tmp_path / "a")
    b, _ = tool.read_folder(tmp_path / "b")
    recall, paired = tool.compare_rows({"a": a, "b": b})
    for row in paired:
        if row["recall_%_difference"] == "<10":
            continue
        ra = next(r["recall_%"][0] for r in recall if (r["model"], r["outcome"], r["capacity_%"]) == ("a", row["outcome"], row["capacity_%"]))
        rb = next(r["recall_%"][0] for r in recall if (r["model"], r["outcome"], r["capacity_%"]) == ("b", row["outcome"], row["capacity_%"]))
        assert abs(row["recall_%_difference"][0] - (ra - rb)) <= 0.011


def test_components_that_do_not_line_up_are_refused(cohort, tmp_path):
    export(cohort, informative_scores(cohort, 1.0, 9), tmp_path / "a")
    a, _ = tool.read_folder(tmp_path / "a")
    other_patients = {f: {**c, "subject_hash": np.array("x" * 64)} for f, c in a.items()}
    other_draws = {f: {**c, "boot_P": c["boot_P"] + (1 if f == 3 else 0)} for f, c in a.items()}
    assert any("subject_hash" in p for p in tool.line_up_problems({"a": a, "b": other_patients}))
    assert any("boot_P" in p for p in tool.line_up_problems({"a": a, "b": other_draws}))


def test_small_counts_are_hidden():
    tiny = make_cohort(n_subjects=40, seed=11)
    tiny.y[:] = 0
    tiny.y[:3] = 1                                       # fewer than 10 positives in every outcome
    comps = {}
    for f in range(5):
        test_pos = np.flatnonzero(tiny.fold == f)
        comps[f] = {**ft.components(f, tiny, test_pos, np.random.default_rng(f).normal(size=(len(test_pos), 3))),
                    "seed": np.array(ft.SEED), "n_boot": np.array(ft.N_BOOT), "outcomes": np.array(LABELS),
                    "capacities": np.array(ft.CAPACITIES), "fold_hash": np.array("f"), "order_hash": np.array("o"),
                    "subject_hash": np.array("s")}
    recall, paired = tool.compare_rows({"a": comps, "b": comps})
    assert all(r["recall_%"] == "<10" for r in recall)
    assert all(r["recall_%_difference"] == "<10" and r["folds_first_higher"] == "<10" for r in paired)


def test_check_against_results_accepts_rounding_and_reports_real_differences(tmp_path):
    rates = {("reference", 3): (43.6049, 16.2001), ("c1", 3): (29.4, 5.0)}
    good = {"summary": [{"model": "M", "outcome": "reference", "capacity_%": 3, "recall_%": 43.6, "precision_%": 16.2},
                        {"model": "M", "outcome": "c1", "capacity_%": 3, "recall_%": 29.4, "precision_%": "<10"}]}
    (tmp_path / "good.json").write_text(json.dumps(good))
    assert tool.check_against_results(rates, tmp_path / "good.json", "M") == []
    bad = json.loads(json.dumps(good))
    bad["summary"][0]["recall_%"] = 43.7
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    assert len(tool.check_against_results(rates, tmp_path / "bad.json", "M")) == 1
    assert tool.check_against_results(rates, tmp_path / "good.json", "other model")
