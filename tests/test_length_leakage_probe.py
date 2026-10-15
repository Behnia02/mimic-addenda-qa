
"""Synthetic regression tests for the C1 length-leakage diagnostic.

No MIMIC data or report text is used.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "05_length_leakage_probe.py"


def load_probe():
    spec = importlib.util.spec_from_file_location("length_probe_test", SCRIPT)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    return probe


def make_data(base, *, alter_test=False, bad_order=False, bad_rule=False):
    processed = base / "processed"
    repo = base / "repo"
    processed.mkdir(parents=True)
    (repo / "results").mkdir(parents=True)

    n_train, n_val, n_test = 30, 20, 10
    n = n_train + n_val + n_test

    note_ids = [f"synthetic_{i:03d}" for i in range(n)]
    subject_ids = list(range(1000, 1000 + n))
    splits = ["train"] * n_train + ["validation"] * n_val + ["test"] * n_test

    labels = [i % 2 for i in range(n)]
    raw = [80 + 25 * y + i % 7 for i, y in enumerate(labels)]
    r1 = [max(0, w - (3 if i % 5 == 0 else 0)) for i, w in enumerate(raw)]
    r2 = [max(0, w - (6 if i % 4 == 0 else 0)) for i, w in enumerate(raw)]

    excluded = [0] * n
    excluded[0] = 1
    excluded[n_train] = 1

    if alter_test:
        for i in range(n_train + n_val, n):
            labels[i] = 1 - labels[i]
            raw[i] = 5000 + i
            r1[i] = 3
            r2[i] = 9000 + i

    pd.DataFrame({
        "note_id": note_ids,
        "subject_id": subject_ids,
        "has_addendum": labels,
        "text_n_words": raw,
    }).to_parquet(processed / "dataset.parquet", index=False)

    pd.DataFrame({
        "subject_id": subject_ids,
        "split": splits,
    }).to_parquet(processed / "subject_split.parquet", index=False)

    r2_ids = note_ids.copy()
    if bad_order:
        r2_ids[3], r2_ids[4] = r2_ids[4], r2_ids[3]

    r2_rules = ["R2"] * n
    if bad_rule:
        r2_rules[3] = "R1"

    pd.DataFrame({
        "note_id": r2_ids,
        "addendum_only_report": excluded,
        "text_n_words_clean": r2,
        "rules_version": [load_probe().RULES_VERSION] * n,
        "cleaning_rule": r2_rules,
    }).to_parquet(processed / "text_clean.parquet", index=False)

    pd.DataFrame({
        "note_id": note_ids,
        "text_n_words_clean": r1,
        "rules_version": [load_probe().RULES_VERSION] * n,
        "cleaning_rule": ["R1"] * n,
    }).to_parquet(processed / "text_clean_R1.parquet", index=False)

    return processed, repo


def run_probe(monkeypatch, processed, repo):
    probe = load_probe()
    monkeypatch.setattr(
        probe, "load_config",
        lambda: SimpleNamespace(processed=str(processed))
    )
    monkeypatch.setattr(probe, "REPO_ROOT", repo)
    monkeypatch.setattr(sys, "argv", ["05_length_leakage_probe.py"])

    probe.main()

    return json.loads(
        (repo / "results" / "length_leakage_probe.json").read_text()
    )


def test_valid_execution(tmp_path, monkeypatch):
    processed, repo = make_data(tmp_path)
    result = run_probe(monkeypatch, processed, repo)

    assert result["fit_split"] == "train"
    assert result["evaluation_split"] == "validation"
    assert result["test_split_used_for_fit_or_evaluation"] is False
    assert result["n_train_split"] == 30
    assert result["n_validation_split"] == 20
    assert result["excluded_r2_addendum_only_train"] == "<10"
    assert "not reported" in result["excluded_r2_addendum_only_validation"]
    assert result["row_alignment_checked"] is True
    assert result["validation_prevalence_modelling_cohort"] == round(10 / 19, 4)

    for version in ("raw", "R1", "R2"):
        assert np.isfinite(result["validation_auprc"][version])
        assert 0 <= result["validation_auprc"][version] <= 1

    assert result["delta_auprc_vs_raw"]["R1_minus_raw"] == pytest.approx(
        result["validation_auprc"]["R1"] - result["validation_auprc"]["raw"]
    )


def test_test_rows_do_not_affect_validation(tmp_path, monkeypatch):
    p1, r1 = make_data(tmp_path / "original")
    p2, r2 = make_data(tmp_path / "altered", alter_test=True)

    result1 = run_probe(monkeypatch, p1, r1)
    result2 = run_probe(monkeypatch, p2, r2)

    assert (
        result1["validation_prevalence_modelling_cohort"]
        == result2["validation_prevalence_modelling_cohort"]
    )
    assert result1["validation_auprc"] == result2["validation_auprc"]
    assert result1["delta_auprc_vs_raw"] == result2["delta_auprc_vs_raw"]


def test_no_cohort_counts_after_exclusion_are_published(tmp_path, monkeypatch):
    processed, repo = make_data(tmp_path)
    result = run_probe(monkeypatch, processed, repo)

    forbidden = {
        "n_train_modelling_cohort",
        "n_validation_modelling_cohort",
        "train_positives",
        "validation_positives",
        "validation_prevalence",
        "excluded_r2_addendum_only",
    }
    assert forbidden.isdisjoint(result)


def test_misaligned_ids_fail_without_output(tmp_path, monkeypatch):
    processed, repo = make_data(tmp_path, bad_order=True)

    with pytest.raises(SystemExit, match="note_id row order differs"):
        run_probe(monkeypatch, processed, repo)

    assert not (repo / "results" / "length_leakage_probe.json").exists()


def test_bad_r2_provenance_fails_without_output(tmp_path, monkeypatch):
    processed, repo = make_data(tmp_path, bad_rule=True)

    with pytest.raises(SystemExit, match="unexpected cleaning_rule in R2"):
        run_probe(monkeypatch, processed, repo)

    assert not (repo / "results" / "length_leakage_probe.json").exists()