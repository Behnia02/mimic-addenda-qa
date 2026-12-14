"""Synthetic tests for tools/encoder_truncation_counts.py (no MIMIC data, no tokenizer)."""
import importlib.util
from pathlib import Path

import numpy as np

TOOL = Path(__file__).resolve().parents[1] / "tools" / "encoder_truncation_counts.py"
spec = importlib.util.spec_from_file_location("encoder_truncation_counts", TOOL)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def labels_for(n, positives):
    y = np.zeros(n, dtype=int)
    y[positives] = 1
    return {column: y.copy() for column in tool.OUTCOMES}


def test_share_cut_counts_only_reports_above_the_budget():
    lengths = np.array([100] * 80 + [510] * 10 + [511] * 10)   # 510 fits exactly, 511 is cut
    s = tool.group_stats(lengths, budget=510)
    assert s["share_cut_%"] == 10.0
    assert s["tokens_q50"] == 100


def test_small_groups_and_small_cut_counts_are_hidden():
    assert tool.group_stats(np.array([600] * 9), budget=510)["share_cut_%"] == "<10"
    assert tool.group_stats(np.array([600] * 9), budget=510)["tokens_q50"] == "<10"
    assert tool.group_stats(np.array([100] * 50 + [600] * 5), budget=510)["share_cut_%"] == "<10"
    assert tool.group_stats(np.array([100] * 5 + [600] * 50), budget=510)["share_cut_%"] == "<10"
    assert tool.group_stats(np.array([100] * 50), budget=510)["share_cut_%"] == 0.0


def test_summary_splits_each_outcome_and_publishes_no_counts():
    lengths = np.array([100] * 60 + [600] * 40)
    summary = tool.summarise(lengths, labels_for(100, slice(60, 100)), budget=510)
    assert summary["all"]["share_cut_%"] == 40.0
    assert summary["reference_positive"]["share_cut_%"] == 100.0
    assert summary["reference_negative"]["share_cut_%"] == 0.0
    assert set(summary) == {"all"} | {f"{n}_{g}" for n in tool.OUTCOMES.values() for g in ("positive", "negative")}
    for group in summary.values():
        assert set(group) == {"share_cut_%", "tokens_q25", "tokens_q50", "tokens_q75", "tokens_q90"}


def test_quantiles_are_integers_for_the_results_json():
    s = tool.group_stats(np.arange(1, 101), budget=510)
    assert all(isinstance(s[k], int) for k in ("tokens_q25", "tokens_q50", "tokens_q75", "tokens_q90"))
