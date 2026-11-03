"""WP0 addendum types: rules on invented sentences, queue weights against the official metrics, small cells."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from addenda import addendum_types as AT
from addenda.models import metrics as M
from addenda.small_cells import SUPPRESSED

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def load_tool():
    spec = importlib.util.spec_from_file_location("wp0_tool_test", TOOLS / "wp0_addendum_types.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_primary_types_of_invented_addenda():
    cases = {
        "Pathology results are concordant with imaging findings.": "pathology",
        "Correction: the lesion is in the left kidney, not the right.": "laterality",
        "Typographical error in the impression.": "dictation",
        "The impression should read no acute fracture.": "correction",
        "The prior outside CT is now available for comparison and shows stable nodules.": "prior_study",
        "Additional clinical history was provided by the referring team.": "clinical_info",
        "On further review, a small effusion is also noted.": "added_finding",
        "Follow-up ultrasound is recommended in 6 months.": "recommendation",
        "Findings were discussed with the ordering physician by telephone.": "communication",
        "Images were reprocessed.": "other",
    }
    typed = AT.type_frame(pd.Series(list(cases)))
    assert typed["primary_type"].tolist() == list(cases.values())


def test_flags_are_multi_label_and_priority_picks_the_first():
    flags = AT.flags_of("Correction of a dictation error; discussed with Dr. by phone.")
    assert flags["dictation"] == flags["correction"] == flags["communication"] == 1
    assert AT.primary_of(flags) == "dictation"
    assert AT.primary_of(AT.flags_of(None)) == "other"


def test_queue_weights_match_the_official_true_positives():
    rng = np.random.default_rng(0)
    n = 5003
    y = (rng.random(n) < 0.02).astype(int)
    score = np.round(rng.random(n) + y, 2)
    folds = rng.integers(0, 5, n)
    for cap in (0.03, 0.10):
        w = AT.queue_weights(score, folds, cap, 7)
        rows = M.fold_rows("m", "o", y, score, folds, 7)
        assert np.isclose((w * y).sum(), sum(r[f"tp@{cap}"] for r in rows))
        for f in range(5):
            assert np.isclose(w[folds == f].sum(), cap * (folds == f).sum())


def test_breakdown_hides_small_and_derivable_cells():
    tool = load_tool()
    n = 2000
    y = np.zeros(n, dtype=int)
    y[:300] = 1
    w = np.zeros(n)
    w[:100] = 1
    w[100:105] = 1
    groups = {"a": np.arange(n) < 100, "b": (np.arange(n) >= 100) & (np.arange(n) < 200), "c": np.arange(n) >= 200}
    rows = {r["group"]: r for r in tool.breakdown(groups, y, w, partition=True)}
    assert rows["b"]["found"] == SUPPRESSED
    assert sum(r["found"] == SUPPRESSED for r in rows.values()) >= 2
    assert rows["a"]["recall_in_group_%"] == 100.0 or rows["a"]["found"] == SUPPRESSED


def test_primary_groups_pool_rare_types():
    tool = load_tool()
    types = pd.Series(["correction"] * 50 + ["laterality"] * 3 + ["other"] * 40 + ["communication"] * 30)
    y = np.ones(len(types), dtype=int)
    groups, pooled = tool.primary_groups(types, y)
    assert "laterality" in pooled and "laterality" not in groups
    assert sum(m.sum() for m in groups.values()) == len(types)
