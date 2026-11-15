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
        "The nodule is in the right lobe, not the left lobe as stated.": "laterality",
        "Typographical error in the impression.": "dictation",
        "Additional clinical information was obtained after approval of the report.": "clinical_info",
        "The impression should read no acute fracture.": "correction",
        "Compared with the outside CT, the nodule is unchanged.": "prior_study",
        "Also noted is a small effusion; findings discussed with the clinician.": "added_finding",
        "Findings were discussed with the ordering physician by telephone.": "communication",
        "Follow-up ultrasound is recommended in 6 months.": "recommendation",
        "I have reviewed the images and agree with the above report.": "other",
        "Mild dextroscoliosis is noted on the images.": "added_finding",
        "Prior studies are not yet available; an attempt to obtain them is ongoing.": "other",
        "Images reprocessed.": "other",
    }
    typed = AT.type_frame(pd.Series(list(cases)))
    assert typed["primary_type"].tolist() == list(cases.values())


def test_v02_narrower_rules():
    assert AT.primary_of(AT.flags_of("Correction: small left renal cyst."), "Correction: small left renal cyst.") == "correction"
    text = "Retraction of the right PICC by 5 cm would place the tip at the cavoatrial junction."
    assert AT.flags_of(text)["laterality"] == 0
    text = "Small nodule in the lung base. Follow-up CT could be considered."
    assert AT.primary_of(AT.flags_of(text), text) == "added_finding"
    assert AT.flags_of("Status post hip replacement.")["correction"] == 0
    assert AT.flags_of("The left kidney is small compared to the right kidney.")["prior_study"] == 0
    assert AT.flags_of("When compared with the prior CT, the mass has grown.")["prior_study"] == 1
    assert AT.flags_of("Short interval change is suggested.")["prior_study"] == 0


def test_flags_are_multi_label_and_priority_picks_the_first():
    text = "Correction of a transcription error; discussed with Dr. by phone."
    flags = AT.flags_of(text)
    assert flags["dictation"] == flags["correction"] == flags["communication"] == 1
    assert AT.primary_of(flags, text) == "dictation"
    assert AT.primary_of(AT.flags_of(None), None) == "other"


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
