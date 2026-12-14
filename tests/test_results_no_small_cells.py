"""Committed result files must not show a count between 1 and 9 (small-cell rule: cells < 10 are hidden).

A hidden cell is written as the string "<10". A plain integer between 1 and 9 in a results JSON is
either a small count that slipped through (fix the script that wrote it) or a value that is not a
count of patients, reports or addenda: add it to ALLOWED with the reason. The failure message names
the JSON path only, never the value.

This test only sees cells that are shown. A cell that can be calculated from other published numbers
(for example a total minus its larger parts) has to be reviewed by hand: see PRIVATE_LINK_STATS in
scripts/01_build_dataset.py and tests/test_excluded_reasons.py.
"""

import json
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"

ALLOWED: dict[str, str] = {
    "c3_validation.json:design.n_per_targeted_stratum_requested": (
        "reports requested per targeted stratum, fixed by the design before the draw (decision record C3, "
        "section 10); a design parameter, not a result cell"
    ),
    "fusion_stacking_radbert.json:settings.decision rule.min_outcomes": (
        "minimum number of outcomes (of three) that must meet the acceptance rule of protocol 6w (2); "
        "a design parameter, not a count of patients, reports or addenda"
    ),
    "fusion_stacking_radbert.json:results.decision.outcomes with at least +1 point and CI above 0": (
        "number of outcomes (0 to 3) meeting the acceptance rule of protocol 6w; counts outcomes, "
        "not patients, reports or addenda"
    ),
    "fusion_stacking_stack3.json:settings.decision rule.min_outcomes": (
        "minimum number of outcomes (of three) that must meet the acceptance rule of protocol 6x A (2); "
        "a design parameter, not a count of patients, reports or addenda"
    ),
    "fusion_stacking_modernbert.json:settings.decision rule.min_outcomes": (
        "minimum number of outcomes (of three) that must meet the acceptance rule of protocol 6x B (2); "
        "a design parameter, not a count of patients, reports or addenda"
    ),
    "fusion_stacking_stack3_modernbert.json:settings.decision rule.min_outcomes": (
        "minimum number of outcomes (of three) that must meet the acceptance rule of protocol 6x E (2); "
        "a design parameter, not a count of patients, reports or addenda"
    ),
    "fusion_stacking_b1.json:settings.decision rule.min_outcomes": (
        "minimum number of outcomes (of three) that must meet the acceptance rule of protocol 6y B (2); "
        "a design parameter, not a count of patients, reports or addenda"
    ),
    "wp0_addendum_types_6y.json:settings.wp0_capacities[0]": (
        "review capacity in percent (3 or 5) listed in the settings of protocol 6y C; a design parameter (P3), not a count"
    ),
    "wp0_addendum_types_6y.json:settings.wp0_capacities[1]": (
        "review capacity in percent (3 or 5) listed in the settings of protocol 6y C; a design parameter (P3), not a count"
    ),
    "wp0_addendum_types_6y.json:capacities[0]": (
        "review capacity in percent (3 or 5) listed in the settings of protocol 6y C; a design parameter (P3), not a count"
    ),
    "wp0_addendum_types_6y.json:capacities[1]": (
        "review capacity in percent (3 or 5) listed in the settings of protocol 6y C; a design parameter (P3), not a count"
    ),
    "validation_closed.json:closed_after_round": (
        "number of the last validation round (2), recorded at closure; a design parameter (protocol 6u), not a count"
    ),
}

ALLOWED_FIELDS: dict[str, str] = {
    "capacity_%": "review capacity in percent of all reports (3, 5 or 10; 1 to 20 in the capacity curves of protocol 6k), a design parameter of the modelling protocol (P3), not a result cell",
    "n_folds": "number of cross-validation folds (5), a design parameter of the modelling protocol (P6)",
    "b3_min_df": "minimum document frequency of the TF-IDF vocabulary (5), a model setting fixed in the protocol",
    "fold": "index of a cross-validation fold (0 to 4), not a count",
    "config": "index of a GBM configuration in the list drawn before fitting, not a count",
    "subsample_freq": "LightGBM setting fixed in the protocol, not a count",
    "max_cat_to_onehot": "LightGBM setting fixed in the protocol, not a count",
    "folds_AUPRC_up": "number of the five cross-validation folds meeting the ablation rule (0 to 5); counts folds, not patients, reports or addenda",
    "folds_prec@3_not_lower": "number of the five cross-validation folds meeting the ablation rule (0 to 5); counts folds, not patients, reports or addenda",
    "folds_prec@5_not_lower": "number of the five cross-validation folds meeting the ablation rule (0 to 5); counts folds, not patients, reports or addenda",
    "folds_prec@10_not_lower": "number of the five cross-validation folds meeting the ablation rule (0 to 5); counts folds, not patients, reports or addenda",
    "folds_recall@3_not_below_B1": "number of the five cross-validation folds meeting the entry rule (0 to 5); counts folds, not patients, reports or addenda",
    "folds_first_higher": "number of the five cross-validation folds in which the first model of a paired comparison has the higher recall (0 to 5); counts folds, not patients, reports or addenda",
    "folds_did_below_0": "number of the five cross-validation folds with a negative difference-of-differences (0 to 5); counts folds, not patients, reports or addenda",
    "edge_folds_rule": "number of the five folds with C at an edge of the grid that triggers the wide C grid (3), fixed before the full run; a design parameter, not a count of patients, reports or addenda",
    "round": "index of the validation round (1 to 3), a procedural number of the modelling protocol (§6u), not a count of patients, reports or addenda",
    "max_rounds": "maximum number of validation rounds (3), a design parameter of the modelling protocol (§6u), not a count",
    "selected_index": "position of the selected candidate in the fixed candidate list (0 to 3), not a count",
    "outcomes_passing": "number of the three outcomes meeting the adoption rule (0 to 3); counts outcomes, not patients, reports or addenda",
}


def field_name(path):
    return re.sub(r"\[\d+\]$", "", path.rsplit(".", 1)[-1])


def small_integers(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from small_integers(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from small_integers(value, f"{path}[{index}]")
    elif isinstance(node, int) and not isinstance(node, bool) and 1 <= node <= 9:
        yield path


def test_there_are_result_files_to_check():
    assert sorted(RESULTS.rglob("*.json"))


def test_no_result_json_shows_a_count_between_1_and_9():
    found = []
    for file in sorted(RESULTS.rglob("*.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        for path in small_integers(data):
            key = f"{file.name}:{path}"
            if key not in ALLOWED and field_name(path) not in ALLOWED_FIELDS:
                found.append(key)
    assert not found, "integers between 1 and 9 in committed results (hide or pool them): " + "; ".join(found)