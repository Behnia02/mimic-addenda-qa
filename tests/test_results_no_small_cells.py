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
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"

# "file.json:json.path" -> reason why this integer is not a count of patients, reports or addenda
ALLOWED: dict[str, str] = {
    "c3_validation.json:design.n_per_targeted_stratum_requested": (
        "reports requested per targeted stratum, fixed by the design before the draw (decision record C3, "
        "section 10); a design parameter, not a result cell"
    ),
}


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
            if key not in ALLOWED:
                found.append(key)
    assert not found, "integers between 1 and 9 in committed results (hide or pool them): " + "; ".join(found)
