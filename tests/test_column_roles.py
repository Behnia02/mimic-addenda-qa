"""Every column of the built dataset has exactly one role, and the build summary agrees with the code."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "scripts" / "01_build_dataset.py"
SUMMARY = ROOT / "results" / "build_summary.json"


def constants(*names):
    tree = ast.parse(BUILD.read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    found[target.id] = node.value
    # the values are literals or sums of literal lists, so they can be evaluated without running the script
    return {name: eval(compile(ast.Expression(found[name]), str(BUILD), "eval"), {"__builtins__": {}}) for name in names}


def test_every_output_column_has_exactly_one_role():
    values = constants("COLUMN_ROLES", "OUTPUT_COLUMNS")
    roles, columns = values["COLUMN_ROLES"], values["OUTPUT_COLUMNS"]
    placed = [column for members in roles.values() for column in members]
    assert len(placed) == len(set(placed)), "a column has more than one role"
    assert set(placed) == set(columns), (sorted(set(columns) - set(placed)), sorted(set(placed) - set(columns)))


def test_build_summary_roles_follow_the_code():
    roles = constants("COLUMN_ROLES")["COLUMN_ROLES"]
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    expected = {role: list(members) for role, members in roles.items()}
    if summary["detail"]["modality_source"] != "reviewed":      # same rule as the build script
        for column in ("modality_group", "interventional"):
            expected["feature"].remove(column)
            expected["descriptive_only"].append(column)
    assert summary["column_roles"] == expected


ROLE_LABELS = {"key": "key", "outcome": "outcome", "outcome_sensitivity": "outcome (sensitivity)", "feature": "feature",
               "sensitivity_only": "sensitivity only", "fairness_only": "fairness only",
               "descriptive_only": "descriptive only", "excluded": "excluded"}


def test_data_dictionary_lists_every_column_with_its_role():
    values = constants("COLUMN_ROLES", "OUTPUT_COLUMNS")
    role_of = {column: ROLE_LABELS[role] for role, members in values["COLUMN_ROLES"].items() for column in members}
    text = (ROOT / "docs" / "data_dictionary.md").read_text(encoding="utf-8")
    part_one = text.split("## 2.")[0]
    listed = {}
    for line in part_one.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.startswith("| `") and len(cells) >= 4:
            listed[cells[0].strip("`")] = cells[2]
    assert set(listed) == set(values["OUTPUT_COLUMNS"]), sorted(set(listed) ^ set(values["OUTPUT_COLUMNS"]))
    assert listed == role_of
