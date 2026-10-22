"""Synthetic tests: link statistics are published without shown or derivable small cells (build 1.1.7, BCR-10).

All numbers are invented. The synthetic links have two small exclusion reasons (3 and 4 cases) next to a
larger one (12), the same shape as the real data.
"""

import ast
from collections import Counter
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
BUILD_SCRIPT = SCRIPTS / "01_build_dataset.py"
AUDIT_SCRIPT = SCRIPTS / "02_audit_and_split.py"

ZERO = {"self_link": 0, "parent_not_RR": 0, "addendum_not_AR": 0, "subject_mismatch": 0}

# Every key the build summary may publish under "links". A new key must be reviewed first: combined
# with the other published numbers, can it give a count below 10? (see PRIVATE_LINK_STATS in 01)
REVIEWED_LINK_KEYS = {
    "radiology_rows_read", "note_type_counts", "requested_link_note_ids", "valid_pairs",
    "unique_valid_parents", "unique_valid_addenda", "duplicate_rows_among_linked_note_ids",
    "parents_with_multiple_addenda", "addenda_with_multiple_parents", "addenda_without_valid_parent",
    "valid_pairs_with_same_note_seq",
}


def load(script, functions, constants):
    """Execute only the named top-level functions and constants of a script (no imports, no data)."""
    tree = ast.parse(script.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body
             if (isinstance(n, ast.FunctionDef) and n.name in functions)
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in constants for t in n.targets))]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(script), "exec"), namespace)
    return namespace


def build_namespace(extra=None):
    functions = {"pool_small_cells", "publish_excluded_reasons", "publish_link_stats", "clean_str", "validate_links"}
    constants = {"MIN_CELL", "POOLED_LABEL", "PRIVATE_LINK_STATS"}
    tree = ast.parse(BUILD_SCRIPT.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body
             if (isinstance(n, ast.FunctionDef) and n.name in functions)
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in constants for t in n.targets))]
    namespace = {"pd": pd, "Counter": Counter, "CHUNK_SIZE": 5, "DEBUG_MAX_CHUNKS": 0, "log": lambda message: None}
    namespace.update(extra or {})
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(BUILD_SCRIPT), "exec"), namespace)
    return namespace


def audit_namespace():
    return load(AUDIT_SCRIPT, {"reference_checks"}, {"MIN_CELL", "REFERENCE", "PRIVATE_LINK_STATS"})


def synthetic_radiology(tmp_path):
    """12 valid pairs, 12 links with both notes missing, 3 with the parent missing, 4 with the addendum
    missing, and 11 addenda that no link refers to."""
    rows, links = [], []

    def add(note_id, subject, note_type):
        rows.append((note_id, subject, note_type, "2"))

    for i in range(12):
        add(f"RR_ok{i}", f"S_ok{i}", "RR")
        add(f"AR_ok{i}", f"S_ok{i}", "AR")
        links.append((f"RR_ok{i}", f"AR_ok{i}"))
    for i in range(12):
        links.append((f"RR_none{i}", f"AR_none{i}"))
    for i in range(3):
        add(f"AR_np{i}", f"S_np{i}", "AR")
        links.append((f"RR_np{i}", f"AR_np{i}"))
    for i in range(4):
        add(f"RR_na{i}", f"S_na{i}", "RR")
        links.append((f"RR_na{i}", f"AR_na{i}"))
    for i in range(11):
        add(f"AR_orphan{i}", f"S_orphan{i}", "AR")
    for i in range(5):
        add(f"RR_alone{i}", f"S_alone{i}", "RR")
    path = tmp_path / "radiology.csv"
    pd.DataFrame(rows, columns=["note_id", "subject_id", "note_type", "note_seq"]).to_csv(path, index=False)
    return path, pd.DataFrame(links, columns=["parent_id", "addendum_id"])


def summary(reference, counts, **extra_links):
    valid_pairs = reference["valid_pairs"]
    return {
        "detail": {"candidate_links_unique": reference["candidate_links_unique"]},
        "links": {"valid_pairs": valid_pairs,
                  "addenda_without_valid_parent": reference["addenda_without_valid_parent"],
                  "note_type_counts": {"RR": 100, "AR": valid_pairs + reference["addenda_without_valid_parent"]},
                  "valid_pairs_with_same_note_seq": valid_pairs,
                  "excluded_reason_counts": counts,
                  **extra_links},
        "dataset": {"eligible_rows": reference["eligible_rows"]},
    }


def test_missing_note_reasons_are_pooled_and_no_small_cell_is_published():
    ns = build_namespace()
    reasons = {**ZERO, "both_missing_in_radiology": 211, "only_parent_missing": 2, "only_addendum_missing": 5}
    out = ns["publish_excluded_reasons"](reasons)
    assert out["excluded_reason_counts"] == {ns["POOLED_LABEL"]: "218"}
    assert out["excluded_reason_pooled_categories"] == [
        "both_missing_in_radiology", "only_addendum_missing", "only_parent_missing"]
    assert out["excluded_reason_zero_categories"] == [
        "addendum_not_AR", "parent_not_RR", "self_link", "subject_mismatch"]
    assert all(int(v) >= ns["MIN_CELL"] for v in out["excluded_reason_counts"].values())


def test_reasons_without_small_cells_are_published_as_they_are():
    ns = build_namespace()
    out = ns["publish_excluded_reasons"]({**ZERO, "both_missing_in_radiology": 211})
    assert out["excluded_reason_counts"] == {"both_missing_in_radiology": "211"}
    assert out["excluded_reason_pooled_categories"] == []


def test_no_excluded_links_means_an_empty_pool_and_every_reason_listed_as_zero():
    ns = build_namespace()
    reasons = {**ZERO, "both_missing_in_radiology": 0}
    out = ns["publish_excluded_reasons"](reasons)
    assert out["excluded_reason_counts"] == {} and out["excluded_reason_pooled_categories"] == []
    assert out["excluded_reason_zero_categories"] == sorted(reasons)


def test_published_link_statistics_do_not_reveal_the_small_reasons(tmp_path):
    path, pairs = synthetic_radiology(tmp_path)
    ns = build_namespace({"RADIOLOGY": path})
    valid, stats, reasons = ns["validate_links"](pairs)
    assert (reasons["both_missing_in_radiology"], reasons["only_parent_missing"],
            reasons["only_addendum_missing"]) == (12, 3, 4)
    excluded_total = len(pairs) - stats["valid_pairs"]

    # Control: on the unfiltered statistics, two subtractions would reveal small cells.
    ar_total = stats["note_type_counts"]["AR"]
    assert ar_total - stats["valid_pairs"] - stats["orphan_addenda"] == 3            # parent missing
    missing_ids = stats["requested_link_note_ids"] - stats["requested_link_note_ids_found"]
    assert excluded_total - (missing_ids - excluded_total) == 7                      # 3 + 4

    published = {**ns["publish_link_stats"](stats), **ns["publish_excluded_reasons"](reasons)}
    assert not set(ns["PRIVATE_LINK_STATS"]) & set(published)
    assert set(published) - {"excluded_reason_counts", "excluded_reason_pooled_categories",
                             "excluded_reason_zero_categories"} == REVIEWED_LINK_KEYS
    assert published["addenda_without_valid_parent"] == ar_total - stats["valid_pairs"] == 14
    assert published["excluded_reason_counts"] == {ns["POOLED_LABEL"]: str(excluded_total)}


def test_reference_checks_accept_the_published_summary():
    ns = audit_namespace()
    reference = ns["REFERENCE"]
    checks = ns["reference_checks"](summary(reference, {"pooled_small_cells": str(reference["excluded_links_total"])}))
    assert {"reference_excluded_links_total", "reference_addenda_without_valid_parent", "excluded_reasons_add_up",
            "excluded_reasons_no_small_cell", "addenda_without_valid_parent_matches_counts",
            "private_link_stats_not_published"} <= set(checks)
    assert all(checks.values()), [name for name, passed in checks.items() if not passed]


def test_reference_checks_reject_a_summary_that_still_shows_small_cells():
    ns = audit_namespace()
    reference = ns["REFERENCE"]
    total = reference["excluded_links_total"]
    counts = {"both_missing_in_radiology": total - 7, "only_parent_missing": 2, "only_addendum_missing": 5}
    checks = ns["reference_checks"](summary(reference, counts))
    assert checks["excluded_reasons_add_up"] is True
    assert checks["excluded_reasons_no_small_cell"] is False


def test_reference_checks_reject_reasons_that_do_not_add_up():
    ns = audit_namespace()
    reference = ns["REFERENCE"]
    checks = ns["reference_checks"](summary(reference, {"pooled_small_cells": str(reference["excluded_links_total"] - 1)}))
    assert checks["excluded_reasons_add_up"] is False


def test_reference_checks_reject_a_summary_that_still_publishes_a_private_statistic():
    ns = audit_namespace()
    reference = ns["REFERENCE"]
    counts = {"pooled_small_cells": str(reference["excluded_links_total"])}
    checks = ns["reference_checks"](summary(reference, counts, orphan_addenda=11))
    assert checks["private_link_stats_not_published"] is False


def test_the_audit_reference_no_longer_lists_the_small_counts_and_both_scripts_share_the_private_list():
    audit = audit_namespace()
    assert not {"only_parent_missing", "only_addendum_missing", "orphan_addenda"} & set(audit["REFERENCE"])
    assert audit["PRIVATE_LINK_STATS"] == build_namespace()["PRIVATE_LINK_STATS"]
