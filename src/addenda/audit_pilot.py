"""Pilot reading of the audit guideline (decision record C7, section 8.1, "Pilot").

Before the guideline is frozen, the two readers read the same 20 training addenda that are NOT in the audit sample,
label them with the candidate guideline and compare. The aim is to find rules that are ambiguous in real text, not to
validate anything: 20 items give no usable kappa. Nothing from the pilot enters the audit estimates.

The pilot items are drawn with their own fixed seed from the training frame, 8 flagged, 6 unflagged biopsy and 6
unflagged other, at most one item per patient, with no item and no patient of the audit sample (the audit draw does not
depend on the guideline, so the sample is known before the guideline is frozen). The census items are all in the audit
sample, so none of them is a pilot item. Items are shown in a random order, without stratum.

This module holds the parts that need no report text; ``tools/audit_pilot.py`` does the reading and writing of files.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from addenda.audit_analysis import cohen_kappa, type_a_value

PILOT_VERSION = "audit-pilot-v1"
PILOT_SEED = 20261020
PILOT_SIZES = {"flagged": 8, "unflagged_biopsy": 6, "unflagged_other": 6}


def pilot_selection(staged: pd.DataFrame, audit_sample: pd.DataFrame, sizes: dict[str, int] | None = None,
                    seed: int = PILOT_SEED) -> pd.DataFrame:
    """The pilot items: ``item_no``, ``note_id``, ``subject_id``, ``stratum``.

    ``staged`` is the training frame with its ``stratum``; ``audit_sample`` holds the ``note_id`` and ``subject_id`` of the
    audit sample, which are excluded (items and patients). The result does not depend on the order of the rows.
    """
    sizes = PILOT_SIZES if sizes is None else sizes
    rng = np.random.default_rng(seed)
    banned_notes = set(audit_sample["note_id"].astype(str))
    used_subjects = set(audit_sample["subject_id"].astype(str))
    chosen = []
    for stratum, size in sizes.items():
        pool = staged.loc[staged["stratum"].eq(stratum)].copy()
        pool["note_id"] = pool["note_id"].astype(str)
        pool["subject_id"] = pool["subject_id"].astype(str)
        pool = pool.loc[~pool["note_id"].isin(banned_notes) & ~pool["subject_id"].isin(used_subjects)]
        pool = pool.sort_values("note_id").reset_index(drop=True)
        pool = pool.iloc[rng.permutation(len(pool))].drop_duplicates("subject_id")
        if len(pool) < size:
            raise ValueError(f"the pilot needs {size} items of stratum {stratum} but only {len(pool)} patients are left.")
        picked = pool.iloc[:size]
        chosen.append(picked[["note_id", "subject_id"]].assign(stratum=stratum))
        used_subjects |= set(picked["subject_id"])
    out = pd.concat(chosen, ignore_index=True)
    out = out.iloc[rng.permutation(len(out))].reset_index(drop=True)
    out.insert(0, "item_no", np.arange(1, len(out) + 1))
    return out


def pilot_hash(selection: pd.DataFrame, seed: int = PILOT_SEED) -> str:
    """A hash of the pilot items and their order; two readers who get the same hash have the same items."""
    lines = sorted(f"{row.item_no}|{row.note_id}|{row.stratum}" for row in selection.itertuples())
    header = f"{PILOT_VERSION}|seed={seed}"
    return hashlib.sha256("\n".join([header, *lines]).encode("utf-8").replace(b"\r\n", b"\n")).hexdigest()


def check_labels(labels: pd.DataFrame, expected_items: set[int], who: str) -> None:
    """Every pilot item has a label and nothing else is in the sheet."""
    have = set(labels["item_no"])
    if have != expected_items or len(labels) != len(expected_items):
        raise ValueError(f"{who}: the sheet does not hold exactly the pilot items "
                         f"(missing: {sorted(expected_items - have)[:5] or 'none'}; extra: {sorted(have - expected_items)[:5] or 'none'}).")
    blank = labels.loc[labels["label"].eq(""), "item_no"].tolist()
    if blank:
        raise ValueError(f"{who}: {len(blank)} items have no label yet (item numbers {sorted(blank)[:10]}).")


def compare_labels(labels_a: pd.DataFrame, labels_b: pd.DataFrame) -> dict:
    """Agreement of two readers on the pilot items. Only item numbers and labels, never text."""
    a = labels_a.sort_values("item_no").reset_index(drop=True)
    b = labels_b.sort_values("item_no").reset_index(drop=True)
    if not a["item_no"].equals(b["item_no"]):
        raise ValueError("the two readers do not have the same items.")
    same_label = a["label"].eq(b["label"]) & a["also_a"].eq(b["also_a"])
    value_a, value_b = type_a_value(a["label"], a["also_a"]), type_a_value(b["label"], b["also_a"])
    usable = value_a.notna() & value_b.notna()
    kappa = cohen_kappa(value_a[usable].to_numpy(), value_b[usable].to_numpy())
    disagreements = [
        {"item_no": int(a.loc[i, "item_no"]),
         "reader_a": a.loc[i, "label"] + (" + A" if a.loc[i, "also_a"] and a.loc[i, "label"] != "A" else ""),
         "reader_b": b.loc[i, "label"] + (" + A" if b.loc[i, "also_a"] and b.loc[i, "label"] != "A" else "")}
        for i in a.index[~same_label]
    ]
    return {
        "items": int(len(a)),
        "same_label_and_tick": int(same_label.sum()),
        "same_type_a": int((value_a[usable] == value_b[usable]).sum()),
        "usable_for_type_a": int(usable.sum()),
        "kappa_a_vs_not_a": None if not np.isfinite(kappa) else float(kappa),
        "unclear": {"A": int(a["label"].eq("unclear").sum()), "B": int(b["label"].eq("unclear").sum())},
        "pending": {"A": int(a["pending"].sum()), "B": int(b["pending"].sum())},
        "disagreements": disagreements,
    }
