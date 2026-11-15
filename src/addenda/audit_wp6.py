"""WP6: audit of the review queue's "false positives" (protocol section 6o).

Question: of the train reports the B3 queue ranks in the top 3 % of their fold that have no linked addendum (group T),
what share shows a problem a QA reviewer would want corrected, compared with negatives ranked below the top 20 % (group
C, the background)? An addendum exists only when someone noticed a problem; if T holds visible problems far more often
than C, the measured precision understates what the queue delivers.

Pure functions (no file access): groups from the queue, the draw (pilot first, then the sample, one report per patient
over both), the seal, the reading sheets, the reading of filled sheets, and the analysis fixed in protocol 6l (Wilson
intervals, Newcombe's interval for the difference, corrected precision, agreement). Report text appears only in the
sheets, which the tool writes to the local processed folder; nothing here prints or returns text otherwise.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd

from addenda.audit_analysis import cohen_kappa, wilson
from addenda.models.metrics import rank_order
from addenda.models.settings import SEED

WP6_VERSION = "audit-wp6-v1"
WP6_SEED = 20261105
TOP_SHARE = 0.03
CONTROL_FROM = 0.20
GROUPS = ("T", "C")
SIZES = {"T": 100, "C": 50}
MINIMUM_SIZES = {"T": 60, "C": 30}               # pre-set minimum if reading time runs short (6l)
PILOT_SIZES = {"T": 5, "C": 5}
SECOND_SIZE = 30
LABELS = ("A", "B", "N", "U")
TYPES = ("laterality", "inconsistency", "dictation", "omission", "other")
SHEET_COLUMNS = ["item_no", "exam_name", "report_text", "label", "type", "comment"]
MIN_CELL = 10


def text_sha256(text: str) -> str:
    """SHA-256 of a text with line endings normalised, so Windows and macOS give the same hash."""
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def queue_groups(score, y, folds) -> np.ndarray:
    """Group of every report: "T" (top 3 % of its fold, no addendum), "C" (below the top 20 %, no addendum) or ""."""
    score, y, folds = np.asarray(score, dtype=float), np.asarray(y), np.asarray(folds)
    group = np.full(len(score), "", dtype=object)
    for fold in np.unique(folds):
        rows = np.flatnonzero(folds == fold)
        order = rows[rank_order(score[rows], SEED + int(fold))]      # the evaluation's queue and tie key (P5, P9)
        n = len(order)
        top, control = order[: int(TOP_SHARE * n)], order[int(math.ceil(CONTROL_FROM * n)):]
        group[top] = "T"
        group[control] = "C"
    group[np.asarray(y) == 1] = ""
    return group


def _one_per_patient(frame: pd.DataFrame, size: int, rng: np.random.Generator, exclude: set) -> pd.DataFrame:
    pool = frame[~frame["subject_id"].isin(exclude)]
    pool = pool.iloc[rng.permutation(len(pool))].drop_duplicates("subject_id")
    if len(pool) < size:
        raise ValueError(f"only {len(pool)} patients available, {size} needed")
    return pool.head(size)


def draw(frame: pd.DataFrame, sizes: dict = SIZES, pilot_sizes: dict = PILOT_SIZES, seed: int = WP6_SEED,
         second_size: int = SECOND_SIZE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pilot and sample from ``frame`` (note_id, subject_id, group). One report per patient over pilot and sample;
    the sample is shuffled into one reading order (blind to group); a random ``second_size`` items get a second reading.
    """
    frame = frame[frame["group"].isin(GROUPS)].sort_values("note_id").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    used: set = set()
    pilot = []
    for g in GROUPS:
        part = _one_per_patient(frame[frame["group"] == g], pilot_sizes[g], rng, used)
        used |= set(part["subject_id"])
        pilot.append(part)
    pilot = pd.concat(pilot).sample(frac=1, random_state=seed + 1).reset_index(drop=True)
    pilot["item_no"] = np.arange(1, len(pilot) + 1)
    sample = []
    for g in GROUPS:
        part = _one_per_patient(frame[frame["group"] == g], sizes[g], rng, used)
        used |= set(part["subject_id"])
        sample.append(part)
    sample = pd.concat(sample).sample(frac=1, random_state=seed + 2).reset_index(drop=True)
    sample["item_no"] = np.arange(1, len(sample) + 1)
    second = np.random.default_rng(seed + 3).choice(len(sample), size=min(second_size, len(sample)), replace=False)
    sample["second"] = False
    sample.loc[second, "second"] = True
    columns = ["item_no", "note_id", "subject_id", "group"]
    return pilot[columns], sample[columns + ["second"]]


def seal(sample: pd.DataFrame, guideline_sha256: str, queue: str, seed: int = WP6_SEED) -> str:
    lines = sorted(f"{r.note_id}|{r.group}|{r.item_no}|{bool(r.second)}" for r in sample.itertuples())
    header = f"{WP6_VERSION}|seed={seed}|guideline_sha256={guideline_sha256}|queue={queue}"
    return hashlib.sha256("\n".join([header, *lines]).encode("utf-8")).hexdigest()


def reading_sheet(items: pd.DataFrame, exam_name: pd.Series, report_text: pd.Series) -> pd.DataFrame:
    """Sheet in reading order: item number, exam name, report text and empty answer columns (no group, no score)."""
    sheet = pd.DataFrame({"item_no": items["item_no"].to_numpy(),
                          "exam_name": exam_name.reindex(items["note_id"]).fillna("").to_numpy(),
                          "report_text": report_text.reindex(items["note_id"]).fillna("").to_numpy()})
    for column in ("label", "type", "comment"):
        sheet[column] = ""
    return sheet.sort_values("item_no")[SHEET_COLUMNS]


def normalise_labels(raw: pd.DataFrame, expected_items, complete: bool = True) -> pd.DataFrame:
    """Labels of a filled sheet: item number, label (A / B / N / U) and type (for A and B); checked, no text kept."""
    frame = raw.copy()
    frame["item_no"] = pd.to_numeric(frame["item_no"].astype(str).str.strip(), errors="coerce")
    if frame["item_no"].isna().any():
        raise ValueError("a row has no valid item number")
    frame["item_no"] = frame["item_no"].astype(int)
    frame["label"] = frame["label"].astype(str).str.strip().str.upper()
    frame["type"] = frame.get("type", pd.Series("", index=frame.index)).astype(str).str.strip().str.lower()
    frame = frame[frame["label"] != ""]
    bad = sorted(set(frame["label"]) - set(LABELS))
    if bad:
        raise ValueError(f"labels must be one of {LABELS}; found {bad}")
    bad_types = sorted(set(frame.loc[frame["label"].isin(["A", "B"]), "type"]) - set(TYPES))
    if bad_types:
        raise ValueError(f"for A and B the type must be one of {TYPES}; found {bad_types}")
    if frame["item_no"].duplicated().any():
        raise ValueError("an item number appears twice")
    unknown = sorted(set(frame["item_no"]) - set(expected_items))
    if unknown:
        raise ValueError(f"item numbers not in this sheet: {unknown[:5]}")
    missing = sorted(set(expected_items) - set(frame["item_no"]))
    if complete and missing:
        raise ValueError(f"{len(missing)} items have no label yet (first: {missing[:5]})")
    return frame[["item_no", "label", "type"]].sort_values("item_no").reset_index(drop=True)


def show(n) -> object:
    n = int(n)
    return 0 if n == 0 else ("<10" if n < MIN_CELL else n)


def share(k: int, n: int) -> dict:
    p = k / n if n else math.nan
    low, high = wilson(p, n)
    return {"estimate_%": round(100 * p, 1), "ci95_%": [round(100 * low, 1), round(100 * high, 1)],
            "count": show(k), "read": show(n)}


def newcombe(k1: int, n1: int, k2: int, n2: int) -> list:
    """Difference p1 - p2 with Newcombe's hybrid score interval (method 10), in percentage points."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(p1, n1)
    l2, u2 = wilson(p2, n2)
    d = p1 - p2
    low = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    high = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return [round(100 * d, 1), round(100 * low, 1), round(100 * high, 1)]


def analyse(key: pd.DataFrame, primary: pd.DataFrame, second: pd.DataFrame | None, precision_3_pct: float) -> dict:
    """The analysis of protocol 6l. ``precision_3_pct``: precision (%) at 3 % of the queue the sample was drawn from."""
    items = key.merge(primary, on="item_no", how="left", validate="one_to_one")
    judged = items[items["label"].isin(["A", "B", "N"])]
    out = {"items_read": show(items["label"].notna().sum()), "unclear_U": show((items["label"] == "U").sum())}
    p = precision_3_pct / 100
    for name, positive in (("primary_A", ["A"]), ("secondary_A_or_B", ["A", "B"])):
        k = {g: int(judged.loc[judged["group"] == g, "label"].isin(positive).sum()) for g in GROUPS}
        n = {g: int((judged["group"] == g).sum()) for g in GROUPS}
        diff = newcombe(k["T"], n["T"], k["C"], n["C"])
        q_low, q_high = wilson(k["T"] / n["T"], n["T"])
        q = k["T"] / n["T"]
        out[name] = {
            "share_T": share(k["T"], n["T"]), "share_C": share(k["C"], n["C"]),
            "difference_T_minus_C_points": diff,
            "queue_finds_problems_beyond_background": bool(diff[1] > 0),
            "corrected_precision_at_3_%": [round(100 * (p + (1 - p) * x), 1) for x in (q, q_low, q_high)],
            "corrected_precision_excess_only_at_3_%": [round(100 * (p + (1 - p) * max(0.0, x / 100)), 1) for x in diff],
        }
    types = judged[judged["label"].isin(["A", "B"])]
    out["types_A_or_B"] = {g: {t: show(((types["group"] == g) & (types["type"] == t)).sum()) for t in TYPES} for g in GROUPS}
    if second is not None and len(second):
        double = second.merge(primary, on="item_no", suffixes=("_2", "_1"))
        first_a, second_a = double["label_1"].eq("A"), double["label_2"].eq("A")
        out["agreement_A_vs_not_A"] = {"items": show(len(double)),
                                       "raw_agreement_%": round(100 * float((first_a == second_a).mean()), 1),
                                       "kappa": round(float(cohen_kappa(first_a, second_a)), 3)}
    out["measured_precision_at_3_%"] = round(precision_3_pct, 2)
    return out
