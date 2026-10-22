"""Frame, strata and sample draw of the manual audit of the type-A rule (decision record C7, section 8.1).

Why this module exists
----------------------
The audit design of C7 section 8.1 is a stratified random sample of the training addenda. This module holds the
parts that need no report text, so that they can be tested with synthetic data: the strata, the early / late
split, the allocation, the draw with a fixed seed, the reading order, the second reader's subset and the seal
that proves the sample was fixed before anything was read. The tools ``tools/audit_frame_counts.py`` and
``tools/audit_draw_sample.py`` do the reading of the local files and call these functions.

Rules (all fixed here, before any draw)
---------------------------------------
- Frame: the training addenda, that is the training reports with ``has_addendum`` = 1 (one addendum per report).
- Strata: ``flagged`` (type-A rule C7-v1 = 1), ``unflagged_biopsy`` and ``unflagged_other`` (rule = 0; biopsy exam by the
  name pattern of the EDA, section 2.1 of the C7 record) and ``census`` (the addenda that contain "discordan" and are
  not matched by the rule; all of them are read, they are not sampled).
- Periods: ``early`` = approximate exam period up to 2013, ``late`` = 2014 onwards (``addenda.periods``).
- Allocation: the targets of C7 section 8.1 (150 / 100 / 200), half in each period; a cell that has fewer patients
  than its half gives all of them and the difference goes to the other period of the same stratum.
- Two stages in every cell: a simple random sample of the cell's patients, then one of the patient's items in the
  cell at random. So at most one item per patient and cell; the cells are drawn independently, so a patient can
  appear in more than one cell (the census does not use up patients either).
- Reading order: every initial part of the order is itself a stratified random sample (items are interleaved in
  proportion to the cell sizes); the census items are placed at random positions.
- Second reader: a simple random sample of 60 items of the main sample (not the census).
- Weights: the inverse of the exact inclusion probability, that is patients of the cell divided by drawn patients,
  times the patient's items in the cell. Overall estimates use them as ratio (Hajek) estimates.
- Seed: ``AUDIT_SEED``, a project constant (not the per-person ``seed`` of ``config.yaml``).

Nothing here sees report text. The functions take and return pandas objects with note ids; those stay local.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

import numpy as np
import pandas as pd

from addenda.periods import exam_period

AUDIT_FRAME_VERSION = "audit-frame-v2"
AUDIT_SEED = 20261019

STRATA = ("flagged", "unflagged_biopsy", "unflagged_other")
CENSUS = "census"
PERIODS = ("early", "late")
TARGETS = {"flagged": 150, "unflagged_biopsy": 100, "unflagged_other": 200}
SECOND_READER_SIZE = 60
EARLY_PERIOD_LABELS = ("<=2010", "2011-2013")   # the first two bins of addenda.periods; the rest is late

# Exam groups of the EDA (notebooks 03_eda_B and 03_eda_Combination, section 2.2d), on the upper-cased main exam name.
BREAST_PROCEDURE_RE = re.compile(r"BREAST.*(?:BX|BIOPSY)|MAMMO.*BIOPSY|STEREOTACTIC|POST PROCEDURE MAMMO|SPECIMEN")
OTHER_BIOPSY_RE = re.compile(r"\bBX\b|BIOPSY|BIOSPY")

FRAME_COLUMNS = ["note_id", "subject_id", "type_a", "main_exam_name", "approx_exam_year"]


def biopsy_exam(main_exam_name: pd.Series) -> pd.Series:
    """True for breast procedures and other biopsies (the two biopsy groups of the EDA); a missing name is False."""
    name = main_exam_name.fillna("").astype(str).str.upper()
    breast = name.str.contains(BREAST_PROCEDURE_RE, regex=True)
    other = ~breast & name.str.contains(OTHER_BIOPSY_RE, regex=True)
    return (breast | other).astype(bool)


def audit_period(approx_exam_year: pd.Series) -> pd.Series:
    """``early`` / ``late`` from the coarse exam period; ``unknown`` if the year is missing."""
    period = exam_period(approx_exam_year).astype("object")
    out = period.map(lambda p: "unknown" if pd.isna(p) else ("early" if p in EARLY_PERIOD_LABELS else "late"))
    return out.astype("object")


def assign_strata(frame: pd.DataFrame, discordan_ids: Iterable[str]) -> pd.DataFrame:
    """Add ``stratum`` and ``period`` to the frame (one row per training addendum)."""
    missing = [c for c in FRAME_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"frame lacks columns: {missing}")
    if not frame["note_id"].is_unique:
        raise ValueError("note_id must be unique in the frame.")
    if not frame["type_a"].isin([0, 1]).all():
        raise ValueError("type_a must be 0 or 1 for every row.")
    discordan = set(discordan_ids)
    unknown = discordan - set(frame["note_id"])
    if unknown:
        raise ValueError(f"{len(unknown)} census ids are not in the frame.")
    out = frame.copy()
    is_census = out["note_id"].isin(discordan)
    if (is_census & out["type_a"].eq(1)).any():
        raise ValueError("a census addendum is matched by the type-A rule; the census is defined as 'not matched'.")
    biopsy = biopsy_exam(out["main_exam_name"])
    stratum = np.select(
        [is_census, out["type_a"].eq(1), biopsy],
        [CENSUS, "flagged", "unflagged_biopsy"],
        default="unflagged_other",
    )
    out["stratum"] = stratum
    out["period"] = audit_period(out["approx_exam_year"])
    return out


def frame_counts(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Items and distinct patients per stratum and period (exact numbers; the tools hide the small ones)."""
    order = [*STRATA, CENSUS]
    items = frame.groupby(["stratum", "period"]).size().unstack(fill_value=0)
    patients = frame.groupby(["stratum", "period"])["subject_id"].nunique().unstack(fill_value=0)
    columns = [*PERIODS, "unknown"]
    items = items.reindex(index=order, columns=columns, fill_value=0)
    patients = patients.reindex(index=order, columns=columns, fill_value=0)
    return {"items": items, "patients": patients}


def plan_allocation(available: dict[tuple[str, str], int], targets: dict[str, int] | None = None) -> dict:
    """Items to draw per (stratum, period) cell, from the distinct patients each cell offers.

    Half of the target goes to each period. A cell that offers fewer gives all it has and the other period of the
    same stratum receives the difference, as far as it can. ``short`` lists the strata that cannot reach the target.
    """
    targets = dict(TARGETS if targets is None else targets)
    plan: dict[tuple[str, str], int] = {}
    short: list[str] = []
    for stratum, total in targets.items():
        half = total // 2
        offer = {p: int(available.get((stratum, p), 0)) for p in PERIODS}
        take = {p: min(half, offer[p]) for p in PERIODS}
        for p, other in (("early", "late"), ("late", "early")):
            if take[p] < half:
                take[other] = min(total - take[p], offer[other])
        if sum(take.values()) < total:
            short.append(stratum)
        for p in PERIODS:
            plan[(stratum, p)] = take[p]
    return {"plan": plan, "short": short}


def draw_sample(frame: pd.DataFrame, plan: dict[tuple[str, str], int], seed: int = AUDIT_SEED) -> tuple[pd.DataFrame, dict]:
    """Draw the sample: census in full, then in every cell of the plan a random sample of patients and one random item each.

    Returns ``(sample, report)``. ``sample`` has ``note_id``, ``subject_id``, ``stratum``, ``period``, ``weight``,
    ``cell_rank`` (position within the cell, in the order drawn). ``report`` has the planned and the drawn size
    of every cell.
    """
    rng = np.random.default_rng(seed)
    parts = []
    census = frame.loc[frame["stratum"].eq(CENSUS)].sort_values("note_id").copy()
    census["weight"] = 1.0
    census["cell_rank"] = np.arange(len(census))
    parts.append(census)

    report: dict[tuple[str, str], dict] = {}
    for cell in [(s, p) for s in STRATA for p in PERIODS]:
        stratum, period = cell
        in_cell = frame.loc[frame["stratum"].eq(stratum) & frame["period"].eq(period)].sort_values("note_id")
        wanted = int(plan.get(cell, 0))
        patients = np.sort(in_cell["subject_id"].unique())
        picked = patients[rng.permutation(len(patients))[:wanted]]
        shuffled = in_cell.iloc[rng.permutation(len(in_cell))]
        one_per_patient = shuffled.drop_duplicates("subject_id", keep="first").set_index("subject_id")
        chosen = one_per_patient.loc[picked].reset_index()
        items_per_patient = in_cell.groupby("subject_id").size()
        if len(chosen):
            chosen["weight"] = len(patients) / len(chosen) * items_per_patient.loc[chosen["subject_id"]].to_numpy()
        else:
            chosen["weight"] = np.nan
        chosen["cell_rank"] = np.arange(len(chosen))
        parts.append(chosen)
        report[cell] = {"planned": wanted, "drawn": int(len(chosen)), "frame_items": int(len(in_cell)),
                        "frame_patients": int(len(patients))}
    sample = pd.concat(parts, ignore_index=True)[["note_id", "subject_id", "stratum", "period", "weight", "cell_rank"]]
    return sample, report


def assign_reading_order(sample: pd.DataFrame, seed: int = AUDIT_SEED) -> pd.DataFrame:
    """Add ``read_order`` (1..N). Every initial part is a stratified random sample; census items sit at random places."""
    rng = np.random.default_rng(seed + 1)
    out = sample.copy()
    drawn = out.groupby(["stratum", "period"])["note_id"].transform("size")
    jitter = rng.random(len(out))
    key = (out["cell_rank"].to_numpy() + jitter) / drawn.to_numpy()
    census = out["stratum"].eq(CENSUS).to_numpy()
    key = np.where(census, rng.random(len(out)), key)
    out["read_order"] = pd.Series(key, index=out.index).rank(method="first").astype(int)
    return out.sort_values("read_order").reset_index(drop=True)


def second_reader_subset(sample: pd.DataFrame, size: int = SECOND_READER_SIZE, seed: int = AUDIT_SEED) -> pd.DataFrame:
    """Add ``second_reader`` (0 / 1) and ``reader2_order`` (1..size, 0 otherwise): a random subset of the main sample."""
    rng = np.random.default_rng(seed + 2)
    out = sample.copy()
    main = out.index[~out["stratum"].eq(CENSUS)].to_numpy()
    if len(main) < size:
        raise ValueError(f"the main sample has {len(main)} items, fewer than the {size} of the second reader.")
    picked = rng.permutation(main)[:size]
    out["second_reader"] = 0
    out["reader2_order"] = 0
    out.loc[picked, "second_reader"] = 1
    out.loc[picked, "reader2_order"] = np.arange(1, size + 1)
    return out


def seal(sample: pd.DataFrame, seed: int = AUDIT_SEED, extra: str = "") -> str:
    """SHA-256 of the sample (ids, strata, periods, orders), the seed, the version and ``extra`` (e.g. the guideline hash).

    The same sample gives the same hash whatever the row order; changing one item or one position changes it.
    """
    columns = ["note_id", "stratum", "period", "read_order", "second_reader", "reader2_order"]
    lines = sorted("|".join(str(row[c]) for c in columns) for row in sample[columns].to_dict("records"))
    header = f"{AUDIT_FRAME_VERSION}|seed={seed}|{extra}"
    return hashlib.sha256(("\n".join([header, *lines])).encode("utf-8")).hexdigest()


def reading_sheet(sample: pd.DataFrame, exam_name: pd.Series, report_text: pd.Series, addendum_text: pd.Series,
                  reader: int = 1) -> pd.DataFrame:
    """The sheet a reader sees: item number, exam name, original report, addendum and empty label columns.

    No note id, subject id, stratum, period, flag or weight. Reader 1 reads every item in ``read_order``; reader 2
    reads the second-reader subset in its own order. The three series are indexed by ``note_id``.
    """
    if reader == 1:
        rows = sample.sort_values("read_order")
        numbers = rows["read_order"]
    elif reader == 2:
        rows = sample.loc[sample["second_reader"].eq(1)].sort_values("reader2_order")
        numbers = rows["reader2_order"]
    else:
        raise ValueError("reader must be 1 or 2.")
    ids = rows["note_id"]
    sheet = pd.DataFrame({
        "item_no": numbers.to_numpy(),
        "exam_name": exam_name.reindex(ids).to_numpy(),
        "report_text": report_text.reindex(ids).to_numpy(),
        "addendum_text": addendum_text.reindex(ids).to_numpy(),
        "label": "",          # A / B / C / unclear
        "also_A": "",         # x if the addendum also contains pathology correlation
        "comment": "",
    })
    return sheet.reset_index(drop=True)