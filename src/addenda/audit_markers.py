"""Stage 2 of the manual audit: the planned-marker flags that define c3 (decision record C7, section 8.1, "Stage 2").

Why this module exists
----------------------
Stage 1 checks the type-A rule on the addendum text. Stage 2 checks the flags on the original report that turn c1
into c3: the announcement rule, and whether the addenda of reports with a comparison-pending or a BI-RADS 0 /
prior-retrieval marker are the planned addenda the marker says they are. This module holds the parts that need no
report text (frame, strata, draw, order, second readings, seal, answers, analysis), so that they can be tested with
synthetic data. ``tools/audit_stage2.py`` and ``tools/audit_stage2_pilot.py`` read the local files and call these functions.

Rules (all fixed here, before any draw)
---------------------------------------
- Frame: the training reports, addendum-only reports excluded, with the flags of ``text_features_R1.parquet``
  (``F2-F5-v2``) and the outcomes of ``dataset.parquet``.
- Strata, exclusive, in this priority: ``announced`` (announcement flag = 1); ``mention_not_announced`` (the cleaned
  text mentions an addendum, outside an attending-review header, and the flag is 0); ``pending_unplanned`` (comparison
  pending and c1 = 1, not in the first two); ``birads_retrieval_unplanned`` (BI-RADS 0 or prior retrieval and c1 = 1,
  not in the first three).
- Sizes 80 / 40 / 30 / 30 (C7 section 8.1). No periods.
- Two stages in every stratum: a simple random sample of the stratum's patients, then one of the patient's reports in
  the stratum at random. Weights are the inverse exact inclusion probabilities; estimates are Hajek ratios.
- Reading order: every initial part is a stratified random sample.
- Second readings: a simple random sample of 60 items, shared by two second readers (A: odd ``reader2_order``,
  B: even), 30 each; any part of them is usable.
- Two questions for every item: ``q1_announced`` (does the report as the rule saw it say that an addendum will
  follow?) and ``q2_planned`` (only for reports with an addendum: does the addendum deliver what the report said was
  still outstanding at signing?). Answers: yes / no / unclear.
- Seed: ``STAGE2_SEED``, a project constant.
- Pilot: 20 training reports outside the sample (8 / 4 / 4 / 4, no report and no patient of the sample), own seed
  ``PILOT2_SEED``, read by two readers with the draft guideline before it is frozen; nothing enters the estimates.

Nothing here sees report text. The functions take and return pandas objects with note ids; those stay local.
"""
from __future__ import annotations

import hashlib
import math
import re

import numpy as np
import pandas as pd

from addenda.audit_analysis import cohen_kappa, wilson
from addenda.text import ADDENDUM_COLON_HEADER_RE

STAGE2_VERSION = "audit-stage2-v1"
STAGE2_SEED = 20261021
STRATA2 = ("announced", "mention_not_announced", "pending_unplanned", "birads_retrieval_unplanned")
TARGETS2 = {"announced": 80, "mention_not_announced": 40, "pending_unplanned": 30, "birads_retrieval_unplanned": 30}
SECOND_SIZE2 = 60
SECOND_ROLES = ("A", "B")
ROLES = ("P", "A", "B")
ANSWERS = ("yes", "no", "unclear")
PRECISION_LOWER_TARGET2 = 0.90
KAPPA_CLEARLY_POOR2 = 0.60
REPS2 = 2000
NO_ADDENDUM = "(no linked addendum)"
FRAME2_COLUMNS = ["note_id", "subject_id", "has_addendum", "has_unplanned_addendum", "marker_announced",
                  "marker_comparison_pending", "marker_birads0", "marker_prior_retrieval", "mention"]
KEY2_COLUMNS = ["note_id", "subject_id", "stratum", "has_addendum", "weight", "read_order", "second_reader",
                "reader2_order", "second_role"]
SHEET2_COLUMNS = ["task", "item_no", "exam_name", "report_text", "addendum_text", "q1_announced", "q2_planned", "comment"]
Q1_SHEET_COLUMNS = ["task", "item_no", "exam_name", "report_text", "q1_announced", "comment"]

_STEM_RE = re.compile(r"\baddend", re.IGNORECASE | re.ASCII)


def _blank_attending(match: re.Match) -> str:
    if "ATTENDING" in (match.group(1) or "").upper():
        return " " * len(match.group(0))
    return match.group(0)


def addendum_mentioned(text: str) -> bool:
    if not isinstance(text, str) or "addend" not in text.lower():
        return False
    return _STEM_RE.search(ADDENDUM_COLON_HEADER_RE.sub(_blank_attending, text)) is not None


def assign_strata2(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FRAME2_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"frame lacks columns: {missing}")
    if not frame["note_id"].is_unique:
        raise ValueError("note_id must be unique in the frame.")
    flags = [c for c in FRAME2_COLUMNS if c not in ("note_id", "subject_id")]
    for column in flags:
        if not frame[column].isin([0, 1, True, False]).all():
            raise ValueError(f"{column} must be 0 or 1 for every row.")
    out = frame.copy()
    for column in flags:
        out[column] = out[column].astype(int)
    if (out["has_unplanned_addendum"] > out["has_addendum"]).any():
        raise ValueError("c1 is 1 in a report without an addendum.")
    announced = out["marker_announced"].eq(1)
    mention = out["mention"].eq(1) & ~announced
    c1 = out["has_unplanned_addendum"].eq(1)
    pending = out["marker_comparison_pending"].eq(1) & c1 & ~announced & ~mention
    other = (out["marker_birads0"].eq(1) | out["marker_prior_retrieval"].eq(1)) & c1 & ~announced & ~mention & ~pending
    out["stratum"] = np.select([announced, mention, pending, other], list(STRATA2), default="")
    return out.loc[out["stratum"].ne("")].reset_index(drop=True)


def stage2_counts(staged: pd.DataFrame) -> pd.DataFrame:
    items = staged.groupby("stratum").size().reindex(STRATA2, fill_value=0)
    patients = staged.groupby("stratum")["subject_id"].nunique().reindex(STRATA2, fill_value=0)
    with_addendum = staged.groupby("stratum")["has_addendum"].sum().reindex(STRATA2, fill_value=0)
    return pd.DataFrame({"reports": items, "patients": patients, "with_addendum": with_addendum,
                         "target": pd.Series(TARGETS2)}).astype(int)


def draw_stage2(staged: pd.DataFrame, targets: dict | None = None, seed: int = STAGE2_SEED) -> tuple[pd.DataFrame, dict]:
    targets = dict(TARGETS2 if targets is None else targets)
    rng = np.random.default_rng(seed)
    parts, report = [], {}
    for stratum in STRATA2:
        in_stratum = staged.loc[staged["stratum"].eq(stratum)].sort_values("note_id")
        wanted = int(targets.get(stratum, 0))
        patients = np.sort(in_stratum["subject_id"].unique())
        picked = patients[rng.permutation(len(patients))[:wanted]]
        shuffled = in_stratum.iloc[rng.permutation(len(in_stratum))]
        one = shuffled.drop_duplicates("subject_id", keep="first").set_index("subject_id")
        chosen = one.loc[picked].reset_index()
        per_patient = in_stratum.groupby("subject_id").size()
        chosen["weight"] = (len(patients) / len(chosen) * per_patient.loc[chosen["subject_id"]].to_numpy()
                            if len(chosen) else np.nan)
        chosen["cell_rank"] = np.arange(len(chosen))
        parts.append(chosen)
        report[stratum] = {"planned": wanted, "drawn": int(len(chosen)), "frame_reports": int(len(in_stratum)),
                           "frame_patients": int(len(patients))}
    columns = ["note_id", "subject_id", "stratum", "has_addendum", "weight", "cell_rank"]
    return pd.concat(parts, ignore_index=True)[columns], report


def order_stage2(sample: pd.DataFrame, seed: int = STAGE2_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    out = sample.copy()
    drawn = out.groupby("stratum")["note_id"].transform("size").to_numpy()
    key = (out["cell_rank"].to_numpy() + rng.random(len(out))) / drawn
    out["read_order"] = pd.Series(key, index=out.index).rank(method="first").astype(int)
    return out.sort_values("read_order").reset_index(drop=True)


def second_readings(sample: pd.DataFrame, size: int = SECOND_SIZE2, seed: int = STAGE2_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 2)
    out = sample.copy()
    if len(out) < size:
        raise ValueError(f"the sample has {len(out)} items, fewer than the {size} second readings.")
    picked = rng.permutation(out.index.to_numpy())[:size]
    out["second_reader"] = 0
    out["reader2_order"] = 0
    out.loc[picked, "second_reader"] = 1
    out.loc[picked, "reader2_order"] = np.arange(1, size + 1)
    out["second_role"] = np.where(out["second_reader"].eq(0), "", np.where(out["reader2_order"] % 2 == 1, "A", "B"))
    return out


def seal2(sample: pd.DataFrame, seed: int = STAGE2_SEED, extra: str = "") -> str:
    columns = ["note_id", "stratum", "read_order", "second_reader", "reader2_order"]
    lines = sorted("|".join(str(row[c]) for c in columns) for row in sample[columns].to_dict("records"))
    header = f"{STAGE2_VERSION}|seed={seed}|{extra}"
    return hashlib.sha256("\n".join([header, *lines]).encode("utf-8")).hexdigest()


def role_rows(key: pd.DataFrame, role: str) -> pd.DataFrame:
    if role == "P":
        return key.sort_values("read_order").assign(task="primary")
    if role in SECOND_ROLES:
        return key.loc[key["second_role"].eq(role)].sort_values("reader2_order").assign(task="second")
    raise ValueError(f"role must be one of {', '.join(ROLES)}.")


def reading_sheet2(key: pd.DataFrame, role: str, exam_name: pd.Series, report_text: pd.Series,
                   addendum_text: pd.Series) -> pd.DataFrame:
    rows = role_rows(key, role)
    ids = rows["note_id"]
    addendum = addendum_text.reindex(ids).to_numpy()
    addendum = np.where(rows["has_addendum"].eq(1).to_numpy(), addendum, NO_ADDENDUM)
    return pd.DataFrame({
        "task": rows["task"].to_numpy(),
        "item_no": rows["read_order"].to_numpy(),
        "exam_name": exam_name.reindex(ids).to_numpy(),
        "report_text": report_text.reindex(ids).to_numpy(),
        "addendum_text": addendum,
        "q1_announced": "",
        "q2_planned": "",
        "comment": "",
    })


def q1_sheet(full: pd.DataFrame) -> pd.DataFrame:
    """Part 1 of the reading: the sheet without the addendum text and without the q2 column.

    ``q1_announced`` has to be answered from the report alone. The addendum is therefore not in the file the reader
    answers first; it appears only in the part-2 sheet, which is written after every q1 answer is in (``unblind_sheet``).
    """
    return full[Q1_SHEET_COLUMNS].copy()


def normalise_q1(sheet: pd.DataFrame) -> pd.DataFrame:
    """Item numbers, q1 answers and comments of a part-1 sheet, checked like ``normalise_answers``."""
    missing = [c for c in ("item_no", "q1_announced") if c not in sheet.columns]
    if missing:
        raise ValueError(f"the part-1 sheet lacks columns: {missing}")
    item_no = pd.to_numeric(sheet["item_no"], errors="coerce")
    if item_no.isna().any():
        raise ValueError(f"{int(item_no.isna().sum())} rows have no valid item number; do not change the item_no column.")
    values = sheet["q1_announced"].fillna("").astype(str).str.strip().str.lower().to_numpy()
    wrong = ~pd.Series(values).isin([*ANSWERS, ""])
    if wrong.any():
        raise ValueError(f"q1_announced: unknown answers at items {item_no.astype(int)[wrong.to_numpy()].tolist()[:10]}; "
                         f"allowed: {', '.join(ANSWERS)}.")
    comment = sheet["comment"].fillna("").astype(str) if "comment" in sheet.columns else pd.Series("", index=sheet.index)
    out = pd.DataFrame({"item_no": item_no.astype(int).to_numpy(), "q1_announced": values, "comment": comment.to_numpy()})
    if not out["item_no"].is_unique:
        raise ValueError("item numbers must be unique in a sheet.")
    return out


def check_q1_complete(q1: pd.DataFrame, expected_items) -> None:
    """Every item of the reader has a q1 answer: only then the addendum may be shown."""
    expected, have = set(expected_items), set(q1["item_no"])
    if have != expected:
        raise ValueError("the part-1 sheet does not hold exactly the items of this reader "
                         f"(missing: {sorted(expected - have)[:5] or 'none'}; extra: {sorted(have - expected)[:5] or 'none'}).")
    blank = q1.loc[q1["q1_announced"].eq(""), "item_no"].tolist()
    if blank:
        raise ValueError(f"{len(blank)} items have no q1 answer yet (items {sorted(blank)[:10]}). "
                         "The addendum texts are shown only after every q1 answer is saved.")


def unblind_sheet(full: pd.DataFrame, q1: pd.DataFrame) -> pd.DataFrame:
    """Part 2 of the reading: the full sheet with the q1 answers and comments of part 1 written in."""
    answers = q1.set_index("item_no")
    out = full.copy()
    out["q1_announced"] = out["item_no"].map(answers["q1_announced"]).to_numpy()
    out["comment"] = out["item_no"].map(answers["comment"]).fillna("").to_numpy()
    return out


def check_q1_locked(answers: pd.DataFrame, q1: pd.DataFrame) -> None:
    """The q1 answers of the final sheet are those saved before the addendum was shown."""
    saved = q1.set_index("item_no")["q1_announced"]
    changed = answers.loc[answers["q1_announced"] != answers["item_no"].map(saved), "item_no"].tolist()
    if changed:
        raise ValueError(f"q1_announced was changed after the addendum was shown (items {sorted(changed)[:10]}). "
                         "q1 answers are never changed once part 2 exists.")


def normalise_answers(sheet: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in ("item_no", "q1_announced", "q2_planned") if c not in sheet.columns]
    if missing:
        raise ValueError(f"the sheet lacks columns: {missing}")
    item_no = pd.to_numeric(sheet["item_no"], errors="coerce")
    if item_no.isna().any():
        raise ValueError(f"{int(item_no.isna().sum())} rows have no valid item number; do not change the item_no column.")
    out = pd.DataFrame({"item_no": item_no.astype(int).to_numpy()})
    for column in ("q1_announced", "q2_planned"):
        values = sheet[column].fillna("").astype(str).str.strip().str.lower().to_numpy()
        wrong = ~pd.Series(values).isin([*ANSWERS, ""])
        if wrong.any():
            raise ValueError(f"{column}: unknown answers at items {out.loc[wrong.to_numpy(), 'item_no'].tolist()[:10]}; "
                             f"allowed: {', '.join(ANSWERS)}.")
        out[column] = values
    if not out["item_no"].is_unique:
        raise ValueError("item numbers must be unique in a sheet.")
    return out


def check_answers(answers: pd.DataFrame, key: pd.DataFrame, role: str, complete: bool = False) -> None:
    expected = set(role_rows(key, role)["read_order"])
    have = set(answers["item_no"])
    if have != expected:
        raise ValueError(f"reader {role}: the sheet does not hold exactly the items of this reader "
                         f"(missing: {sorted(expected - have)[:5] or 'none'}; extra: {sorted(have - expected)[:5] or 'none'}).")
    with_addendum = answers["item_no"].map(key.set_index("read_order")["has_addendum"]).eq(1)
    stray = answers.loc[~with_addendum & answers["q2_planned"].ne(""), "item_no"].tolist()
    if stray:
        raise ValueError(f"reader {role}: q2_planned is filled for reports without an addendum (items {stray[:10]}).")
    half = answers.loc[(answers["q1_announced"].eq("")) & answers["q2_planned"].ne(""), "item_no"].tolist()
    if half:
        raise ValueError(f"reader {role}: q2_planned without q1_announced (items {half[:10]}).")
    if complete:
        blank = answers.loc[answers["q1_announced"].eq("") | (with_addendum & answers["q2_planned"].eq("")), "item_no"]
        if len(blank):
            raise ValueError(f"reader {role}: {len(blank)} items are not answered (items {sorted(blank.tolist())[:10]}).")


def design2(staged: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    frame = staged.set_index("note_id")
    unknown = set(key["note_id"]) - set(frame.index)
    if unknown:
        raise RuntimeError(f"{len(unknown)} sampled items are not in the frame: the frame changed since the draw.")
    items = key.copy()
    if not (frame.loc[items["note_id"], "stratum"].to_numpy() == items["stratum"].to_numpy()).all():
        raise RuntimeError("the stratum of a sampled item changed since the draw.")
    stratum_reports = staged.groupby("stratum").size()
    stratum_patients = staged.groupby("stratum")["subject_id"].nunique()
    per_patient = staged.groupby(["stratum", "subject_id"]).size()
    items["stratum_reports"] = items["stratum"].map(stratum_reports).astype(int)
    items["stratum_patients"] = items["stratum"].map(stratum_patients).astype(int)
    items["items_in_stratum"] = per_patient.reindex(list(zip(items["stratum"], items["subject_id"]))).to_numpy().astype(int)
    drawn = items.groupby("stratum")["note_id"].transform("size")
    expected = items["stratum_patients"] / drawn * items["items_in_stratum"]
    if not np.allclose(items["weight"].to_numpy(), expected.to_numpy()):
        raise RuntimeError("the weights of the key do not match the frame: the frame changed since the draw.")
    return items


def answer_value(values: pd.Series) -> pd.Series:
    return values.map({"yes": 1.0, "no": 0.0}).astype(float)


def final_answers(items: pd.DataFrame, primary: pd.DataFrame, second_a: pd.DataFrame | None, second_b: pd.DataFrame | None,
                  consensus: pd.DataFrame | None, allow_partial: bool = False) -> tuple[pd.DataFrame, dict]:
    p = primary.set_index("item_no")
    ordered = items.sort_values("read_order").reset_index(drop=True)
    with_addendum = ordered["has_addendum"].eq(1)
    q1 = ordered["read_order"].map(p["q1_announced"]).fillna("")
    q2 = ordered["read_order"].map(p["q2_planned"]).fillna("")
    done = q1.ne("") & (~with_addendum | q2.ne(""))
    if not done.all():
        if not allow_partial:
            raise RuntimeError(f"{int((~done).sum())} items are not answered by the primary reader; finish the reading "
                               "or use the longest answered prefix on purpose.")
        stop = int(np.argmin(done.to_numpy()))
        ordered, q1, q2 = ordered.iloc[:stop].copy(), q1.iloc[:stop], q2.iloc[:stop]
    ordered["q1"] = q1.to_numpy()
    ordered["q2"] = q2.to_numpy()
    seconds = [s for s in (second_a, second_b) if s is not None]
    second = pd.concat(seconds, ignore_index=True) if seconds else pd.DataFrame(columns=["item_no", "q1_announced", "q2_planned"])
    s = second.set_index("item_no")
    double = ordered.loc[ordered["second_reader"].eq(1)].copy()
    double["second_q1"] = double["read_order"].map(s["q1_announced"]).fillna("").to_numpy()
    double["second_q2"] = double["read_order"].map(s["q2_planned"]).fillna("").to_numpy()
    double = double.loc[double["second_q1"].ne("")]
    disagree = double.loc[(double["q1"] != double["second_q1"]) | (double["q2"] != double["second_q2"])]
    if len(disagree):
        if consensus is None:
            raise RuntimeError(f"{len(disagree)} double-read items disagree and there is no consensus sheet; "
                               f"item numbers: {sorted(disagree['read_order'].tolist())}.")
        agreed = consensus.set_index("item_no")
        lacking = sorted(set(disagree["read_order"]) - set(agreed.index[agreed["q1_announced"].ne("")]))
        if lacking:
            raise RuntimeError(f"the consensus sheet lacks items {lacking}.")
        rows = ordered["read_order"].isin(disagree["read_order"])
        ordered.loc[rows, "q1"] = ordered.loc[rows, "read_order"].map(agreed["q1_announced"]).to_numpy()
        ordered.loc[rows, "q2"] = ordered.loc[rows, "read_order"].map(agreed["q2_planned"]).fillna("").to_numpy()
    ordered["y1"] = answer_value(ordered["q1"])
    ordered["y2"] = answer_value(ordered["q2"]).where(ordered["has_addendum"].eq(1))
    info = {"items_read": int(len(ordered)), "items_planned": int(len(items)), "complete": len(ordered) == len(items),
            "double_read": int(len(double)), "disagreements": int(len(disagree))}
    return ordered, {"info": info, "double": double}


def stratum_share(items: pd.DataFrame, stratum: str, column: str) -> dict:
    cell = items.loc[items["stratum"].eq(stratum)]
    used = cell.loc[cell[column].notna()]
    n = len(used)
    if n == 0:
        return {"estimate": math.nan, "ci95": [math.nan, math.nan], "n": 0}
    k = used["items_in_stratum"].to_numpy(dtype=float)
    y = used[column].to_numpy(dtype=float)
    mean = float(np.sum(k * y) / np.sum(k))
    variance = 0.0
    if n > 1:
        fpc = max(0.0, 1 - len(cell) / float(cell["stratum_patients"].iloc[0]))
        variance = fpc * n / (n - 1) * float(np.sum((k * (y - mean)) ** 2)) / float(np.sum(k)) ** 2
    n_eff = mean * (1 - mean) / variance if variance > 0 else float(n)
    return {"estimate": mean, "ci95": list(wilson(mean, n_eff)), "n": n}


def recall_announcement(items: pd.DataFrame, reps: int = REPS2, seed: int = STAGE2_SEED + 3, column: str = "y1") -> dict:
    sizes = items.drop_duplicates("stratum").set_index("stratum")["stratum_reports"]
    flagged = stratum_share(items, "announced", column)["estimate"]
    missed = stratum_share(items, "mention_not_announced", column)["estimate"]
    size_a = float(sizes.get("announced", 0))
    size_b = float(sizes.get("mention_not_announced", 0))
    if not (np.isfinite(flagged) and np.isfinite(missed)):
        return {"estimate": math.nan, "ci95": [math.nan, math.nan]}
    true_a, true_b = size_a * flagged, size_b * missed
    point = true_a / (true_a + true_b) if true_a + true_b > 0 else math.nan
    rng = np.random.default_rng(seed)
    totals = {}
    for stratum, size in (("announced", size_a), ("mention_not_announced", size_b)):
        used = items.loc[items["stratum"].eq(stratum) & items[column].notna(), column]
        x, n = int(used.sum()), int(len(used))
        rate = rng.beta(x + 0.5, n - x + 0.5, reps)
        totals[stratum] = x + rng.binomial(max(int(size) - n, 0), rate)
    with np.errstate(divide="ignore", invalid="ignore"):
        draws = totals["announced"] / (totals["announced"] + totals["mention_not_announced"])
    draws = draws[np.isfinite(draws)]
    if not len(draws) or not np.isfinite(point):
        return {"estimate": point, "ci95": [math.nan, math.nan]}
    low, high = float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))
    return {"estimate": point, "ci95": [min(low, point), max(high, point)]}


def agreement2(double: pd.DataFrame, reps: int = REPS2, seed: int = STAGE2_SEED + 4) -> dict:
    out = {}
    for name, first, second in (("q1", "q1", "second_q1"), ("q2", "q2", "second_q2")):
        a = answer_value(double[first]) if len(double) else pd.Series(dtype=float)
        b = answer_value(double[second]) if len(double) else pd.Series(dtype=float)
        usable = a.notna() & b.notna()
        x, y = a[usable].to_numpy(), b[usable].to_numpy()
        kappa = cohen_kappa(x, y)
        rng = np.random.default_rng(seed)
        values = np.asarray([cohen_kappa(x[pick], y[pick]) for pick in
                             (rng.integers(0, len(x), len(x)) for _ in range(reps if len(x) else 0))], dtype=float)
        values = values[np.isfinite(values)]
        out[name] = {"items": int(usable.sum()), "kappa": kappa,
                     "kappa_ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))] if len(values) else [math.nan, math.nan],
                     "percent_agreement": float(np.mean(x == y)) if len(x) else math.nan}
    out["clearly_poor"] = bool(np.isfinite(out["q1"]["kappa"]) and out["q1"]["kappa"] < KAPPA_CLEARLY_POOR2)
    return out


def analyse2(items: pd.DataFrame, double: pd.DataFrame, reps: int = REPS2) -> dict:
    precision = stratum_share(items, "announced", "y1")
    recall = recall_announcement(items, reps) if reps else {"estimate": recall_announcement(items, 1)["estimate"],
                                                             "ci95": [math.nan, math.nan]}
    sensitivity = {}
    for name, value in (("unclear_as_yes", 1.0), ("unclear_as_no", 0.0)):
        variant = items.assign(y1=items["y1"].where(items["q1"].ne("unclear"), value))
        sensitivity[name] = {"precision": stratum_share(variant, "announced", "y1")["estimate"],
                             "recall": recall_announcement(variant, 1)["estimate"]}
    met = bool(np.isfinite(precision["ci95"][0]) and precision["ci95"][0] >= PRECISION_LOWER_TARGET2)
    return {
        "announcement_precision": {**precision, "target_lower": PRECISION_LOWER_TARGET2, "met": met},
        "announcement_recall": recall,
        "planned_share": {s: stratum_share(items, s, "y2") for s in STRATA2},
        "unclear_q1": int(items["q1"].eq("unclear").sum()),
        "unclear_q2": int(items["q2"].eq("unclear").sum()),
        "sensitivity_unclear": sensitivity,
        "agreement": agreement2(double, reps),
        "announcement_target_met": met,
    }


PILOT2_VERSION = "audit-stage2-pilot-v1"
PILOT2_SEED = 20261022
PILOT2_SIZES = {"announced": 8, "mention_not_announced": 4, "pending_unplanned": 4, "birads_retrieval_unplanned": 4}


def pilot2_selection(staged: pd.DataFrame, sample: pd.DataFrame, sizes: dict | None = None,
                     seed: int = PILOT2_SEED) -> pd.DataFrame:
    sizes = PILOT2_SIZES if sizes is None else sizes
    rng = np.random.default_rng(seed)
    banned = set(sample["note_id"].astype(str))
    used = set(sample["subject_id"].astype(str))
    chosen = []
    for stratum, size in sizes.items():
        pool = staged.loc[staged["stratum"].eq(stratum)].copy()
        pool["note_id"] = pool["note_id"].astype(str)
        pool["subject_id"] = pool["subject_id"].astype(str)
        pool = pool.loc[~pool["note_id"].isin(banned) & ~pool["subject_id"].isin(used)]
        pool = pool.sort_values("note_id").reset_index(drop=True)
        pool = pool.iloc[rng.permutation(len(pool))].drop_duplicates("subject_id")
        if len(pool) < size:
            raise ValueError(f"the pilot needs {size} reports of stratum {stratum} but only {len(pool)} patients are left.")
        picked = pool.iloc[:size]
        chosen.append(picked[["note_id", "subject_id", "has_addendum"]].assign(stratum=stratum))
        used |= set(picked["subject_id"])
    out = pd.concat(chosen, ignore_index=True)
    out = out.iloc[rng.permutation(len(out))].reset_index(drop=True)
    out.insert(0, "item_no", np.arange(1, len(out) + 1))
    return out


def pilot2_hash(selection: pd.DataFrame, seed: int = PILOT2_SEED) -> str:
    lines = sorted(f"{row.item_no}|{row.note_id}|{row.stratum}" for row in selection.itertuples())
    return hashlib.sha256("\n".join([f"{PILOT2_VERSION}|seed={seed}", *lines]).encode("utf-8")).hexdigest()


def pilot2_sheet(selection: pd.DataFrame, exam_name: pd.Series, report_text: pd.Series,
                 addendum_text: pd.Series) -> pd.DataFrame:
    ids = selection["note_id"]
    addendum = np.where(selection["has_addendum"].eq(1).to_numpy(), addendum_text.reindex(ids).to_numpy(), NO_ADDENDUM)
    return pd.DataFrame({
        "task": "pilot",
        "item_no": selection["item_no"].to_numpy(),
        "exam_name": exam_name.reindex(ids).to_numpy(),
        "report_text": report_text.reindex(ids).to_numpy(),
        "addendum_text": addendum,
        "q1_announced": "",
        "q2_planned": "",
        "comment": "",
    })


def check_pilot_answers(answers: pd.DataFrame, selection: pd.DataFrame, who: str) -> None:
    expected = set(selection["item_no"])
    have = set(answers["item_no"])
    if have != expected:
        raise ValueError(f"{who}: the sheet does not hold exactly the pilot items "
                         f"(missing: {sorted(expected - have)[:5] or 'none'}; extra: {sorted(have - expected)[:5] or 'none'}).")
    with_addendum = answers["item_no"].map(selection.set_index("item_no")["has_addendum"]).eq(1)
    blank = answers.loc[answers["q1_announced"].eq("") | (with_addendum & answers["q2_planned"].eq("")), "item_no"]
    if len(blank):
        raise ValueError(f"{who}: {len(blank)} items are not answered yet (items {sorted(blank.tolist())[:10]}).")
    stray = answers.loc[~with_addendum & answers["q2_planned"].ne(""), "item_no"].tolist()
    if stray:
        raise ValueError(f"{who}: q2_planned is filled for reports without an addendum (items {stray[:10]}).")


def compare_pilot2(answers_a: pd.DataFrame, answers_b: pd.DataFrame, selection: pd.DataFrame) -> dict:
    check_pilot_answers(answers_a, selection, "reader 1")
    check_pilot_answers(answers_b, selection, "reader 2")
    a = answers_a.sort_values("item_no").reset_index(drop=True)
    b = answers_b.sort_values("item_no").reset_index(drop=True)
    out = {"items": int(len(a)), "with_addendum": int(selection["has_addendum"].eq(1).sum())}
    for question in ("q1_announced", "q2_planned"):
        x, y = answer_value(a[question]), answer_value(b[question])
        usable = x.notna() & y.notna()
        answered = a[question].ne("") & b[question].ne("")
        kappa = cohen_kappa(x[usable].to_numpy(), y[usable].to_numpy())
        out[question] = {
            "answered_by_both": int(answered.sum()),
            "same_answer": int((a[question].eq(b[question]) & answered).sum()),
            "unclear": {"reader_1": int(a[question].eq("unclear").sum()), "reader_2": int(b[question].eq("unclear").sum())},
            "kappa_indicative": None if not np.isfinite(kappa) else float(kappa),
        }
    differ = a["q1_announced"].ne(b["q1_announced"]) | a["q2_planned"].ne(b["q2_planned"])
    out["disagreements"] = [
        {"item_no": int(a.loc[i, "item_no"]),
         "reader_1": f"q1 {a.loc[i, 'q1_announced'] or '-'}, q2 {a.loc[i, 'q2_planned'] or '-'}",
         "reader_2": f"q1 {b.loc[i, 'q1_announced'] or '-'}, q2 {b.loc[i, 'q2_planned'] or '-'}"}
        for i in a.index[differ]
    ]
    return out
