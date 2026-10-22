from __future__ import annotations

import math

import numpy as np
import pandas as pd

from addenda.audit_frame import AUDIT_SEED, CENSUS, PERIODS, STRATA, biopsy_exam

AUDIT_ANALYSIS_VERSION = "audit-stage1-analysis-v2"
LABELS = ("A", "B", "C", "unclear")
Z95 = 1.959963984540054
PRECISION_POINT_TARGET = 0.95
PRECISION_LOWER_TARGET = 0.90
RECALL_POINT_TARGET = 0.90
PERIOD_GAP_LIMIT = 0.10
KAPPA_CLEARLY_POOR = 0.60
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = AUDIT_SEED + 3


def normalise_sheet(sheet: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in ("item_no", "label", "also_A") if c not in sheet.columns]
    if missing:
        raise ValueError(f"the sheet lacks columns: {missing}")
    item_no = pd.to_numeric(sheet["item_no"], errors="coerce")
    if item_no.isna().any():
        rows = [int(i) + 2 for i in item_no.index[item_no.isna()][:5]]
        raise ValueError(f"{int(item_no.isna().sum())} rows have no valid item number (sheet rows {rows}, counting the header "
                         "as row 1). Delete empty rows, or fill in the item number; do not change the item_no column.")
    out = pd.DataFrame({"item_no": item_no.astype(int)})
    label = sheet["label"].fillna("").astype(str).str.strip()
    upper = label.str.upper()
    out["label"] = np.where(upper.eq("UNCLEAR"), "unclear", upper)
    out.loc[label.eq(""), "label"] = ""
    tick = sheet["also_A"].fillna("").astype(str).str.strip().str.lower()
    if not tick.isin(["", "x"]).all():
        raise ValueError("also_A must be empty or 'x'.")
    out["also_a"] = tick.eq("x")
    pending = pd.Series(False, index=sheet.index)
    if "pending" in sheet.columns:
        pending |= sheet["pending"].fillna("").astype(str).str.strip().str.lower().eq("x")
    if "comment" in sheet.columns:
        pending |= sheet["comment"].fillna("").astype(str).str.strip().str.lower().eq("pending")
    out["pending"] = pending.to_numpy()
    wrong = ~out["label"].isin([*LABELS, ""])
    if wrong.any():
        raise ValueError(f"unknown labels at items {out.loc[wrong, 'item_no'].tolist()}; allowed: {', '.join(LABELS)}.")
    if not out["item_no"].is_unique:
        raise ValueError("item numbers must be unique in a sheet.")
    return out


def type_a_value(label: pd.Series, also_a: pd.Series) -> pd.Series:
    value = pd.Series(np.where(label.eq("A") | also_a, 1.0, 0.0), index=label.index)
    value[label.eq("unclear") & ~also_a] = np.nan
    return value


def type_b_value(label: pd.Series) -> pd.Series:
    value = pd.Series(np.where(label.eq("B"), 1.0, 0.0), index=label.index)
    value[label.eq("unclear")] = np.nan
    return value


def design_table(staged: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    frame = staged.copy()
    frame["cell"] = frame["stratum"] + "|" + frame["period"]
    cell_items = frame.groupby("cell").size()
    cell_patients = frame.groupby("cell")["subject_id"].nunique()
    patient_items = frame.groupby(["cell", "subject_id"]).size()
    items = key.copy()
    unknown = set(items["note_id"]) - set(frame["note_id"])
    if unknown:
        raise RuntimeError(f"{len(unknown)} sampled items are not in the frame: the frame changed since the draw.")
    info = frame.set_index("note_id").loc[items["note_id"], ["stratum", "period", "subject_id", "main_exam_name"]]
    if not (info["stratum"].to_numpy() == items["stratum"].to_numpy()).all() or \
            not (info["period"].to_numpy() == items["period"].to_numpy()).all():
        raise RuntimeError("the stratum or period of a sampled item changed since the draw.")
    items["cell"] = items["stratum"] + "|" + items["period"]
    items["cell_items"] = items["cell"].map(cell_items).astype(int)
    items["cell_patients"] = items["cell"].map(cell_patients).astype(int)
    pairs = list(zip(items["cell"], items["subject_id"]))
    items["items_in_cell"] = patient_items.reindex(pairs).to_numpy().astype(int)
    items["biopsy"] = biopsy_exam(info["main_exam_name"]).to_numpy()
    main = items["stratum"].isin(STRATA)
    drawn = items.loc[main].groupby("cell")["note_id"].transform("size")
    expected = items.loc[main, "cell_patients"] / drawn * items.loc[main, "items_in_cell"]
    if not np.allclose(items.loc[main, "weight"].to_numpy(), expected.to_numpy()):
        raise RuntimeError("the weights of the key do not match the frame: the frame changed since the draw.")
    return items


def final_labels(items: pd.DataFrame, reader1: pd.DataFrame, reader2: pd.DataFrame,
                 consensus: pd.DataFrame | None, allow_partial: bool = False) -> tuple[pd.DataFrame, dict]:
    r1 = reader1.set_index("item_no")
    ordered = items.sort_values("read_order").reset_index(drop=True)
    labelled = ordered["read_order"].map(r1["label"]).fillna("").ne("")
    if not labelled.all():
        if not allow_partial:
            raise RuntimeError(f"{int((~labelled).sum())} items have no label in the reader-1 sheet; "
                               "finish the reading or use the longest labelled prefix on purpose.")
        stop = int(np.argmin(labelled.to_numpy()))
        ordered = ordered.iloc[:stop].copy()
    ordered["label"] = ordered["read_order"].map(r1["label"]).to_numpy()
    ordered["also_a"] = ordered["read_order"].map(r1["also_a"]).astype(bool).to_numpy()
    ordered["pending"] = ordered["read_order"].map(r1["pending"]).fillna(False).astype(bool).to_numpy()
    ordered["reader1_label"] = ordered["label"]
    ordered["reader1_also_a"] = ordered["also_a"]

    r2 = reader2.set_index("item_no")
    double = ordered.loc[ordered["second_reader"].eq(1)].copy()
    double["reader2_label"] = double["reader2_order"].map(r2["label"]).fillna("").to_numpy()
    double["reader2_also_a"] = double["reader2_order"].map(r2["also_a"]).fillna(False).astype(bool).to_numpy()
    double = double.loc[double["reader2_label"].ne("")]
    disagree = double.loc[(double["reader1_label"] != double["reader2_label"])
                          | (double["reader1_also_a"] != double["reader2_also_a"])]
    if len(disagree):
        if consensus is None:
            raise RuntimeError(f"{len(disagree)} double-read items disagree and there is no consensus sheet; "
                               f"reader-1 item numbers: {sorted(disagree['read_order'].tolist())}.")
        agreed = consensus.set_index("item_no")
        lacking = sorted(set(disagree["read_order"]) - set(agreed.index[agreed["label"].ne("")]))
        if lacking:
            raise RuntimeError(f"the consensus sheet lacks reader-1 items {lacking}.")
        rows = ordered["read_order"].isin(disagree["read_order"])
        ordered.loc[rows, "label"] = ordered.loc[rows, "read_order"].map(agreed["label"]).to_numpy()
        ordered.loc[rows, "also_a"] = ordered.loc[rows, "read_order"].map(agreed["also_a"]).astype(bool).to_numpy()
        ordered.loc[rows, "pending"] = ordered.loc[rows, "read_order"].map(agreed["pending"]).fillna(False).astype(bool).to_numpy()
    ordered["type_a"] = type_a_value(ordered["label"], ordered["also_a"])
    ordered["type_b"] = type_b_value(ordered["label"])
    info = {"items_read": int(len(ordered)), "items_planned": int(len(items)), "complete": len(ordered) == len(items),
            "double_read": int(len(double)), "disagreements": int(len(disagree))}
    return ordered, {"info": info, "double": double}


def wilson(p: float, n_eff: float) -> tuple[float, float]:
    if n_eff <= 0 or not np.isfinite(p):
        return (math.nan, math.nan)
    z2 = Z95 * Z95
    centre = p + z2 / (2 * n_eff)
    half = Z95 * math.sqrt(max(p * (1 - p), 0.0) / n_eff + z2 / (4 * n_eff * n_eff))
    denominator = 1 + z2 / n_eff
    return (max(0.0, (centre - half) / denominator), min(1.0, (centre + half) / denominator))


def cell_mean(cell: pd.DataFrame, column: str) -> tuple[float, float, int]:
    used = cell.loc[cell[column].notna()]
    n = len(used)
    if n == 0:
        return (math.nan, math.nan, 0)
    k = used["items_in_cell"].to_numpy(dtype=float)
    y = used[column].to_numpy(dtype=float)
    mean = float(np.sum(k * y) / np.sum(k))
    if n == 1:
        return (mean, math.nan, 1)
    fpc = max(0.0, 1 - len(cell) / float(cell["cell_patients"].iloc[0]))
    variance = fpc * n / (n - 1) * float(np.sum((k * (y - mean)) ** 2)) / float(np.sum(k)) ** 2
    return (mean, variance, n)


def stratum_proportion(items: pd.DataFrame, stratum: str, column: str, periods=PERIODS) -> dict:
    estimate, variance, total, used = 0.0, 0.0, 0, 0
    parts = []
    for period in periods:
        cell = items.loc[items["stratum"].eq(stratum) & items["period"].eq(period)]
        if cell.empty:
            continue
        mean, var, n = cell_mean(cell, column)
        if n == 0:
            continue
        parts.append((int(cell["cell_items"].iloc[0]), mean, var, n))
    total = sum(p[0] for p in parts)
    if total == 0:
        return {"estimate": math.nan, "ci95": [math.nan, math.nan], "n": 0}
    for size, mean, var, n in parts:
        share = size / total
        estimate += share * mean
        variance += share * share * (0.0 if math.isnan(var) else var)
        used += n
    n_eff = estimate * (1 - estimate) / variance if variance > 0 else float(used)
    return {"estimate": estimate, "ci95": list(wilson(estimate, n_eff)), "n": used}


def stratum_total(items: pd.DataFrame, stratum: str, column: str) -> float:
    total = 0.0
    for period in PERIODS:
        cell = items.loc[items["stratum"].eq(stratum) & items["period"].eq(period)]
        if cell.empty:
            continue
        mean, _, n = cell_mean(cell, column)
        if n:
            total += int(cell["cell_items"].iloc[0]) * mean
    return total


def frame_size(items: pd.DataFrame, stratum: str) -> int:
    cells = items.loc[items["stratum"].eq(stratum)].drop_duplicates("cell")
    return int(cells["cell_items"].sum())


def ratios(items: pd.DataFrame, column_a: str = "type_a") -> dict:
    census = items.loc[items["stratum"].eq(CENSUS)]
    census_a = census[column_a].dropna()
    census_biopsy_a = census.loc[census["biopsy"], column_a].dropna()
    data = items.assign(a_biopsy=items[column_a] * items["biopsy"])
    flagged_a = stratum_total(data, "flagged", column_a)
    flagged_biopsy_a = stratum_total(data, "flagged", "a_biopsy")
    biopsy_a = stratum_total(data, "unflagged_biopsy", column_a)
    other_a = stratum_total(data, "unflagged_other", column_a)
    missed = biopsy_a + other_a + float(census_a.sum())
    recall = flagged_a / (flagged_a + missed) if flagged_a + missed > 0 else math.nan
    missed_biopsy = biopsy_a + float(census_biopsy_a.sum())
    recall_biopsy = (flagged_biopsy_a / (flagged_biopsy_a + missed_biopsy)
                     if flagged_biopsy_a + missed_biopsy > 0 else math.nan)
    census_b = census["type_b"].dropna()
    unflagged_b = stratum_total(data, "unflagged_biopsy", "type_b") + stratum_total(data, "unflagged_other", "type_b")
    unflagged_size = frame_size(items, "unflagged_biopsy") + frame_size(items, "unflagged_other") + len(census_b)
    share_b_unflagged = (unflagged_b + float(census_b.sum())) / unflagged_size if unflagged_size else math.nan
    all_size = unflagged_size + frame_size(items, "flagged")
    flagged_b = stratum_total(data, "flagged", "type_b")
    share_b_all = (unflagged_b + float(census_b.sum()) + flagged_b) / all_size if all_size else math.nan
    return {"recall_overall": recall, "recall_biopsy": recall_biopsy,
            "type_b_share_unflagged": share_b_unflagged, "type_b_share_all": share_b_all}


def _predictive_total(rng: np.random.Generator, reps: int, positives: int, read: int, size: int) -> np.ndarray:
    """Draws of the number of positives among the ``size`` frame items of a cell.

    ``positives`` of the ``read`` items that were read (and have a usable label) are positive; the other ``size - read``
    items are unread. The rate of the cell has a Jeffreys posterior, Beta(x + 1/2, n - x + 1/2); the unread items
    are positive with that rate. So the interval has the finite-population correction built in (a cell read in
    full has no uncertainty) and it does not collapse to a point when no positive was seen.
    """
    rate = rng.beta(positives + 0.5, read - positives + 0.5, reps)
    unread = max(int(size) - int(read), 0)
    return positives + rng.binomial(unread, rate)


def jeffreys_ratios(items: pd.DataFrame, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED,
                    column_a: str = "type_a") -> dict:
    """95 % intervals of the recall and of the type-B shares: posterior draws of every cell, census fixed.

    Replaces the percentile bootstrap of version v1, which gives an interval of width zero when no type-A addendum
    is found among the unflagged ones (the case in which the rule is best). The point estimates are those of
    ``ratios``. With few positives a point estimate can lie just outside the equal-tailed posterior interval; the
    interval is then extended to contain it.
    """
    rng = np.random.default_rng(seed)
    census = items.loc[items["stratum"].eq(CENSUS)]
    census_a = float(census[column_a].dropna().sum())
    census_biopsy_a = float(census.loc[census["biopsy"], column_a].dropna().sum())
    census_b = census["type_b"].dropna()
    zeros = lambda: np.zeros(reps)  # noqa: E731
    flagged_a, flagged_biopsy_a, missed, missed_biopsy, flagged_b, unflagged_b = (zeros() for _ in range(6))
    for stratum in STRATA:
        for period in PERIODS:
            cell = items.loc[items["stratum"].eq(stratum) & items["period"].eq(period)]
            if cell.empty:
                continue
            size = int(cell["cell_items"].iloc[0])
            used = cell.loc[cell[column_a].notna()]
            x, n = int(used[column_a].sum()), int(len(used))
            rate = rng.beta(x + 0.5, n - x + 0.5, reps)
            unread = rng.binomial(max(size - n, 0), rate)
            total_a = x + unread
            if stratum == "flagged":
                x_biopsy = int((used[column_a].eq(1) & used["biopsy"].astype(bool)).sum())
                share = rng.beta(x_biopsy + 0.5, x - x_biopsy + 0.5, reps)
                flagged_a += total_a
                flagged_biopsy_a += x_biopsy + rng.binomial(unread, share)
            else:
                missed += total_a
                if stratum == "unflagged_biopsy":
                    missed_biopsy += total_a      # every item of this stratum is a biopsy exam by definition
            used_b = cell.loc[cell["type_b"].notna()]
            total_b = _predictive_total(rng, reps, int(used_b["type_b"].sum()), int(len(used_b)), size)
            if stratum == "flagged":
                flagged_b += total_b
            else:
                unflagged_b += total_b
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(flagged_a + missed + census_a > 0, flagged_a / (flagged_a + missed + census_a), np.nan)
        recall_biopsy = np.where(flagged_biopsy_a + missed_biopsy + census_biopsy_a > 0,
                                 flagged_biopsy_a / (flagged_biopsy_a + missed_biopsy + census_biopsy_a), np.nan)
    unflagged_size = frame_size(items, "unflagged_biopsy") + frame_size(items, "unflagged_other") + len(census_b)
    all_size = unflagged_size + frame_size(items, "flagged")
    draws = {
        "recall_overall": recall,
        "recall_biopsy": recall_biopsy,
        "type_b_share_unflagged": (unflagged_b + float(census_b.sum())) / unflagged_size if unflagged_size else np.full(reps, np.nan),
        "type_b_share_all": (unflagged_b + float(census_b.sum()) + flagged_b) / all_size if all_size else np.full(reps, np.nan),
    }
    points = ratios(items, column_a)
    out = {}
    for name, values in draws.items():
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if not len(values):
            out[name] = [math.nan, math.nan]
            continue
        low, high = float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))
        point = points[name]
        if np.isfinite(point):
            low, high = min(low, point), max(high, point)     # the interval always contains its point estimate
        out[name] = [low, high]
    return out


def cohen_kappa(first: pd.Series, second: pd.Series) -> float:
    a = np.asarray(first)
    b = np.asarray(second)
    if len(a) == 0:
        return math.nan
    categories = sorted(set(a) | set(b))
    observed = float(np.mean(a == b))
    expected = float(sum(np.mean(a == c) * np.mean(b == c) for c in categories))
    if expected >= 1:
        return math.nan
    return (observed - expected) / (1 - expected)


def agreement(double: pd.DataFrame, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED + 1) -> dict:
    first = type_a_value(double["reader1_label"], double["reader1_also_a"])
    second = type_a_value(double["reader2_label"], double["reader2_also_a"])
    usable = first.notna() & second.notna()
    a, b = first[usable].to_numpy(), second[usable].to_numpy()
    kappa = cohen_kappa(a, b)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(reps if len(a) else 0):
        pick = rng.integers(0, len(a), len(a))
        values.append(cohen_kappa(a[pick], b[pick]))
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    ci = [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))] if len(values) else [math.nan, math.nan]
    three = double["reader1_label"].isin(["A", "B", "C"]) & double["reader2_label"].isin(["A", "B", "C"])
    return {"items": int(usable.sum()), "kappa_a_vs_not_a": kappa, "kappa_a_vs_not_a_ci95": ci,
            "percent_agreement_a_vs_not_a": float(np.mean(a == b)) if len(a) else math.nan,
            "kappa_three_class": cohen_kappa(double.loc[three, "reader1_label"], double.loc[three, "reader2_label"]),
            "three_class_items": int(three.sum()),
            "clearly_poor": bool(np.isfinite(kappa) and kappa < KAPPA_CLEARLY_POOR)}


def analyse(labelled: pd.DataFrame, double: pd.DataFrame, reps: int = BOOTSTRAP_REPS) -> dict:
    precision = stratum_proportion(labelled, "flagged", "type_a")
    by_period = {p: stratum_proportion(labelled, "flagged", "type_a", periods=(p,)) for p in PERIODS}
    gap = abs(by_period["early"]["estimate"] - by_period["late"]["estimate"])
    points = ratios(labelled)
    intervals = jeffreys_ratios(labelled, reps) if reps else {k: [math.nan, math.nan] for k in points}
    sensitivity = {}
    for name, value in (("unclear_as_a", 1.0), ("unclear_as_not_a", 0.0)):
        variant = labelled.assign(type_a=labelled["type_a"].fillna(value))
        sensitivity[name] = {"precision": stratum_proportion(variant, "flagged", "type_a")["estimate"],
                             "recall_overall": ratios(variant)["recall_overall"]}
    pending = labelled["label"].eq("C") & labelled["pending"].astype(bool)
    pending_variant = labelled.assign(type_a=labelled["type_a"].mask(pending, 1.0))
    sensitivity["pending_as_a"] = {"precision": stratum_proportion(pending_variant, "flagged", "type_a")["estimate"],
                                   "recall_overall": ratios(pending_variant)["recall_overall"]}
    census = labelled.loc[labelled["stratum"].eq(CENSUS)]
    precision_met = bool(precision["estimate"] >= PRECISION_POINT_TARGET and precision["ci95"][0] >= PRECISION_LOWER_TARGET)
    recall_met = bool(points["recall_overall"] >= RECALL_POINT_TARGET)
    return {
        "precision": {**precision, "target_point": PRECISION_POINT_TARGET, "target_lower": PRECISION_LOWER_TARGET,
                      "met": precision_met, "by_period": by_period,
                      "period_gap": gap, "period_gap_over_limit": bool(gap > PERIOD_GAP_LIMIT)},
        "recall_overall": {"estimate": points["recall_overall"], "ci95": intervals["recall_overall"],
                           "target_point": RECALL_POINT_TARGET, "met": recall_met},
        "recall_biopsy": {"estimate": points["recall_biopsy"], "ci95": intervals["recall_biopsy"]},
        "type_b_share": {"among_unflagged": {"estimate": points["type_b_share_unflagged"], "ci95": intervals["type_b_share_unflagged"]},
                         "among_all": {"estimate": points["type_b_share_all"], "ci95": intervals["type_b_share_all"]}},
        "census": {"items": int(len(census)), "type_a": int(census["type_a"].sum()),
                   "unclear": int(census["type_a"].isna().sum())},
        "unclear_items": int(labelled["type_a"].isna().sum()),
        "pending_items": int(pending.sum()),
        "sensitivity_unclear": sensitivity,
        "agreement": agreement(double, reps),
        "targets_met": precision_met and recall_met,
    }
