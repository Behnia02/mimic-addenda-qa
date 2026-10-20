#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "tools"))
from addenda.audit_frame import AUDIT_SEED, PERIODS, STRATA, assign_strata, draw_sample, frame_counts, plan_allocation  # noqa: E402
from addenda.config import load_config  # noqa: E402
from addenda.small_cells import is_small  # noqa: E402
from audit_frame_counts import load_census, load_train_frame  # noqa: E402

RUNS = 1000
INDICATORS = ("multi_in_frame", "multi_in_cell", "multi_cells")
BIAS_LIMIT_PP = 1.0


def share_text(count: int, total: int) -> str:
    if is_small(count):
        return "<10"
    return f"{count:,} ({100 * count / total:.1f} %)"


def add_indicators(staged: pd.DataFrame) -> pd.DataFrame:
    out = staged.copy()
    out["multi_in_frame"] = out.groupby("subject_id")["note_id"].transform("size").gt(1).astype(int)
    out["multi_in_cell"] = out.groupby(["stratum", "period", "subject_id"])["note_id"].transform("size").gt(1).astype(int)
    cell = out["stratum"] + "|" + out["period"]
    out["multi_cells"] = cell.groupby(out["subject_id"]).transform("nunique").gt(1).astype(int)
    return out


def simulate(staged: pd.DataFrame, main: pd.DataFrame, plan: dict, runs: int) -> dict:
    lookup = main.set_index("note_id")[list(INDICATORS)]
    groups = [*STRATA, "all"]
    estimates = {(g, i): [] for g in groups for i in INDICATORS}
    for run in range(runs):
        sample, _ = draw_sample(staged, plan, AUDIT_SEED + 1000 + run)
        sample = sample.loc[sample["stratum"].isin(STRATA)]
        values = lookup.loc[sample["note_id"]].to_numpy()
        weights = sample["weight"].to_numpy()
        strata = sample["stratum"].to_numpy()
        for g in groups:
            mask = np.ones(len(sample), dtype=bool) if g == "all" else strata == g
            w = weights[mask]
            for k, i in enumerate(INDICATORS):
                estimates[(g, i)].append(float(np.sum(w * values[mask, k]) / np.sum(w)))
    return estimates


def main() -> int:
    processed = Path(load_config().processed)
    frame = load_train_frame(processed)
    census = load_census(processed)
    if census is None:
        print("census file not found: census treated as empty (it holds about 25 items, so the check is not affected)")
        census = []
    staged = assign_strata(frame, census)
    staged = staged.loc[staged["period"].isin([*PERIODS, "unknown"])]
    staged = add_indicators(staged)
    main = staged.loc[staged["stratum"].isin(STRATA) & staged["period"].isin(PERIODS)]

    print("\nPatients with more than one addendum (training frame, census excluded):")
    rows = []
    for s in STRATA:
        part = main.loc[main["stratum"].eq(s)]
        rows.append({"stratum": s, "items": len(part),
                     **{i: share_text(int(part[i].sum()), len(part)) for i in INDICATORS}})
    rows.append({"stratum": "all", "items": len(main),
                 **{i: share_text(int(main[i].sum()), len(main)) for i in INDICATORS}})
    print(pd.DataFrame(rows).set_index("stratum").to_string())

    counts = frame_counts(staged)["patients"]
    available = {(s, p): int(counts.loc[s, p]) for s in STRATA for p in PERIODS}
    allocation = plan_allocation(available)
    if allocation["short"]:
        print(f"\nstrata below target: {', '.join(allocation['short'])}")

    print(f"\nSimulating {RUNS} draws with other seeds (the audit seed is not used) ...")
    estimates = simulate(staged, main, allocation["plan"], RUNS)
    rows = []
    worst = 0.0
    for (g, i), values in estimates.items():
        part = main if g == "all" else main.loc[main["stratum"].eq(g)]
        count = int(part[i].sum())
        truth = 100 * count / len(part)
        mean = 100 * float(np.mean(values))
        mcse = 100 * float(np.std(values, ddof=1)) / np.sqrt(len(values))
        bias = mean - truth
        if not is_small(count):
            worst = max(worst, abs(bias))
        rows.append({"group": g, "indicator": i,
                     "true_%": "<10 items" if is_small(count) else round(truth, 2),
                     "weighted_estimate_%": "-" if is_small(count) else round(mean, 2),
                     "bias_pp": "-" if is_small(count) else round(bias, 2),
                     "mc_se_pp": round(mcse, 2)})
    print(pd.DataFrame(rows).to_string(index=False))
    verdict = "WEIGHTS OK" if worst < BIAS_LIMIT_PP else "WEIGHTS BIASED"
    print(f"\nlargest |bias|: {worst:.2f} percentage points (limit {BIAS_LIMIT_PP})  ->  {verdict}")
    return 0 if worst < BIAS_LIMIT_PP else 1


if __name__ == "__main__":
    raise SystemExit(main())
