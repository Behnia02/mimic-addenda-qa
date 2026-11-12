#!/usr/bin/env python3
"""Data check for laterality-conflict flags (work package WP8, step 3: "data check on train"; rules fixed before the run).

For the tiers of ``addenda.laterality`` (X1, X2, S1), on the training split (addendum-only reports excluded) and for
the reference, c1 and c3 outcomes:
  - reports flagged and their share; positives among them; share of all positives that are flagged (the most a flag
    could ever add to recall at any capacity);
  - addendum rate of flagged and of unflagged reports (X1 and X2 within unilateral exams only, S1 within all reports);
  - observed / expected positives among flagged reports, expected from the addendum rate of each main exam on train
    (exam-standardised, as EDA 8.2): does the flag carry information beyond the exam, which every model already has?
    95 % interval by Byar's method.

Decision rule (fixed in this file before the first run): a tier is worth building as a model input (WP8 step 4:
protocol entry and the ablation of the analysis specification, section 3.1) only if, under the reference outcome or
c1, its O/E has a lower 95 % bound above 1.5 AND it holds at least 100 positives (about 0.6 % of the reference
positives, the smallest share that can move recall at 3 % by a visible amount). Otherwise it is reported as checked
and dropped. The check is descriptive: it never touches validation or test, and it is not a model result.

Usage (repository root, project environment; reads text, writes aggregates only):
    python tools/laterality_check.py --debug-frac 0.1     # quick test on 10 % of train patients; writes nothing
    python tools/laterality_check.py                      # full train -> results/laterality_check.json

Privacy: no text, note_id or example is printed or written; counts of 1 to 9 are hidden as "<10", and when the
flagged positives of an outcome are hidden, the unflagged counts of that outcome are hidden too (complement).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from addenda import laterality as L  # noqa: E402
from addenda.models import data as D  # noqa: E402
from addenda.models import folds as F  # noqa: E402
from addenda.models import results as R  # noqa: E402
from addenda.models import settings as S  # noqa: E402
from addenda.models.cohort import prepare  # noqa: E402

TOOL_VERSION = "0.1.0"
MIN_CELL = 10
OE_LOWER_MIN = 1.5
POSITIVES_MIN = 100
JOBS = 4


def show(n) -> object:
    n = int(round(float(n)))
    return 0 if n == 0 else ("<10" if n < MIN_CELL else n)


def _flags_batch(pos, exams, texts) -> tuple:
    rows = [L.conflict_flags(e, t) for e, t in zip(exams, texts)]
    keys = list(L.TIERS) + ["unilateral_exam"]
    return pos, np.array([[r[k] for k in keys] for r in rows], dtype=bool).reshape(len(rows), len(keys))


def compute_flags(df: pd.DataFrame, processed: Path, n_jobs: int = JOBS) -> pd.DataFrame:
    reader = D.TextReader(D.files(processed)["clean"], df["note_id"], S.B3_TEXT_COLUMN, S.B3_BATCH)
    exams = df["main_exam_name"].astype("string").fillna("").to_numpy(dtype=object)
    out = np.zeros((len(df), len(L.TIERS) + 1), dtype=bool)
    seen = np.zeros(len(df), dtype=bool)
    jobs = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_flags_batch)(pos, exams[pos], texts) for pos, texts in reader.batches(np.ones(len(df), dtype=bool)))
    for pos, block in jobs:
        out[pos] = block
        seen[pos] = True
    if not seen.all():
        raise D.CheckFailed("some reports have no text row")
    return pd.DataFrame(out, columns=list(L.TIERS) + ["unilateral_exam"], index=df.index)


def tier_rows(df: pd.DataFrame, flags: pd.DataFrame) -> list:
    rows = []
    for outcome, label in S.OUTCOMES.items():
        y = df[outcome].to_numpy(dtype=float)
        exam = df["main_exam_name"].astype("string").fillna("missing")
        expected_rate = pd.Series(y).groupby(exam.to_numpy()).transform("mean").to_numpy()
        total_pos = y.sum()
        for tier in L.TIERS:
            scope = flags["unilateral_exam"].to_numpy() if tier in ("X1", "X2") else np.ones(len(df), dtype=bool)
            f = flags[tier].to_numpy()
            fl, un = scope & f, scope & ~f
            n_f, n_u, p_f, p_u = fl.sum(), un.sum(), y[fl].sum(), y[un].sum()
            expected = expected_rate[fl].sum()
            row = {"tier": tier, "outcome": label, "scope": "unilateral exams" if tier != "S1" else "all reports",
                   "reports_flagged": show(n_f), "reports_flagged_%_of_scope": round(100 * n_f / max(1, scope.sum()), 2)}
            if p_f < MIN_CELL or n_f - p_f < MIN_CELL or p_u < MIN_CELL:
                row.update({"positives_flagged": "<10", "positives_unflagged": "<10", "rate_flagged_%": "<10",
                            "rate_unflagged_%": "<10", "O/E": "<10", "share_of_all_positives_%": "<10",
                            "worth_building": False})
            else:
                low, high = L.byar_interval(p_f, expected)
                oe = p_f / expected
                row.update({
                    "positives_flagged": int(p_f), "positives_unflagged": int(p_u),
                    "rate_flagged_%": round(100 * p_f / n_f, 2), "rate_unflagged_%": round(100 * p_u / max(1, n_u), 2),
                    "O/E": [round(oe, 2), round(low, 2), round(high, 2)],
                    "share_of_all_positives_%": round(100 * p_f / total_pos, 2),
                    "worth_building": bool(label in ("reference", "c1") and low > OE_LOWER_MIN and p_f >= POSITIVES_MIN),
                })
            rows.append(row)
    return rows


def run(processed: Path, results_dir: Path, repo: Path, debug_frac: float | None = None, overwrite: bool = False,
        prov: dict | None = None, n_jobs: int = JOBS, log=print) -> dict:
    t0 = time.time()
    debug = debug_frac is not None
    out_file = results_dir / "laterality_check.json"
    if not debug and not overwrite and out_file.exists():
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = prov or R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "tools/laterality_check.py", TOOL_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, _ = prepare(processed, debug_frac, log)
    flags = compute_flags(df, processed, n_jobs)
    log(f"flags computed after {(time.time() - t0) / 60:.1f} min")
    sides = df["main_exam_name"].map(L.exam_side).value_counts(normalize=True).mul(100).round(2).to_dict()
    rows = tier_rows(df, flags)
    table = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        log(table.to_string(index=False))
    worth = sorted({r["tier"] for r in rows if r["worth_building"]})
    log("decision: " + (f"worth building: {worth}" if worth else "no tier meets the rule; report as checked and dropped"))
    if debug:
        log("DEBUG run: not a result")
    settings = {"laterality_version": L.LATERALITY_VERSION, "tiers": list(L.TIERS), "oe_lower_min": OE_LOWER_MIN,
                "positives_min": POSITIVES_MIN, "expected": "addendum rate of the main exam on train (in-sample, descriptive)",
                "interval": "Byar, 95 %", "text": "text_clean R1, sections C3-v1"}
    R.write_results(out_file, {"exam_side_%_of_reports": sides, "tiers": rows, "worth_building": worth,
                               "decision_rule": f"O/E lower 95 % bound > {OE_LOWER_MIN} and >= {POSITIVES_MIN} positives, "
                                                "under reference or c1",
                               "note": "data check only (WP8 step 3); a flagged report is not shown to contain an error"},
                    prov=prov, settings=settings, data_versions=versions, fold_hash=fhash, debug=debug,
                    overwrite=overwrite, log=log)
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return {"table": table, "worth": worth, "flags": flags}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--debug-frac", type=float, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--jobs", type=int, default=JOBS)
    args = ap.parse_args(argv)
    from addenda.config import load_config

    try:
        run(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac, args.overwrite,
            n_jobs=args.jobs)
    except (D.CheckFailed, F.FoldFileMismatch, R.RefusedToWrite, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
