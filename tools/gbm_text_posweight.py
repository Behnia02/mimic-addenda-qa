#!/usr/bin/env python3
"""GBM+text with a higher weight on positive reports (scale_pos_weight), against GBM+text of the official text run.

Question: the official GBM+text gives every report the same weight, so a positive counts as much as a negative while
negatives outnumber positives by far. Does up-weighting positives improve the review queue?

Fixed before any result (do not change after seeing it):
  - one value only: scale_pos_weight = POS_WEIGHT (10) for all three outcomes, added to each of the 12 configurations;
    everything else unchanged (same configurations, nested selection, inner fold, trees x 4/3, inputs, folds,
    cross-fitted B3 score);
  - comparison: paired patient-level bootstrap against GBM+text (same draws), also against B3 and B1;
  - decision: the adoption rule of scripts/12_gbm.py (protocol 6l): recall at 3 % at least +1 point with the paired
    95 % interval above 0, in at least two of the three outcomes.

Needs, on the machine that runs it: the checkpoints of scripts/11_baselines.py, of scripts/12_gbm.py --variant
structured and --variant text (the GBM+text scores and the cross-fitted B3 pair models), same --debug-frac.
Only the new GBM is trained; the rest is loaded from those checkpoints.

Usage (repository root, project environment):
    python tools/gbm_text_posweight.py --debug-frac 0.05      # quick technical test, writes nothing
    python tools/gbm_text_posweight.py                         # full run -> results/models/gbm_text_posweight.json

Privacy: reads local data and checkpoints; prints and writes aggregates only (rates, intervals, configurations),
through the same writer and small-count rules as scripts/12_gbm.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_VERSION = "0.1.0"
POS_WEIGHT = 10                      # fixed before the run; see the docstring
NAME = "GBM+text [pos weight 10]"
OUT_NAME = "gbm_text_posweight.json"


def load_gbm_script():
    spec = importlib.util.spec_from_file_location("gbm12", REPO_ROOT / "scripts" / "12_gbm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(processed: Path, results_dir: Path, repo: Path, debug_frac: float | None = None, overwrite: bool = False,
        n_boot: int | None = None, log=print) -> dict:
    g12 = load_gbm_script()
    S, G, CK, D, M, BT, R = g12.S, g12.G, g12.CK, g12.D, g12.M, g12.BT, g12.R
    n_boot = S.N_BOOT if n_boot is None else n_boot
    t0 = time.time()
    debug = debug_frac is not None
    out_file = results_dir / "models" / OUT_NAME
    if not debug and not overwrite and out_file.exists():
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "tools/gbm_text_posweight.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)

    # cohort, folds, settings: identical to the text run of scripts/12_gbm.py
    df, versions, fhash, ohash = g12.prepare(processed, debug_frac, log)
    folds = df["fold"].to_numpy()
    selected = g12.load_selected(results_dir, fhash)
    configs = G.draw_configs()
    levels = G.category_levels(df)

    # reference scores and the official GBM+text scores (loaded, not refitted)
    text_cache = CK.run_dir(processed, "gbm_text", fhash, ohash, g12.gbm_settings(selected, configs), debug)
    oof = g12.reference_scores(processed, df, folds, fhash, ohash, debug, "text", selected, configs, log)
    for outcome, label in S.OUTCOMES.items():
        parts = [CK.load(text_cache / f"{label}_fold{k}.npz") for k in range(S.N_FOLDS)]
        if any(p is None for p in parts):
            raise D.CheckFailed("GBM+text checkpoints not found: run scripts/12_gbm.py --variant text first")
        score = np.full(len(df), np.nan)
        for k in range(S.N_FOLDS):
            score[folds == k] = parts[k]["full"]
        oof[("GBM+text", outcome)] = score
    reader = D.TextReader(D.files(processed)["clean"], df["note_id"], S.B3_TEXT_COLUMN, S.B3_BATCH)
    text_ctx = {"b3": {o: oof[("B3", o)] for o in S.OUTCOMES},
                "cross": g12.cross_fitted_b3(df, reader, folds, selected, text_cache, log)}

    # the only change: the same 12 configurations, each with scale_pos_weight
    configs_w = [{**c, "scale_pos_weight": POS_WEIGHT} for c in configs]
    settings = {**g12.gbm_settings(selected, configs), "variant": "text", "scale_pos_weight": POS_WEIGHT}
    cache = CK.run_dir(processed, "gbm_text_posweight", fhash, ohash, settings, debug)
    base_cache, choices = {}, []
    for outcome, label in S.OUTCOMES.items():
        oof[(NAME, outcome)] = np.full(len(df), np.nan)
        y_all = df[outcome].to_numpy()
        for fold in range(S.N_FOLDS):
            path, meta = cache / f"{label}_fold{fold}.npz", cache / f"{label}_fold{fold}.json"
            saved = CK.load(path)
            if saved is not None and meta.is_file():
                choice = json.loads(meta.read_text(encoding="utf-8"))
                log(f"{label} fold {fold}: loaded from checkpoint")
            else:
                tf = time.time()
                X_all = g12.design_for(df, folds, outcome, fold, selected, levels, base_cache, text_ctx)
                scores, choice, _ = G.nested_fold(X_all, y_all, folds, fold, configs_w, None, None, label)
                choice["minutes"] = round((time.time() - tf) / 60, 1)
                saved = {"full": scores["full"]}
                CK.save(path, saved)
                meta.write_text(json.dumps(choice), encoding="utf-8")
                log(f"{label} fold {fold}: config {choice['config']}, {choice['trees_full']} trees, {choice['minutes']} min")
            oof[(NAME, outcome)][folds == fold] = saved["full"]
            choices.append(choice)

    # table, paired bootstrap, adoption rule
    models = ["B1 exam-name", "B3", "GBM+text", NAME]
    rows = []
    for m in models:
        for outcome in S.OUTCOMES:
            rows += M.fold_rows(m, S.OUTCOMES[outcome], df[outcome], oof[(m, outcome)], folds, S.SEED)
    table = M.summarise(rows)
    entry = M.entry_rule(rows, models=[NAME])
    log(table.to_string(index=False))
    codes, n_subjects = BT.subject_codes(df["subject_id"])
    pairs = [(NAME, "GBM+text"), (NAME, "B3"), (NAME, "B1 exam-name")]
    boot_rows = []
    for outcome, olabel in S.OUTCOMES.items():
        boot_rows += BT.paired_table({m: oof[(m, outcome)] for m in models}, df[outcome], folds, codes, n_subjects,
                                     olabel, models, pairs, n_boot, S.SEED)
    recall3 = pd.DataFrame([r for r in boot_rows if r["capacity_%"] == 3 and r["metric"] == "recall_%"])
    log(recall3[["outcome"] + [f"{a} - {b}" for a, b in pairs]].to_string(index=False))
    decision = g12.adoption(boot_rows, pairs[0])
    log(f"adoption rule: {decision}")
    R.write_results(out_file, {"reference_model": "GBM+text", "scale_pos_weight": POS_WEIGHT,
                               "fixed_before_results": "one value, chosen before the run; adoption rule of protocol 6l",
                               "summary": table.to_dict("records"), "entry_rule_vs_B1": entry, "configs": configs_w,
                               "choices": choices, "pairs": pairs, "n_boot": n_boot,
                               "format": "(estimate, ci_low, ci_high), percentage points", "bootstrap": boot_rows,
                               "adoption": decision},
                    prov=prov, settings=settings, data_versions=versions, fold_hash=fhash, debug=debug,
                    overwrite=overwrite, log=log)
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return {"table": table, "bootstrap": boot_rows, "adoption": decision}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="GBM+text with scale_pos_weight = 10 against GBM+text.")
    parser.add_argument("--debug-frac", type=float, default=None, help="quick test on this share of train patients; writes nothing")
    parser.add_argument("--n-boot", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true", help="replace the existing results file (after checking it)")
    args = parser.parse_args(argv)
    from addenda.config import load_config
    g12 = load_gbm_script()
    try:
        run(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.debug_frac, args.overwrite, args.n_boot)
    except (g12.D.CheckFailed, g12.F.FoldFileMismatch, g12.R.RefusedToWrite, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
