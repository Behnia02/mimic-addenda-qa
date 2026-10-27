#!/usr/bin/env python3
"""Residual-addendum check of the cleaned text (C1-v2.3) on the train cohort (protocol section 6g).

Background: the stage-2 audit reading found inline addendum blocks that C1-v2.3 does not cut (header "Addendum" in
mixed case without a colon, e.g. "Addendum -"), so post-signing text can remain in the model input. C1 already removes
the colon form and the upper-case paragraph header; everything still matching "addend..." in the cleaned text falls
into one of three tiers (one tier per report, the strongest wins):

  T1  "Addendum" followed by a dash (-, --, en / em dash), anywhere                -> almost certainly a block header
  T2  "Addendum" at the start of a line, no colon, and no future / conditional word
      (C1's announcement list) in the rest of that sentence                          -> probably a block header
  T3  any other "addend..." (e.g. "an addendum will follow")                          -> mostly ordinary mentions

Part 1 (default): counts per tier and outcome on train (aggregates only, small cells hidden) -> results/leak_check_c1_counts.json
Part 2 (--effect): B1 (recomputed) and B3 (main-run checkpoints of scripts/11_baselines.py) re-evaluated without refitting
  on three evaluation sets: E1 without T1, E2 without T1 + T2, E3 without every report that still contains "addend..."
  (worst case). Decision rule (fixed before the counts, protocol 6g): if under E3 the B3 - B1 lead in recall at 3 %
  stays within 0.5 points of the lead on all reports under all three outcomes, the residual blocks are a documented
  limitation; otherwise a new C1 rule version is needed.                         -> results/leak_check_c1_effect.json

Usage (repo root, environment active):   python tools/leak_check_c1.py            # part 1, text only
                                          python tools/leak_check_c1.py --effect   # part 1 + 2, needs the B3 checkpoints
Debug: --debug-frac 0.02 (writes nothing).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from addenda.models import bootstrap as BT
from addenda.models import checkpoints as CK
from addenda.models import data as D
from addenda.models import folds as F
from addenda.models import metrics as M
from addenda.models import results as R
from addenda.models import settings as S
from addenda.models.baselines import run_cv, score_b1
from addenda.models.cohort import prepare
from addenda.text import FUTURE_CONDITIONAL_RE

SCRIPT_VERSION = "1.0.0"
CHECK_VERSION = "leak-C1-v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
MARGIN_POINTS = 0.5

T1_RE = re.compile(r"\baddendum[ \t]*[-–—]{1,3}(?![A-Za-z])", re.IGNORECASE)
T2_RE = re.compile(r"(?m)^[ \t]*addendum\b(?![ \t]*:)", re.IGNORECASE)
ANY_RE = re.compile(r"\baddend\w*", re.IGNORECASE)
SENTENCE_END_RE = re.compile(r"[.\n]")
TIERS = ("T1", "T2", "T3", "none")
EXCLUSIONS = {"E1": ("T1",), "E2": ("T1", "T2"), "E3": ("T1", "T2", "T3")}


def tier(text: str) -> str:
    """Strongest tier of a cleaned report text (``none`` if no "addend..." is left)."""
    if not text or not ANY_RE.search(text):
        return "none"
    if T1_RE.search(text):
        return "T1"
    for match in T2_RE.finditer(text):
        rest = text[match.end():match.end() + 120]
        end = SENTENCE_END_RE.search(rest)
        if not FUTURE_CONDITIONAL_RE.search(rest[:end.start()] if end else rest):
            return "T2"
    return "T3"


def tiers_of(df: pd.DataFrame, processed: Path, log=print) -> np.ndarray:
    reader = D.TextReader(D.files(processed)["clean"], df["note_id"], S.B3_TEXT_COLUMN, S.B3_BATCH)
    out = np.full(len(df), "", dtype=object)
    for pos, texts in reader.batches(np.ones(len(df), dtype=bool)):
        out[pos] = [tier(t) for t in texts]
    if (out == "").any():
        raise D.CheckFailed("some reports were not read")
    log("tiers assigned")
    return out


def counts(df: pd.DataFrame, tiers: np.ndarray) -> list:
    rows = []
    for t in TIERS:
        sel = tiers == t
        row = {"tier": t, "reports": M.show(sel.sum())}
        for outcome, label in S.OUTCOMES.items():
            pos = int(df.loc[sel, outcome].sum())
            row[f"{label}_positives"] = M.show(pos)
            row[f"{label}_rate_%"] = M.rate_or_hidden(pos, sel.sum())
            row[f"{label}_share_of_all_positives_%"] = M.rate_or_hidden(pos, df[outcome].sum())
        rows.append(row)
    for column in [c for c in rows[0] if c != "tier"]:         # tiers + none add up to the cohort: no complement leak
        if any(r[column] == M.SUPPRESSED for r in rows[:3]):
            rows[3][column] = M.SUPPRESSED
    return rows


def effect(df, folds, tiers, b3: dict, n_boot: int, log=print) -> tuple[list, list, dict]:
    """B1 and B3 on all reports and on E1-E3 (no refit); paired bootstrap of B3 - B1 per evaluation set."""
    b1 = {}
    run_cv(df, folds, "B1 exam-name", score_b1, S.OUTCOMES, S.SEED, b1)
    sets = {"all": np.ones(len(df), dtype=bool), **{e: ~np.isin(tiers, ts) for e, ts in EXCLUSIONS.items()}}
    table_rows, lead = [], []
    for name, keep in sets.items():
        sub = df[keep]
        codes, n_subjects = BT.subject_codes(sub["subject_id"])
        for outcome, label in S.OUTCOMES.items():
            y, f = sub[outcome].to_numpy(), folds[keep]
            scores = {"B1 exam-name": b1[("B1 exam-name", outcome)][keep], "B3 TF-IDF LR": b3[outcome][keep]}
            for model, score in scores.items():
                rows = M.fold_rows(model, label, y, score, f, S.SEED)
                for r in M.summarise(rows).to_dict("records"):
                    table_rows.append({"evaluation_set": name, **r})
            boot = BT.paired_table(scores, y, f, codes, n_subjects, label, list(scores), [("B3 TF-IDF LR", "B1 exam-name")],
                                   n_boot, S.SEED, with_levels=False)
            r3 = next(r for r in boot if r["capacity_%"] == 3 and r["metric"] == "recall_%")
            lead.append({"evaluation_set": name, "outcome": label, "B3 - B1 recall@3 [95% CI]": r3["B3 TF-IDF LR - B1 exam-name"]})
        log(f"{name}: done")
    full = {r["outcome"]: r["B3 - B1 recall@3 [95% CI]"][0] for r in lead if r["evaluation_set"] == "all"}
    e3 = {r["outcome"]: r["B3 - B1 recall@3 [95% CI]"][0] for r in lead if r["evaluation_set"] == "E3"}
    change = {o: round(e3[o] - full[o], 2) for o in full}
    decision = {"rule": f"E3 lead within {MARGIN_POINTS} points of the full lead under all outcomes -> documented limitation; "
                        "otherwise new C1 rule version", "lead_change_E3_minus_all": change,
                "rule_met": bool(all(abs(v) <= MARGIN_POINTS for v in change.values()))}
    decision["decision"] = "documented limitation" if decision["rule_met"] else "new C1 rule version needed"
    return table_rows, lead, decision


def run(processed: Path, results_dir: Path, repo: Path, with_effect: bool = False, debug_frac: float | None = None,
        overwrite: bool = False, n_boot: int = S.N_BOOT, prov: dict | None = None, log=print) -> dict:
    t0 = time.time()
    debug = debug_frac is not None
    out = {"counts": results_dir / "leak_check_c1_counts.json", "effect": results_dir / "leak_check_c1_effect.json"}
    if not with_effect:
        out.pop("effect")
    if not debug and not overwrite and any(p.exists() for p in out.values()):
        raise FileExistsError(f"{[p.name for p in out.values() if p.exists()]} exist already. Use --overwrite after checking them.")
    prov = prov or R.provenance(repo, S.DATA_TAG, S.PROTOCOL_VERSION, "tools/leak_check_c1.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, debug_frac, log)
    folds = df["fold"].to_numpy()
    b3 = None
    if with_effect:                                     # fail early, before reading the text
        main = CK.run_dir(processed, "baselines", fhash, ohash, S.settings_dict(), debug)
        parts = [CK.load(main / f"b3_fold{k}.npz") for k in range(S.N_FOLDS)]
        if any(p is None for p in parts):
            raise D.CheckFailed("B3 checkpoints of the main run not found (processed/model_runs/baselines_..._"
                                + ("debug" if debug else "full") + "): run scripts/11_baselines.py or copy them first")
        b3 = {}
        for outcome in S.OUTCOMES:
            b3[outcome] = np.full(len(df), np.nan)
            for k in range(S.N_FOLDS):
                b3[outcome][folds == k] = parts[k][outcome]
    tiers = tiers_of(df, processed, log)
    count_rows = counts(df, tiers)
    log(pd.DataFrame(count_rows).to_string(index=False))
    settings = {"check_version": CHECK_VERSION, "t1_pattern": T1_RE.pattern, "t2_pattern": T2_RE.pattern,
                "t2_excludes": "future / conditional word (addenda.text.FUTURE_CONDITIONAL_RE) in the rest of the sentence",
                "any_pattern": ANY_RE.pattern, "exclusions": EXCLUSIONS, "margin_points": MARGIN_POINTS, "seed": S.SEED,
                "n_boot": n_boot, "text": "R1 text_clean (C1-v2.3)"}
    write = lambda path, payload: R.write_results(path, payload, prov=prov, settings=settings, data_versions=versions,  # noqa: E731
                                                  fold_hash=fhash, debug=debug, overwrite=overwrite, log=log)
    write(out["counts"], {"tiers": {"T1": "Addendum + dash", "T2": "Addendum at line start, no colon, no future word",
                                    "T3": "other addend...", "none": "no addend... left"}, "counts": count_rows})
    result = {"counts": count_rows, "tiers": tiers}
    if with_effect:
        table_rows, lead, decision = effect(df, folds, tiers, b3, n_boot, log)
        log(pd.DataFrame(lead).to_string(index=False))
        log(f"decision: {decision['decision']} (lead change E3 - all: {decision['lead_change_E3_minus_all']})")
        write(out["effect"], {"summary": table_rows, "lead_B3_minus_B1": lead, "decision": decision,
                              "format": "(estimate, ci_low, ci_high), percentage points"})
        result.update({"summary": table_rows, "lead": lead, "decision": decision})
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Residual-addendum check of the C1-cleaned text (protocol 6g).")
    parser.add_argument("--effect", action="store_true", help="also re-evaluate B1 / B3 on E1-E3 (needs B3 checkpoints)")
    parser.add_argument("--debug-frac", type=float, default=None)
    parser.add_argument("--n-boot", type=int, default=S.N_BOOT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    from addenda.config import load_config

    try:
        run(Path(load_config().processed), REPO_ROOT / "results", REPO_ROOT, args.effect, args.debug_frac, args.overwrite, args.n_boot)
    except (D.CheckFailed, F.FoldFileMismatch, R.RefusedToWrite, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
