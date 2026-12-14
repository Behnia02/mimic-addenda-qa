#!/usr/bin/env python3
"""Analysis of the windowed scoring pilot (protocol 6i-b), on the train CV out-of-fold scores. No model is run.

Compares, on the same weights and the same reports (global fold queue, paired patient bootstrap):
  - windows vs head+tail of the retrained run: whole cohort, truncated and other reports, and by token-length band
    (<= 510, 511-1,000, 1,001-2,000, > 2,000); the decision cell is recall at 3 %, reference;
  - length control: share of truncated reports in each queue, precision within the truncated reports of the queue,
    and the share of reports with 1, 2, 3, 4 and 5+ windows in each queue next to their share of all reports;
  - sensitivity (always reported, never used for the decision): maximum and mean of all window logits against
    head+tail, all reports and truncated reports;
  - fusion (fixed 50/50 within-fold rank mean): B3 + windows against B3 (rule of 6i B), against the evaluated fusion
    B3 + original ENC of 6i, and against B3 + head+tail of the retrained run (isolates the windows effect).

Checks before any result (the run stops if one fails): cohort hashes; B3 reproduces baselines_cv.json; the
retrained head+tail scores reproduce the components of their run exactly; windows and head+tail agree exactly on
every report with at most 510 tokens; all components line up.

Usage (repository root, encoder environment):
    python tools/windows_pilot_analysis.py
Writes <processed>/diagnostics/windows_pilot_<fold hash>_<order hash>.json (local; aggregates only, counts 1-9
hidden). Nothing about individual reports is printed.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

TOOL_VERSION = "0.2.0"
RUN_TAG = "7b4d7ed69a97_133ff4e0639e_aafecb1a8f3c_full"
BANDS = (("<= 510", 0, 510), ("511-1,000", 511, 1000), ("1,001-2,000", 1001, 2000), ("> 2,000", 2001, 10**9))


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def provenance() -> dict:
    import subprocess
    from datetime import datetime, timezone

    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    files = ["tools/windows_pilot_analysis.py", "tools/encoder_windows.py", "tools/encoder_diagnostics.py",
             "tools/bootstrap_components.py", "scripts/14_encoder_finetune.py", "docs/modelling_protocol.md",
             "docs/decision_records/decision_log.md"]
    return {"tool_version": TOOL_VERSION, "code_commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "code_committed_and_unchanged": all(git("ls-files", f) for f in files)
            and git("status", "--porcelain", "--", *files) == "",
            "protocol_6i_b_committed": "## 6i-b." in git("show", "HEAD:docs/modelling_protocol.md"),
            "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def band_masks(lengths: np.ndarray) -> dict:
    """Token-length bands; they partition the cohort."""
    return {label: (lengths >= lo) & (lengths <= hi) for label, lo, hi in BANDS}


def queue_precision_rows(ft, diag, cohort, scores: dict, subgroup: np.ndarray, names: tuple) -> list:
    """Per model, outcome and capacity: share of subgroup reports in the queue and precision within them."""
    rows = []
    for name, sc in zip(names, scores):
        for j, label in enumerate(ft.LABELS):
            y = cohort.y[:, j] > 0
            for f in ft.CAPACITIES:
                queue = sub = sub_pos = 0
                for fold in range(ft.N_FOLDS):
                    test_pos = np.flatnonzero(cohort.fold == fold)
                    q = diag.queue_positions(ft, fold, test_pos, sc[fold][:, j], f)
                    queue += len(q)
                    sub += int(subgroup[q].sum())
                    sub_pos += int((subgroup[q] & y[q]).sum())
                rows.append({"model": name, "outcome": label, "capacity_%": int(round(100 * f)),
                             "truncated share of queue_%": diag.pct_or_hidden(sub, queue),
                             "precision within truncated in queue_%": diag.pct_or_hidden(sub_pos, sub)})
    return rows


WINDOW_GROUPS = ("1", "2", "3", "4", "5+")


def window_group(n_windows: np.ndarray) -> np.ndarray:
    """Labels 1, 2, 3, 4, 5+ for the number of windows of each report."""
    return np.array([str(k) if k < 5 else "5+" for k in n_windows], dtype=object)


def window_count_rows(ft, diag, cohort, scores: dict, groups: np.ndarray, names: tuple) -> list:
    """Share of each number of windows in all reports and in the 3/5/10 % queue of each model (descriptive)."""
    rows = []
    every = {g: diag.pct_or_hidden((groups == g).sum(), cohort.n) for g in WINDOW_GROUPS}
    rows.append({"model": "all reports", "outcome": "-", "capacity_%": "-", **{f"{g} windows_%": every[g] for g in WINDOW_GROUPS}})
    for name, sc in zip(names, scores):
        for j, label in enumerate(ft.LABELS):
            for f in ft.CAPACITIES:
                counts = {g: 0 for g in WINDOW_GROUPS}
                queue = 0
                for fold in range(ft.N_FOLDS):
                    test_pos = np.flatnonzero(cohort.fold == fold)
                    q = diag.queue_positions(ft, fold, test_pos, sc[fold][:, j], f)
                    queue += len(q)
                    for g in WINDOW_GROUPS:
                        counts[g] += int((groups[q] == g).sum())
                rows.append({"model": name, "outcome": label, "capacity_%": int(round(100 * f)),
                             **{f"{g} windows_%": diag.pct_or_hidden(counts[g], queue) for g in WINDOW_GROUPS}})
    return rows


def decision(paired_rows: list, pair: str) -> dict:
    row = next(r for r in paired_rows if r["pair"] == pair and r["outcome"] == "reference" and r["capacity_%"] == 3)
    d = row["recall_%_difference"]
    if isinstance(d, str):
        return {"cell": "reference, 3 %", "difference": d, "ci_entirely_above_0": None}
    return {"cell": "reference, 3 %", "difference": d, "ci_entirely_above_0": bool(d[1] > 0)}


def adoption(paired_rows: list, pair: str) -> dict:
    """Rule of 6i B against B3: candidate if CI > 0 at 3 % reference; adopted if >= 1 point with CI > 0 in >= 2 of 3
    outcomes at 3 %."""
    cells = {r["outcome"]: r["recall_%_difference"] for r in paired_rows if r["pair"] == pair and r["capacity_%"] == 3}
    ok = lambda d: not isinstance(d, str) and d[0] >= 1 and d[1] > 0
    ref = cells.get("reference")
    return {"candidate": (not isinstance(ref, str)) and ref is not None and ref[1] > 0,
            "outcomes_meeting_1_point": int(sum(ok(d) for d in cells.values())),
            "adopted_by_6i_rule": (not isinstance(ref, str)) and ref is not None and ref[1] > 0
            and sum(ok(d) for d in cells.values()) >= 2}


def main() -> int:
    from addenda.config import load_config
    import pandas as pd

    prov = provenance()
    if not (prov["code_committed_and_unchanged"] and prov["protocol_6i_b_committed"]):
        sys.exit("Stopped: commit the tools, scripts/14, the protocol (with section 6i-b) and the decision log first.")
    diag = load("encoder_diagnostics", REPO_ROOT / "tools" / "encoder_diagnostics.py")
    bc, ft = diag.load_tools()
    processed = Path(load_config().processed)
    cohort = ft.Cohort(processed, debug=False)
    print(f"cohort OK: fold hash {cohort.fold_hash[:16]}, order hash {cohort.order_hash[:12]}")

    b3_dir = processed / "model_runs" / diag.B3_RUN
    bc.check_name_matches(b3_dir, cohort.fold_hash, cohort.order_hash)
    b3 = bc.scores_from_npz(b3_dir, cohort, ft.OUTCOMES, ft.LABELS, "b3")
    scores = processed / "scores"
    ht = diag.encoder_scores([scores / f"encoder_finetuned_{RUN_TAG}_fold{k}.parquet" for k in range(5)], cohort, bc, ft.LABELS)
    win = diag.encoder_scores([scores / f"encoder_windows_{RUN_TAG}_fold{k}.parquet" for k in range(5)], cohort, bc, ft.LABELS)
    orig = diag.encoder_scores([scores / diag.ENC_SCORES.format(k=k) for k in range(5)], cohort, bc, ft.LABELS)
    sens = {name: diag.encoder_scores([scores / f"encoder_windows_{name}_{RUN_TAG}_fold{k}.parquet" for k in range(5)],
                                      cohort, bc, ft.LABELS) for name in ("max", "meanall")}
    lengths = diag.token_lengths(processed, cohort, ft, processed / "diagnostics")
    long_report = lengths > ft.MAX_LENGTH - 2
    print("scores read: B3, ENC head+tail (retrained), ENC windows, ENC original")

    # check: windows equal head+tail on every report that was not rescored
    for fold in range(5):
        short = ~long_report[cohort.fold == fold]
        for name, sc in (("windows", win), *sens.items()):
            if not np.array_equal(sc[fold][short], ht[fold][short]):
                sys.exit(f"fold {fold}: {name} and head+tail differ on reports with at most 510 tokens.")
    print("check: windows = head+tail on every report with at most 510 tokens")

    groups = {"all": np.ones(cohort.n, dtype=bool), "truncated": long_report, **band_masks(lengths)}
    comps = {}
    for model, sc in (("WIN", win), ("HT", ht), ("B3", b3)):
        for group, keep in groups.items():
            if model == "B3" and group != "all":
                continue
            print(f"components: {model}, {group}")
            comps[(model, group)] = diag.fold_components(ft, diag.with_labels(cohort, keep), sc)

    problems = bc.check_against_results(bc.pooled_rates(comps[("B3", "all")], ft.LABELS, ft.CAPACITIES),
                                        REPO_ROOT / "results" / "models" / "baselines_cv.json", "B3 TF-IDF LR")
    if problems:
        sys.exit("B3 differs from baselines_cv.json:\n  " + "\n  ".join(problems))
    run_dir = processed / "dev_checkpoints" / f"encft_{RUN_TAG}"
    for fold in range(5):
        with np.load(run_dir / f"fold{fold}_components.npz", allow_pickle=False) as z:
            for key in bc.COMPONENT_KEYS:
                if not np.allclose(z[key], comps[("HT", "all")][fold][key], rtol=0, atol=1e-9):
                    sys.exit(f"head+tail fold {fold}: {key} differs from the run's components.")
    for model in ("WIN", "HT"):
        parts = [comps[(model, label)] for label, _, _ in BANDS]
        problems = diag.additivity_problems(parts, comps[(model, "all")])
        if problems:
            sys.exit(f"{model}: length bands do not add up: " + "; ".join(problems))
    problems = bc.line_up_problems({f"{m} {g}": c for (m, g), c in comps.items() if g == "all"})
    if problems:
        sys.exit("components do not line up: " + "; ".join(problems))
    print("checks: B3 reproduces; head+tail reproduces its run exactly; bands add up; components line up")

    result = {}
    _, paired_all = bc.compare_rows({"Windows": comps[("WIN", "all")], "Head+tail": comps[("HT", "all")]})
    result["paired windows - head+tail, all reports (decision: reference, 3 %)"] = paired_all
    result["decision"] = [decision(paired_all, "Windows - Head+tail")]
    for group in ("truncated", *[label for label, _, _ in BANDS]):
        _, paired = bc.compare_rows({f"Windows ({group})": comps[("WIN", group)],
                                     f"Head+tail ({group})": comps[("HT", group)]})
        result[f"paired windows - head+tail, {group}"] = paired
    result["length control"] = queue_precision_rows(ft, diag, cohort, (ht, win), long_report, ("Head+tail", "Windows"))
    windows_mod = load("encoder_windows", REPO_ROOT / "tools" / "encoder_windows.py")
    n_windows = np.array([len(windows_mod.window_starts(int(n))) for n in lengths])
    result["number of windows in the queue"] = window_count_rows(ft, diag, cohort, (ht, win), window_group(n_windows),
                                                                 ("Head+tail", "Windows"))

    labels = {"max": "Windows max", "meanall": "Windows mean of all"}
    for name, sc in sens.items():                      # sensitivity analyses: always reported, never used to decide
        for group in ("all", "truncated"):
            print(f"components: sensitivity {name}, {group}")
            c = diag.fold_components(ft, diag.with_labels(cohort, groups[group]), sc)
            _, paired = bc.compare_rows({f"{labels[name]} ({group})": c, f"Head+tail ({group})": comps[("HT", group)]})
            result[f"sensitivity, not used for the decision: {labels[name].lower()} - head+tail, {group}"] = paired

    print("components: fusions")
    fus = {"Fusion B3+windows": {f: diag.rank_fusion(b3[f], win[f]) for f in range(5)},
           "Fusion B3+head+tail (retrained)": {f: diag.rank_fusion(b3[f], ht[f]) for f in range(5)},
           "Fusion B3+ENC (6i)": {f: diag.rank_fusion(b3[f], orig[f]) for f in range(5)}}
    fc = {name: diag.fold_components(ft, cohort, sc) for name, sc in fus.items()}
    recall, paired_f = bc.compare_rows({"Fusion B3+windows": fc["Fusion B3+windows"], "B3": comps[("B3", "all")],
                                        "Fusion B3+ENC (6i)": fc["Fusion B3+ENC (6i)"],
                                        "Fusion B3+head+tail (retrained)": fc["Fusion B3+head+tail (retrained)"]})
    result["fusion recall"] = recall
    result["paired fusion B3+windows"] = paired_f
    result["fusion rule (6i-b, only if the pilot decision is positive)"] = [{
        **adoption(paired_f, "Fusion B3+windows - B3"),
        "vs evaluated fusion (6i), reference 3 %": decision(paired_f, "Fusion B3+windows - Fusion B3+ENC (6i)")["difference"]}]

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    for name, rows in result.items():
        print(f"\n== {name}")
        print(pd.DataFrame(rows).to_string(index=False))

    out = processed / "diagnostics" / f"windows_pilot_{cohort.fold_hash[:12]}_{cohort.order_hash[:12]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"provenance": prov,
               "inputs": {"B3": diag.B3_RUN, "run": RUN_TAG, "original ENC": diag.ENC_RUN},
               "settings": {"seed": ft.SEED, "n_boot": ft.N_BOOT, "capacities": list(ft.CAPACITIES),
                            "bands": [b[0] for b in BANDS], "protocol": "6i-b"},
               "results": result}
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nwritten (local, not committed): {out}")
    print("Nothing about individual reports was printed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
