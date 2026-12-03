#!/usr/bin/env python3
"""S5, temporal validation (protocol 6f, design fixed in 6z): models trained on the early exam periods only, evaluated
on the late exam periods.

Early = train-split reports with an exam period of 2013 or earlier (``addenda.periods``: "<=2010", "2011-2013").
Late  = test-split reports with an exam period of 2014 or later ("2014-2016", "2017-2019", ">=2020").
Reports without an approximate exam year are left out of both.

Commands (repository root, encoder environment, machine that holds the scores)
  classic  [--rehearsal] [--debug-frac F]
      B1 and B3 refitted on the early reports (B3 exactly as the final fit of scripts/17), and B1 and B3 refitted on a
      seeded random sample of all train reports of the same size (size-matched reference); the evaluation reports are
      scored. CPU only.
  encoder  --pos-repeat N --base-model M --micro-batch K [--rehearsal] [--debug-frac F] [--device D]
      the encoder in force refitted on the early reports with the training code of scripts/14 (as scripts/16; the late
      reports are given the held-out fold number, so they are never in the training sample); the evaluation reports
      are scored. GPU.
  evaluate --base-model M --enc-key K [--stacking-b1] [--rehearsal [--debug]] [--overwrite]
      stacking of the early models (weights fitted on the early reports of the train out-of-fold scores), then
      recall and precision at 3 / 5 / 10 % on the evaluation reports for the early models, the size-matched models and
      the all-period models, with paired patient-bootstrap differences. Writes results/test/s5_temporal.json.

--debug-frac (rehearsal only) shrinks the training samples, not the evaluation reports; evaluate --debug reads those
files. --rehearsal uses train only: the early reports of folds 1 to 4 train, the late reports of fold 0 are evaluated, and
the all-period comparison uses the train out-of-fold scores of fold 0. It reads no test report and writes results only
to the local diagnostics folder. Without --rehearsal the run needs the closed validation
(results/validation/validation_closed.json), the committed protocol section 6z and a clean tree.

Privacy: text is read only to vectorise or tokenise; nothing about individual reports is printed; scores stay local.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from addenda.models import settings as S  # noqa: E402
from addenda.models import validation_analyses as A  # noqa: E402
from addenda.periods import exam_period  # noqa: E402

TOOL_VERSION = "0.1.0"
AMENDMENT_6Z = "| 1.9d |"
EARLY = ("<=2010", "2011-2013")
LATE = ("2014-2016", "2017-2019", ">=2020")
REHEARSAL_FOLD = 0
SIZE_SEED = S.SEED + 9
S5_SEED = S.SEED + 7
HOLD_FOLD = 5
CAPACITIES = tuple(S.CAPACITIES)
LABELS = A.LABELS


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def guard(rehearsal: bool) -> None:
    if rehearsal:
        return
    if not (REPO_ROOT / "results" / "validation" / "validation_closed.json").is_file():
        sys.exit("The validation is not closed: S5 reads test reports only after closure (protocol 6u, 6z).")
    if AMENDMENT_6Z not in git("show", "HEAD:docs/modelling_protocol.md"):
        sys.exit("Stopped: amendment 1.9d (protocol section 6z) is not in the committed protocol.")
    if git("status", "--porcelain", "--", "tools/s5_temporal.py", "src/addenda", "scripts"):
        sys.exit("Stopped: commit tools/s5_temporal.py, scripts and src/addenda before the real run.")


def periods(processed: Path, note_ids) -> np.ndarray:
    table = pd.read_parquet(processed / "dataset.parquet", columns=["note_id", "approx_exam_year"])
    table = table.assign(note_id=table["note_id"].astype(str)).set_index("note_id")["approx_exam_year"]
    ids = pd.Index(np.asarray(note_ids).astype(str))
    if not ids.isin(table.index).all():
        sys.exit("dataset.parquet does not cover every report")
    return exam_period(table.reindex(ids).reset_index(drop=True)).astype(str).to_numpy()


def tag(rehearsal: bool, debug_frac) -> str:
    return ("rehearsal" if rehearsal else "test") + ("_debug" if debug_frac else "")


def scores_path(processed: Path, name: str, rehearsal: bool, debug_frac) -> Path:
    folder = processed / "scores" / "s5"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"s5_{name}_{tag(rehearsal, debug_frac)}.parquet"


def write_scores(path: Path, note_ids, scores: np.ndarray) -> None:
    table = pd.DataFrame({"note_id": np.asarray(note_ids).astype(str),
                          **{f"score_{label}": scores[:, j] for j, label in enumerate(LABELS)}})
    if not np.isfinite(table.iloc[:, 1:].to_numpy()).all():
        sys.exit(f"{path.name}: scores are missing or not finite")
    table.to_parquet(path, index=False)


def read_scores(path: Path, ids) -> np.ndarray:
    if not path.is_file():
        sys.exit(f"{path.name} is missing: run its command first")
    table = pd.read_parquet(path)
    table["note_id"] = table["note_id"].astype(str)
    table = table.set_index("note_id")
    ids = pd.Index(np.asarray(ids).astype(str))
    if not ids.isin(table.index).all():
        sys.exit(f"{path.name} does not hold every evaluation report")
    return table.loc[ids, [f"score_{label}" for label in LABELS]].to_numpy(dtype=np.float64)


# ---------------------------------------------------------------- classic models (B1, B3)

def cmd_classic(args, processed: Path) -> int:
    guard(args.rehearsal)
    from addenda.models import cohort as C
    from addenda.models import data as D
    from addenda.models.design import as_category, smoothed_rate

    b3f = load_module("b3_final_s5", REPO_ROOT / "scripts" / "17_b3_final.py")
    t0 = time.time()
    train, versions, fhash, _ = C.prepare(processed, None, print)
    train["note_id"] = train["note_id"].astype(str)
    selected = C.load_selected(REPO_ROOT / "results", fhash)
    train_period = periods(processed, train["note_id"])
    if args.rehearsal:
        frame = train.reset_index(drop=True)
        train_ok = frame["fold"].to_numpy() != REHEARSAL_FOLD
        eval_mask = (frame["fold"].to_numpy() == REHEARSAL_FOLD) & np.isin(train_period, LATE)
        frame_period = train_period
    else:
        b3f.SPLITS = ("validation", "test")
        test, test_versions = b3f.load_split_features(processed, "test")
        if test_versions != versions:
            sys.exit("the data versions of the test files differ from those of the train files")
        test["note_id"] = test["note_id"].astype(str)
        frame, train_mask_all, test_mask = b3f.build_frame(train, test)
        train_ok = train_mask_all
        frame_period = np.concatenate([train_period, periods(processed, test["note_id"])])
        eval_mask = test_mask & np.isin(frame_period, LATE)
    early = train_ok & np.isin(frame_period, EARLY)
    eligible = np.flatnonzero(train_ok & np.isin(frame_period, EARLY + LATE))
    matched = np.zeros(len(frame), dtype=bool)
    matched[np.random.default_rng(SIZE_SEED).choice(eligible, size=int(early.sum()), replace=False)] = True
    if args.debug_frac:
        rng = np.random.default_rng(S.SEED)
        for mask in (early, matched):
            idx = np.flatnonzero(mask)
            mask[:] = False
            mask[np.sort(rng.choice(idx, size=max(1, round(args.debug_frac * len(idx))), replace=False))] = True
    print(f"early training reports: {early.sum():,} | size-matched: {matched.sum():,} | evaluation reports: "
          f"{eval_mask.sum():,}")
    ids = frame["note_id"].to_numpy()[eval_mask]
    reader = D.TextReader(D.files(processed)["clean"], frame["note_id"], S.B3_TEXT_COLUMN, S.B3_BATCH)
    exam = as_category(frame["main_exam_name"])
    outcomes = list(S.OUTCOMES)
    for name, mask in (("b1_early", early), ("b1_matched", matched)):
        cols = [smoothed_rate(exam[mask].reset_index(drop=True), frame.loc[mask, o].reset_index(drop=True),
                              exam[eval_mask].reset_index(drop=True)) for o in outcomes]
        write_scores(scores_path(processed, name, args.rehearsal, args.debug_frac), ids, np.column_stack(cols))
        print(f"{name}: written")
    c_by_outcome = {o: S.B3_C for o in outcomes}
    for name, mask in (("b3_early", early), ("b3_matched", matched)):
        bundle = b3f.fit_final(frame, reader, selected, mask, S5_SEED, c_by_outcome, name)
        scored = b3f.score_reports(bundle, frame, reader, selected, eval_mask, name)
        write_scores(scores_path(processed, name, args.rehearsal, args.debug_frac), ids,
                     np.column_stack([scored[o] for o in outcomes]))
        print(f"{name}: written after {(time.time() - t0) / 60:.1f} min")
        del bundle
    print("Nothing about individual reports was printed.")
    return 0


# ---------------------------------------------------------------- encoder

def cmd_encoder(args, processed: Path) -> int:
    guard(args.rehearsal)
    s16 = load_module("encoder_final_s5", REPO_ROOT / "scripts" / "16_encoder_final.py")
    ft = s16.load_ft()
    settings = {**s16.configure(ft, args.pos_repeat, args.micro_batch, args.base_model), "s5": "early periods",
                "rehearsal": bool(args.rehearsal), "debug_frac": args.debug_frac}
    cohort = ft.Cohort(processed, False)
    period = periods(processed, cohort.note_id)
    early = np.isin(period, EARLY)
    if args.rehearsal:
        early &= cohort.fold != REHEARSAL_FOLD
    cohort.fold = np.where(early, 0, HOLD_FOLD).astype(np.int8)
    print(f"early training reports: {ft.about(int(early.sum()))}")
    env = ft.Env(args.device, False)
    key = ft.sha(json.dumps(settings, sort_keys=True))[:12]
    run_dir = processed / "dev_checkpoints" / f"s5enc_{key}_{tag(args.rehearsal, args.debug_frac)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if not (run_dir / f"fold{HOLD_FOLD}_model.pt").is_file():
        info = ft.train_fold(HOLD_FOLD, cohort, env, processed, run_dir, args.debug_frac)
        (run_dir / "s5_train_info.json").write_text(json.dumps(info))
    else:
        print("early-period weights found: training skipped")

    if args.rehearsal:
        source = ft.Cohort(processed, False)
        keep = (source.fold == REHEARSAL_FOLD) & np.isin(periods(processed, source.note_id), LATE)
        note_id = source.note_id[keep]
    else:
        split = s16.split_cohort(processed, "test", ft)
        note_id = split.note_id[np.isin(periods(processed, split.note_id), LATE)]
    target = SimpleNamespace(n=len(note_id), note_id=note_id, position=pd.Series(np.arange(len(note_id)), index=note_id),
                             order_hash=ft.sha("\n".join(note_id)))
    s16.FINAL_FOLD = HOLD_FOLD
    rows, scores = s16.score_split(ft, env, processed, run_dir, target, "s5", None)
    write_scores(scores_path(processed, "encoder_early", args.rehearsal, args.debug_frac), note_id[rows], scores)
    (run_dir / "s5_meta.json").write_text(json.dumps({"tool_version": TOOL_VERSION, "settings": settings,
                                                      "commit": git("rev-parse", "HEAD"),
                                                      "evaluation_reports_scored": int(len(rows))}, indent=2))
    print("encoder_early: written. Nothing about individual reports was printed.")
    return 0


# ---------------------------------------------------------------- evaluation

def evaluation_frame(processed: Path, rehearsal: bool):
    """Evaluation reports with labels and patient codes, in a fixed order."""
    s21 = load_module("validation_analyses_s5", REPO_ROOT / "scripts" / "21_validation_analyses.py")
    if rehearsal:
        frame = s21.labelled_frame(processed, "train")
        diag = load_module("encoder_diagnostics", REPO_ROOT / "tools" / "encoder_diagnostics.py")
        _, ft = diag.load_tools()
        cohort = ft.Cohort(processed, False)
        fold_of = pd.Series(cohort.fold, index=cohort.note_id)
        frame = frame[frame["note_id"].map(fold_of) == REHEARSAL_FOLD]
    else:
        frame = s21.labelled_frame(processed, "test")
    frame = frame[np.isin(periods(processed, frame["note_id"]), LATE)].reset_index(drop=True)
    return frame, s21


def early_stacking(processed: Path, base: str, enc_key: str, with_b1: bool, ids, b3_eval, enc_eval, b1_eval,
                   rehearsal: bool):
    """Stacking of the early models: weights fitted on the early reports of the train out-of-fold scores (ranks within
    each fold), applied to the early models' scores of the evaluation reports (ranks within the evaluation set)."""
    fs = load_module("fusion_stacking", REPO_ROOT / "tools" / "fusion_stacking.py")
    s19 = load_module("stacking_final_s5", REPO_ROOT / "scripts" / "19_stacking_final.py")
    diag = fs.load_diag()
    bc, ft = diag.load_tools()
    ft.apply_options(base_model=base)
    cohort = ft.Cohort(processed, debug=False)
    b3 = bc.scores_from_npz(processed / "model_runs" / diag.B3_RUN, cohort, ft.OUTCOMES, ft.LABELS, "b3")
    run, pattern = diag.encoder_names(enc_key)
    enc = diag.encoder_scores([processed / "scores" / pattern.format(k=k) for k in range(5)], cohort, bc, ft.LABELS)
    truncated = diag.token_lengths(processed, cohort, ft, processed / "diagnostics") > ft.MAX_LENGTH - 2
    early = np.isin(periods(processed, cohort.note_id), EARLY)
    if rehearsal:
        early &= cohort.fold != REHEARSAL_FOLD
    keep = {f: early[cohort.fold == f] for f in range(5)}
    folds = [f for f in range(5) if keep[f].any()]
    sub = lambda d: {i: d[f][keep[f]] for i, f in enumerate(folds)}
    members = np.concatenate([np.full(int(keep[f].sum()), i) for i, f in enumerate(folds)])
    y = np.vstack([cohort.y[cohort.fold == f][keep[f]] for f in folds])
    trunc = np.concatenate([truncated[cohort.fold == f][keep[f]] for f in folds])
    trunc_eval = s19.validation_truncated(diag, processed, ft, np.asarray(ids).astype(str), processed / "diagnostics")
    if with_b1:
        exam = s19.exam_names(processed, cohort.note_id)
        b1 = fs.b1_out_of_fold(exam, cohort.y, cohort.fold, 5)
        weights = s19.fit_weights_b1(fs, sub(b3), sub(enc), sub(b1), trunc, members, y, len(folds))
        return s19.apply_weights_b1(fs, weights, b3_eval, enc_eval, b1_eval, trunc_eval), f"{run}, with x_B1"
    weights = s19.fit_weights(fs, sub(b3), sub(enc), trunc, members, y, len(folds))
    return s19.apply_weights(fs, weights, b3_eval, enc_eval, trunc_eval), run


def all_period_scores(processed: Path, frame, s21, rehearsal: bool, base: str, enc_key: str, with_b1: bool) -> dict:
    """Scores of the models trained on all periods for the evaluation reports: the final models' test scores, or in
    the rehearsal the train out-of-fold scores of fold 0."""
    ids = frame["note_id"].astype(str).to_numpy()
    out = {}
    if rehearsal:
        fs = load_module("fusion_stacking", REPO_ROOT / "tools" / "fusion_stacking.py")
        diag = fs.load_diag()
        bc, ft = diag.load_tools()
        ft.apply_options(base_model=base)
        cohort = ft.Cohort(processed, debug=False)
        b3 = bc.scores_from_npz(processed / "model_runs" / diag.B3_RUN, cohort, ft.OUTCOMES, ft.LABELS, "b3")
        _, pattern = diag.encoder_names(enc_key)
        enc = diag.encoder_scores([processed / "scores" / pattern.format(k=k) for k in range(5)], cohort, bc, ft.LABELS)
        truncated = diag.token_lengths(processed, cohort, ft, processed / "diagnostics") > ft.MAX_LENGTH - 2
        if with_b1:
            exam = load_module("stacking_final_s5", REPO_ROOT / "scripts" / "19_stacking_final.py").exam_names(
                processed, cohort.note_id)
            stack, _ = fs.stacked_scores_b1(cohort, b3, enc, fs.b1_out_of_fold(exam, cohort.y, cohort.fold, 5),
                                            truncated, 5)
        else:
            stack, _ = fs.stacked_scores(cohort, b3, enc, truncated, 5)
        members = cohort.note_id[cohort.fold == REHEARSAL_FOLD]
        position = pd.Series(np.arange(len(members)), index=members).reindex(ids).to_numpy(dtype=np.int64)
        for name, by_fold in (("B3", b3), ("encoder", enc), ("stacking", stack)):
            out[name] = by_fold[REHEARSAL_FOLD][position]
        return out
    for c in s21.V20.CANDIDATES:
        family = {"B3": "B3", "ENC": "encoder", "FUS": "stacking"}.get(c["family"])
        if family is None:
            continue
        path = processed / "scores" / c["file"].replace("_validation.parquet", "_test.parquet")
        out[family] = read_scores(path, ids)
    return out


def cmd_evaluate(args, processed: Path) -> int:
    guard(args.rehearsal)
    from addenda.models.design import as_category, smoothed_rate

    frame, s21 = evaluation_frame(processed, args.rehearsal)
    ids = frame["note_id"].astype(str).to_numpy()
    y = frame[list(s21.OUTCOME_COLUMNS.values())].to_numpy(dtype=np.float64)
    subject = frame["subject_id"].factorize()[0]
    print(f"evaluation reports (late periods): {len(ids):,}")
    debug = True if args.debug else None
    get = lambda name: read_scores(scores_path(processed, name, args.rehearsal, debug), ids)
    scores = {"B1 early": get("b1_early"), "B1 size-matched": get("b1_matched"),
              "B3 early": get("b3_early"), "B3 size-matched": get("b3_matched")}
    encoder_ready = scores_path(processed, "encoder_early", args.rehearsal, debug).is_file()
    if encoder_ready:
        scores["encoder early"] = get("encoder_early")
        stack, source = early_stacking(processed, args.base_model, args.enc_key, args.stacking_b1, ids,
                                       scores["B3 early"], scores["encoder early"], scores["B1 early"], args.rehearsal)
        scores["stacking early"] = stack
    else:
        source = None
        print("encoder_early scores not found: S5 is reported for B1 and B3 only (fallback of protocol 6z)")
    train = s21.labelled_frame(processed, "train")
    if args.rehearsal:
        diag = load_module("encoder_diagnostics", REPO_ROOT / "tools" / "encoder_diagnostics.py")
        _, ft = diag.load_tools()
        cohort = ft.Cohort(processed, False)
        train = train[train["note_id"].map(pd.Series(cohort.fold, index=cohort.note_id)) != REHEARSAL_FOLD]
    scores["B1 all periods"] = np.column_stack([smoothed_rate(as_category(train["main_exam_name"]), train[c],
                                                              as_category(frame["main_exam_name"]))
                                                for c in s21.OUTCOME_COLUMNS.values()])
    for family, values in all_period_scores(processed, frame, s21, args.rehearsal, args.base_model, args.enc_key,
                                            args.stacking_b1).items():
        if family in ("encoder", "stacking") and not encoder_ready:
            continue
        scores[f"{family} all periods"] = values
    models = list(scores)
    queues = {(m, o): A.Queue(scores[m][:, o], S.SEED) for m in models for o in range(len(LABELS))}

    def fn(w):
        rec = np.empty((len(models), len(LABELS), len(CAPACITIES)))
        prec = np.empty_like(rec)
        for i, m in enumerate(models):
            for o in range(len(LABELS)):
                r = A.rates(queues[(m, o)].counts(y[:, o], w, CAPACITIES))
                rec[i, o], prec[i, o] = r["recall"], r["precision"]
        return {"recall": rec, "precision": prec}

    n_boot = 50 if args.rehearsal else S.N_BOOT
    point, draws = A.bootstrap(fn, subject, n_boot, S.SEED)
    rows = [{"model": m, "outcome": label, "capacity_%": int(round(100 * f)),
             "recall_%": A.cell(point["recall"][i, o, k], draws["recall"][:, i, o, k]),
             "precision_%": A.cell(point["precision"][i, o, k], draws["precision"][:, i, o, k])}
            for i, m in enumerate(models) for o, label in enumerate(LABELS) for k, f in enumerate(CAPACITIES)]
    pairs = [("B3 early", "B3 all periods"), ("B3 early", "B3 size-matched"), ("B1 early", "B1 all periods"),
             ("B1 early", "B1 size-matched"), ("B3 early", "B1 early"), ("B3 all periods", "B1 all periods")]
    if encoder_ready:
        pairs += [("encoder early", "encoder all periods"), ("stacking early", "stacking all periods"),
                  ("stacking early", "B3 early"), ("stacking early", "B1 early")]
    paired = []
    for a, b in pairs:
        if a not in models or b not in models:
            continue
        ia, ib = models.index(a), models.index(b)
        for o, label in enumerate(LABELS):
            for k, f in enumerate(CAPACITIES):
                paired.append({"pair": f"{a} - {b}", "outcome": label, "capacity_%": int(round(100 * f)),
                               "recall_%_difference": A.cell(point["recall"][ia, o, k] - point["recall"][ib, o, k],
                                                             draws["recall"][:, ia, o, k] - draws["recall"][:, ib, o, k])})
    print(pd.DataFrame([r for r in rows if r["capacity_%"] == 10]).to_string(index=False))
    print(pd.DataFrame([r for r in paired if r["capacity_%"] == 10]).to_string(index=False))
    payload = {"protocol": "6f S5, design 6z", "tool_version": TOOL_VERSION, "rehearsal": bool(args.rehearsal),
               "early_periods": list(EARLY), "late_periods": list(LATE),
               "evaluation": {"reports": len(ids), "patients": int(subject.max()) + 1,
                              "positives": {label: A.hide(y[:, o].sum()) for o, label in enumerate(LABELS)}},
               "encoder": {"base_model": args.base_model, "enc_key": args.enc_key, "early_fit_done": encoder_ready,
                           "stacking_weights_from": source},
               "reading": "descriptive; early minus all periods shows the loss from training on older reports; early "
                          "minus size-matched separates it from the smaller training set",
               "rows": rows, "paired": paired}
    if args.rehearsal or args.debug:
        if not args.rehearsal:
            sys.exit("--debug is only for the rehearsal")
        path = processed / "diagnostics" / "s5_temporal_rehearsal.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        print(f"rehearsal written (local only): {path}")
        return 0
    from addenda.models import results as R

    out = REPO_ROOT / "results" / "test" / "s5_temporal.json"
    if out.exists() and not args.overwrite:
        sys.exit(f"{out.name} exists already.")
    prov = R.provenance(REPO_ROOT, S.DATA_TAG, S.PROTOCOL_VERSION, "tools/s5_temporal.py", TOOL_VERSION)
    R.assert_full_run_allowed(prov)
    R.write_results(out, payload, prov=prov, settings=S.settings_dict(), data_versions={}, fold_hash=S.EXPECTED_FOLD_HASH_PREFIX,
                    debug=False, overwrite=args.overwrite)
    print(f"written: {out}. Run tests/test_results_no_small_cells.py before committing it.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("classic")
    p.add_argument("--rehearsal", action="store_true")
    p.add_argument("--debug-frac", type=float, default=None)
    p = sub.add_parser("encoder")
    p.add_argument("--pos-repeat", type=int, required=True, choices=[1, 2, 3])
    p.add_argument("--base-model", required=True)
    p.add_argument("--micro-batch", type=int, default=4, choices=[4, 8, 16])
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--rehearsal", action="store_true")
    p.add_argument("--debug-frac", type=float, default=None)
    p = sub.add_parser("evaluate")
    p.add_argument("--base-model", required=True)
    p.add_argument("--enc-key", required=True, help="settings key of the CV run of the encoder in force")
    p.add_argument("--stacking-b1", action="store_true", help="the closed model includes x_B1 (6y B accepted)")
    p.add_argument("--rehearsal", action="store_true")
    p.add_argument("--debug", action="store_true", help="read the score files of a --debug-frac rehearsal")
    p.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    from addenda.config import load_config

    processed = Path(load_config().processed)
    return {"classic": cmd_classic, "encoder": cmd_encoder, "evaluate": cmd_evaluate}[args.command](args, processed)


if __name__ == "__main__":
    sys.exit(main())
