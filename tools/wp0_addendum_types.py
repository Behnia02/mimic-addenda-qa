#!/usr/bin/env python3
"""WP0 of the improvement plan v2: which types of addenda the review queue finds and which it misses (train CV).

The linked addenda of the training reports are typed by fixed keyword rules (``addenda.addendum_types``, draft scheme
WP0-types-v0.1). The out-of-fold scores of GBM + text and B3 (checkpoints of the official runs) decide which reports
fall into the review queue at 3 % and 10 %. The tool reports, per outcome, model and capacity, how many addenda of each
type are found and missed, and the share of addenda whose type arrives after signing (bound on recall).

Commands
  types   [--debug-frac F] [--overwrite] [--refresh]   counts -> results/wp0_addendum_types.json (full run, clean tree)
  sample  [--n-per-type N] [--n-other N]               local read sheet to check the rules (never committed)
  check   --sheet PATH                                 agreement of the rules with the reader, local only
  types6y [--debug-frac F] [--overwrite] [--base-model M --enc-key K] [--stacking-b1]
          protocol 6y C: the same split for B1, B3, GBM+text, the encoder in force, the stacking in force and ENC
          (descriptive) at 3 / 5 / 10 %, plus the exploratory outcome "error-type addenda (narrow)" (primary type
          correction, dictation or laterality), recall of the reference-trained scores -> results/wp0_addendum_types_6y.json
          (encoder environment; default encoder RadBERT, run db82039a5c32)

Privacy: addendum text is read chunk by chunk in memory; only integer flags are kept. Ids and flags are cached in
<processed>/wp0/ (local, never committed). Counts of 1 to 9 are never shown or derivable in the results file. The read
sheet holds addendum text and stays in <processed>/wp0/.

Usage (repo root, environment active):  python tools/wp0_addendum_types.py types --debug-frac 0.02
                                         python tools/wp0_addendum_types.py types
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
REPO_ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import audit_frame_counts as counts  # noqa: E402

from addenda import addendum_types as AT  # noqa: E402
from addenda.config import load_config  # noqa: E402
from addenda.models import data as D  # noqa: E402
from addenda.models import metrics as M  # noqa: E402
from addenda.models import results as R  # noqa: E402
from addenda.models import settings as S  # noqa: E402
from addenda.models.cohort import prepare  # noqa: E402
from addenda.small_cells import MIN_CELL, POOLED_LABEL, SUPPRESSED, pool_small_cells  # noqa: E402

SCRIPT_VERSION = "0.3.0"
FOLDER = "wp0"
CACHE_NAME = "addendum_types.parquet"
SHEET_NAME = "wp0_read_sheet.csv"
KEY_NAME = "wp0_read_key.parquet"
CHECK_NAME = "wp0_rule_check_local.json"
OUT_NAME = "wp0_addendum_types.json"
CAPACITIES = (0.03, 0.10)
MODELS = {"GBM+text": "gbm", "B3 TF-IDF LR": "b3"}
SAMPLE_SEED = 20261102
SECOND_N = 30
JOIN = "\n\n---- next addendum ----\n\n"
OUT_NAME_6Y = "wp0_addendum_types_6y.json"
CAPACITIES_6Y = (0.03, 0.05, 0.10)
NARROW_TYPES = ("correction", "dictation", "laterality")
NARROW_LABEL = "error-type (narrow)"


def wp0_dir(processed: Path) -> Path:
    folder = Path(processed) / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_wp0", REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def addendum_links(parent_ids: set) -> tuple[object, pd.DataFrame]:
    build = counts.load_build_module()
    build.set_large_csv_limit()
    valid = counts.read_links(build)
    links = valid.loc[valid["parent_id"].astype(str).isin(parent_ids), ["parent_id", "addendum_id"]].astype(str)
    return build, links


def read_types(parent_ids: set, log=print) -> pd.DataFrame:
    """Flags and primary type per parent report (all its addenda typed together); text kept only in memory."""
    build, links = addendum_links(parent_ids)
    to_parent = dict(zip(links["addendum_id"], links["parent_id"]))
    texts: dict = {}

    def handle(chunk: pd.DataFrame) -> None:
        for aid, text in zip(chunk["note_id"].astype(str), chunk["text"]):
            texts.setdefault(to_parent[aid], []).append(text if isinstance(text, str) else "")

    counts.stream_addenda(build, set(to_parent), handle)
    if not texts:
        raise D.CheckFailed("no addendum text found for the training positives")
    parents = pd.Series(list(texts))
    joined = pd.Series([JOIN.join(texts[p]) for p in parents])
    n_addenda = pd.Series([len(texts[p]) for p in parents], dtype="int16")
    texts.clear()
    typed = AT.type_frame(joined)
    del joined
    typed.insert(0, "note_id", parents.to_numpy())
    typed["n_addenda"] = n_addenda.to_numpy()
    typed["types_version"] = AT.TYPES_VERSION
    log(f"typed reports: {M.show(len(typed))}")
    return typed


def load_types(processed: Path, positive_ids: set, refresh: bool, debug: bool, log=print) -> pd.DataFrame:
    cache = wp0_dir(processed) / CACHE_NAME
    if cache.is_file() and not refresh:
        cached = pd.read_parquet(cache)
        cached["note_id"] = cached["note_id"].astype(str)
        if set(cached["types_version"]) == {AT.TYPES_VERSION} and positive_ids <= set(cached["note_id"]):
            log("types loaded from the local cache")
            return cached[cached["note_id"].isin(positive_ids)].reset_index(drop=True)
    typed = read_types(positive_ids, log)
    if not debug:
        typed.to_parquet(cache, index=False)
        log(f"types cached locally in {FOLDER}/{CACHE_NAME} (ids and flags only)")
    return typed


def model_scores(processed: Path, df: pd.DataFrame, folds: np.ndarray, fhash: str, ohash: str, debug: bool, log=print) -> dict:
    base = load_script("11_baselines")
    out = {}
    try:
        out["b3"] = base.main_run_scores(processed, df, folds, fhash, ohash, debug)
    except D.CheckFailed:
        if not debug:
            raise
    gbm, folder = base.gbm_text_scores(processed, REPO_ROOT / "results", df, folds, fhash, ohash, debug, log)
    if gbm is not None:
        out["gbm"] = gbm
    elif not debug:
        raise D.CheckFailed("GBM+text checkpoints not found" + (f" (incomplete folder {folder})" if folder else ""))
    if debug and not out:
        log("DEBUG: no checkpoints for this subsample; random scores used to test the pipeline")
        rng = np.random.default_rng(S.SEED)
        out["b3"] = {o: rng.random(len(df)) for o in S.OUTCOMES}
    return out


def hide_pair(found: float, missed: float) -> bool:
    return any(0 < round(v) < MIN_CELL for v in (found, missed))


def breakdown(groups: dict, y: np.ndarray, w: np.ndarray, partition: bool) -> list:
    """Found and missed positives per group (mask over all reports); small cells hidden, complements included."""
    pos = y == 1
    total_p, total_found = float(pos.sum()), float((w * pos).sum())
    total_missed = total_p - total_found
    rows = []
    for name, mask in groups.items():
        sel = pos & mask
        n, found = float(sel.sum()), float((w * sel).sum())
        missed = n - found
        hidden = hide_pair(found, missed)
        if not partition:
            hidden = hidden or hide_pair(total_found - found, total_missed - missed) or 0 < total_p - n < MIN_CELL
        rows.append({"group": name, "n": n, "found_raw": found, "missed_raw": missed, "hidden": hidden})
    if partition and sum(r["hidden"] for r in rows) == 1:
        rest = sorted((r for r in rows if not r["hidden"]), key=lambda r: r["n"])
        if rest:
            rest[0]["hidden"] = True
    out = []
    for r in rows:
        hidden, found, missed, n = r["hidden"], r["found_raw"], r["missed_raw"], r["n"]
        out.append({
            "group": r["group"], "positives": M.show(n),
            "found": SUPPRESSED if hidden else M.show(found), "missed": SUPPRESSED if hidden else M.show(missed),
            "recall_in_group_%": SUPPRESSED if hidden else M.rate_or_hidden(found, n),
            "share_of_found_%": SUPPRESSED if hidden else M.rate_or_hidden(found, total_found),
            "share_of_missed_%": SUPPRESSED if hidden else M.rate_or_hidden(missed, total_missed),
        })
    return out


def primary_groups(types: pd.Series, y: np.ndarray) -> tuple[dict, list]:
    """Masks of the primary types for one outcome; types with 1 to 9 positives pooled (no derivable cell)."""
    totals = {t: int(((types == t) & (y == 1)).sum()) for t in AT.TYPES}
    published, pooled = pool_small_cells(totals)
    groups = {t: (types == t).to_numpy() for t in published if t != POOLED_LABEL}
    if pooled:
        groups[POOLED_LABEL] = types.isin(pooled).to_numpy()
    return groups, pooled


def ceiling(df: pd.DataFrame, outcome: str) -> dict:
    pos = df[outcome] == 1
    p = int(pos.sum())
    primary = int((pos & df["primary_type"].isin(AT.AFTER_SIGNING)).sum())
    anyflag = int((pos & df[list(AT.AFTER_SIGNING)].eq(1).any(axis=1)).sum())
    return {"positives": M.show(p),
            "after_signing_primary_%": M.rate_or_hidden(primary, p),
            "after_signing_any_flag_%": M.rate_or_hidden(anyflag, p),
            "recall_bound_primary_%": None if M.rate_or_hidden(primary, p) == SUPPRESSED else round(100 - 100 * primary / p, 2),
            "recall_bound_any_flag_%": None if M.rate_or_hidden(anyflag, p) == SUPPRESSED else round(100 - 100 * anyflag / p, 2)}


def cmd_types(args, processed: Path, log=print) -> int:
    t0 = time.time()
    debug = args.debug_frac is not None
    out_file = REPO_ROOT / "results" / OUT_NAME
    if not debug and out_file.exists() and not args.overwrite:
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = R.provenance(REPO_ROOT, S.DATA_TAG, S.PROTOCOL_VERSION, "tools/wp0_addendum_types.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, args.debug_frac, log)
    df["note_id"] = df["note_id"].astype(str)
    folds = df["fold"].to_numpy()
    positives = set(df.loc[df["has_addendum"] == 1, "note_id"])
    typed = load_types(processed, positives, args.refresh, debug, log)
    df = df.merge(typed.drop(columns="types_version"), on="note_id", how="left", validate="one_to_one")
    untyped = int(((df["has_addendum"] == 1) & df["primary_type"].isna()).sum())
    if untyped and not debug:
        raise D.CheckFailed(f"{M.show(untyped)} training positives have no addendum text")
    df["primary_type"] = df["primary_type"].fillna("none")
    df[list(AT.PRIORITY)] = df[list(AT.PRIORITY)].fillna(0).astype("int8")
    nesting = {"c1_with_pathology_flag": int(((df["has_unplanned_addendum"] == 1) & (df["pathology"] == 1)).sum()),
               "reference_without_text": untyped}
    scores = model_scores(processed, df, folds, fhash, ohash, debug, log)

    tables, flag_tables, recall_check, pooled_info = [], [], [], {}
    for outcome, label in S.OUTCOMES.items():
        y = df[outcome].to_numpy()
        groups, pooled = primary_groups(df["primary_type"], y)
        pooled_info[label] = pooled
        flags = {t: (df[t] == 1).to_numpy() for t in AT.PRIORITY}
        for model, key in MODELS.items():
            if key not in scores:
                continue
            for cap in CAPACITIES:
                w = AT.queue_weights(scores[key][outcome], folds, cap, S.SEED)
                recall_check.append({"model": model, "outcome": label, "capacity_%": int(round(cap * 100)),
                                     "recall_%": M.rate_or_hidden((w * (y == 1)).sum(), (y == 1).sum())})
                head = {"model": model, "outcome": label, "capacity_%": int(round(cap * 100))}
                tables += [{**head, **r} for r in breakdown(groups, y, w, partition=True)]
                flag_tables += [{**head, **r} for r in breakdown(flags, y, w, partition=False)]
        log(f"{label}: primary types {', '.join(f'{k}' for k in groups)}")

    summary = pd.DataFrame([r for r in tables if r["model"] == "GBM+text"] or tables)
    if not summary.empty:
        log(summary[["outcome", "capacity_%", "group", "positives", "recall_in_group_%", "share_of_missed_%"]].to_string(index=False))
    log(pd.DataFrame(recall_check).to_string(index=False))
    payload = {
        "types_version": AT.TYPES_VERSION, "types": list(AT.TYPES), "priority": list(AT.PRIORITY),
        "after_signing": list(AT.AFTER_SIGNING), "rules_source": "src/addenda/addendum_types.py",
        "rules_sha256": AT.rules_fingerprint(),
        "status": "rules v0.2 after a rule check on 148 read addenda (one reader); agreement measured on the same sample",
        "addenda_per_report": {"reports_with_more_than_one": M.show((df["n_addenda"].fillna(0) > 1).sum())},
        "primary_type_table": tables, "flag_table": flag_tables, "recall_check": recall_check,
        "pooled_primary_types": pooled_info,
        "ceiling": {label: ceiling(df, outcome) for outcome, label in S.OUTCOMES.items()},
        "checks": {k: M.show(v) for k, v in nesting.items()},
        "note": "train CV, out-of-fold scores of the official runs, no refit; aggregates only, cells 1-9 hidden",
    }
    settings = {**S.settings_dict(), "wp0_capacities": list(CAPACITIES), "wp0_models": list(MODELS)}
    R.write_results(out_file, payload, prov=prov, settings=settings, data_versions=versions, fold_hash=fhash,
                    debug=debug, overwrite=args.overwrite, log=log)
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return 0


def cmd_sample(args, processed: Path, log=print) -> int:
    folder = wp0_dir(processed)
    cache = folder / CACHE_NAME
    if not cache.is_file():
        raise D.CheckFailed("run the types command first (it writes the local type cache)")
    typed = pd.read_parquet(cache)
    typed["note_id"] = typed["note_id"].astype(str)
    df, _versions, _f, _o = prepare(processed, None, log)
    df["note_id"], df["subject_id"] = df["note_id"].astype(str), df["subject_id"].astype(str)
    frame = typed.merge(df[["note_id", "subject_id"]], on="note_id", how="inner", validate="one_to_one")
    rng = np.random.default_rng(SAMPLE_SEED)
    frame = frame.iloc[rng.permutation(len(frame))].drop_duplicates("subject_id")
    picked = pd.concat([g.head(args.n_other if t == "other" else args.n_per_type)
                        for t, g in frame.groupby("primary_type", sort=True)])
    picked = picked.iloc[rng.permutation(len(picked))].reset_index(drop=True)
    picked["item_no"] = np.arange(1, len(picked) + 1)
    picked["second_reading"] = 0
    picked.loc[rng.choice(len(picked), size=min(SECOND_N, len(picked)), replace=False), "second_reading"] = 1
    build, links = addendum_links(set(picked["note_id"]))
    to_parent = dict(zip(links["addendum_id"], links["parent_id"]))
    texts: dict = {}

    def handle(chunk: pd.DataFrame) -> None:
        for aid, text in zip(chunk["note_id"].astype(str), chunk["text"]):
            texts.setdefault(to_parent[aid], []).append(text if isinstance(text, str) else "")

    counts.stream_addenda(build, set(to_parent), handle)
    sheet = pd.DataFrame({"item_no": picked["item_no"],
                          "addendum_text": [JOIN.join(texts.get(i, [])) for i in picked["note_id"]],
                          "reader_type": "", "reader_second_type": "", "comment": ""})
    key = picked[["item_no", "note_id", "primary_type", "second_reading", *AT.PRIORITY]]
    sheet.to_csv(folder / SHEET_NAME, index=False, encoding="utf-8-sig")
    key.to_parquet(folder / KEY_NAME, index=False)
    digest = hashlib.sha256(pd.util.hash_pandas_object(key[["item_no", "note_id"]], index=False).values.tobytes()).hexdigest()
    log(f"read sheet: {FOLDER}/{SHEET_NAME} ({len(sheet)} items, up to {args.n_per_type} per rule type and {args.n_other} of other, one per patient)")
    log(f"items for an optional second reading: {', '.join(map(str, sorted(picked.loc[picked['second_reading'] == 1, 'item_no'])))}")
    log(f"key hash {digest[:16]}; allowed reader_type values: {', '.join(AT.TYPES)}")
    log("the sheet holds addendum text: keep it in the local folder, never commit or share it")
    return 0


def cmd_check(args, processed: Path, log=print) -> int:
    """Rules of the current version applied to the sheet's addendum text and compared with the reader's types."""
    folder = wp0_dir(processed)
    sheet = pd.read_csv(args.sheet, encoding="utf-8-sig", dtype=str).fillna("")
    sheet["item_no"] = sheet["item_no"].astype(int)
    for column in ("reader_type", "reader_second_type"):
        sheet[column] = sheet[column].astype(str).str.strip().str.lower()
    unknown = sorted((set(sheet["reader_type"]) | set(sheet["reader_second_type"])) - set(AT.TYPES) - {""})
    if unknown:
        raise D.CheckFailed(f"unknown reader_type values: {unknown}; allowed: {list(AT.TYPES)}")
    typed = AT.type_frame(sheet["addendum_text"])
    done = pd.DataFrame({"primary_type": typed["primary_type"], "reader_type": sheet["reader_type"],
                         "reader_second_type": sheet["reader_second_type"]})
    done = done[done["reader_type"] != ""]
    rows = []
    for t in AT.TYPES:
        by_rule = done[done["primary_type"] == t]
        by_reader = done[done["reader_type"] == t]
        rows.append({"type": t, "items_rule": len(by_rule),
                     "precision_rule_%": round(100 * (by_rule["reader_type"] == t).mean(), 1) if len(by_rule) else None,
                     "precision_rule_either_%": round(100 * ((by_rule["reader_type"] == t) | (by_rule["reader_second_type"] == t)).mean(), 1) if len(by_rule) else None,
                     "items_reader": len(by_reader),
                     "recall_rule_%": round(100 * (by_reader["primary_type"] == t).mean(), 1) if len(by_reader) else None})
    table = pd.DataFrame(rows)
    overall = round(100 * (done["reader_type"] == done["primary_type"]).mean(), 1) if len(done) else None
    either = round(100 * ((done["reader_type"] == done["primary_type"]) | (done["reader_second_type"] == done["primary_type"])).mean(), 1) if len(done) else None
    log(f"rules {AT.TYPES_VERSION}")
    log(table.to_string(index=False))
    log(f"answered {len(done)} of {len(sheet)}; overall agreement {overall} % (main or second type: {either} %)")
    log("types below 80 % precision: " + ", ".join(table.loc[table["precision_rule_%"].fillna(100) < 80, "type"]))
    (folder / CHECK_NAME.replace(".json", f"_{AT.TYPES_VERSION}.json")).write_text(json.dumps(
        {"types_version": AT.TYPES_VERSION, "answered": len(done), "overall_agreement_%": overall,
         "agreement_main_or_second_%": either, "table": rows}, indent=2), encoding="utf-8")
    log(f"local result: {FOLDER}/{CHECK_NAME.replace('.json', f'_{AT.TYPES_VERSION}.json')} (share percentages only outside the laptop)")
    return 0


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_wp0", TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scores_6y(processed: Path, df: pd.DataFrame, base: str, key: str, stacking_b1: bool, log=print) -> dict:
    """Out-of-fold scores in df order: B1, the encoder in force, ENC and the stacking in force (protocol 6y C)."""
    fs = load_tool("fusion_stacking")
    diag = fs.load_diag()
    bc, ft = diag.load_tools()
    cohort = ft.Cohort(processed, debug=False)
    position = cohort.position.reindex(df["note_id"].astype(str).to_numpy())
    if position.isna().any():
        raise D.CheckFailed("reports of the baselines cohort are missing in the encoder cohort")
    idx = position.to_numpy(dtype=np.int64)

    def full(by_fold: dict) -> np.ndarray:
        out = np.full((cohort.n, len(ft.OUTCOMES)), np.nan)
        for f, block in by_fold.items():
            out[cohort.fold == f] = block
        return out[idx]

    b3_dir = processed / "model_runs" / diag.B3_RUN
    bc.check_name_matches(b3_dir, cohort.fold_hash, cohort.order_hash)
    b3 = bc.scores_from_npz(b3_dir, cohort, ft.OUTCOMES, ft.LABELS, "b3")
    encoders = {}
    for label, run_key in ((fs.BASE_LABELS.get(base, base), key), ("ENC", fs.ENC_KEY)):
        run, pattern = diag.encoder_names(run_key)
        paths = [processed / "scores" / pattern.format(k=k) for k in range(5)]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise D.CheckFailed(f"{label} scores missing: {missing}")
        encoders[label] = diag.encoder_scores(paths, cohort, bc, ft.LABELS)
        log(f"{label} run: {run}")
    name = fs.BASE_LABELS.get(base, base)
    exams = pd.read_parquet(processed / "dataset.parquet", columns=["note_id", "main_exam_name"])
    exams = exams.assign(note_id=exams["note_id"].astype(str)).set_index("note_id")["main_exam_name"]
    b1 = fs.b1_out_of_fold(exams.reindex(cohort.note_id).to_numpy(dtype=object), cohort.y, cohort.fold, ft.N_FOLDS)
    ft.apply_options(base_model=base)
    truncated = diag.token_lengths(processed, cohort, ft, processed / "diagnostics") > ft.MAX_LENGTH - 2
    if stacking_b1:
        stack, _ = fs.stacked_scores_b1(cohort, b3, encoders[name], b1, truncated, ft.N_FOLDS)
        stack_name = f"Stacking ({name}) + B1"
    else:
        stack, _ = fs.stacked_scores(cohort, b3, encoders[name], truncated, ft.N_FOLDS)
        stack_name = f"Stacking ({name})"
    log(f"stacking in force: {stack_name}")
    out = {}
    for label, by_fold in (("B1 exam-name", b1), (name, encoders[name]), ("ENC (descriptive)", encoders["ENC"]),
                           (stack_name, stack)):
        array = full(by_fold)
        if np.isnan(array).any():
            raise D.CheckFailed(f"{label}: some reports have no score")
        out[label] = {o: array[:, j] for j, o in enumerate(ft.OUTCOMES)}
    return out


def cmd_types6y(args, processed: Path, log=print) -> int:
    t0 = time.time()
    debug = args.debug_frac is not None
    out_file = REPO_ROOT / "results" / OUT_NAME_6Y
    if not debug and out_file.exists() and not args.overwrite:
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    base = args.base_model
    key = args.enc_key or ("db82039a5c32" if base == "radbert" else None)
    if key is None:
        raise D.CheckFailed("--enc-key is needed for an encoder other than RadBERT")
    prov = R.provenance(REPO_ROOT, S.DATA_TAG, S.PROTOCOL_VERSION, "tools/wp0_addendum_types.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, args.debug_frac, log)
    df["note_id"] = df["note_id"].astype(str)
    folds = df["fold"].to_numpy()
    positives = set(df.loc[df["has_addendum"] == 1, "note_id"])
    typed = load_types(processed, positives, args.refresh, debug, log)
    df = df.merge(typed.drop(columns="types_version"), on="note_id", how="left", validate="one_to_one")
    untyped = int(((df["has_addendum"] == 1) & df["primary_type"].isna()).sum())
    if untyped and not debug:
        raise D.CheckFailed(f"{M.show(untyped)} training positives have no addendum text")
    df["primary_type"] = df["primary_type"].fillna("none")
    scores = model_scores(processed, df, folds, fhash, ohash, debug, log)
    named = {"B3 TF-IDF LR": scores.get("b3"), "GBM+text": scores.get("gbm")}
    named.update(scores_6y(processed, df, base, key, args.stacking_b1, log))
    named = {k: v for k, v in named.items() if v is not None}

    narrow = ((df["has_addendum"] == 1) & df["primary_type"].isin(NARROW_TYPES)).to_numpy().astype(int)
    tables, narrow_rows, recall_check, pooled_info = [], [], [], {}
    for outcome, label in S.OUTCOMES.items():
        y = df[outcome].to_numpy()
        groups, pooled = primary_groups(df["primary_type"], y)
        pooled_info[label] = pooled
        for model, by_outcome in named.items():
            for cap in CAPACITIES_6Y:
                w = AT.queue_weights(by_outcome[outcome], folds, cap, S.SEED)
                head = {"model": model, "outcome": label, "capacity_%": int(round(cap * 100))}
                recall_check.append({**head, "recall_%": M.rate_or_hidden((w * (y == 1)).sum(), (y == 1).sum())})
                tables += [{**head, **r} for r in breakdown(groups, y, w, partition=True)]
    for model, by_outcome in named.items():
        for cap in CAPACITIES_6Y:
            w = AT.queue_weights(by_outcome["has_addendum"], folds, cap, S.SEED)
            n, found = float(narrow.sum()), float((w * narrow).sum())
            hidden = hide_pair(found, n - found)
            narrow_rows.append({"model": model, "scores_trained_under": "reference", "outcome": NARROW_LABEL,
                                "capacity_%": int(round(cap * 100)), "positives": M.show(n),
                                "found": SUPPRESSED if hidden else M.show(found),
                                "recall_%": SUPPRESSED if hidden else M.rate_or_hidden(found, n)})
    log(pd.DataFrame(recall_check).to_string(index=False))
    log(pd.DataFrame(narrow_rows).to_string(index=False))
    payload = {
        "protocol": "6y C", "types_version": AT.TYPES_VERSION, "types": list(AT.TYPES),
        "rules_source": "src/addenda/addendum_types.py", "rules_sha256": AT.rules_fingerprint(),
        "narrow_error_type_outcome": {"definition": "linked addendum whose primary type is one of " + ", ".join(NARROW_TYPES),
                                      "status": "exploratory; never decisive; describes how well a queue finds this type"},
        "models": list(named), "capacities": [int(round(c * 100)) for c in CAPACITIES_6Y],
        "primary_type_table": tables, "error_type_narrow": narrow_rows, "recall_check": recall_check,
        "pooled_primary_types": pooled_info,
        "note": "train CV, out-of-fold scores, no refit; aggregates only, cells 1-9 hidden; validation not used",
    }
    settings = {**S.settings_dict(), "wp0_capacities": [int(round(c * 100)) for c in CAPACITIES_6Y],
                "wp0_models": list(named), "encoder": {"base_model": base, "enc_key": key},
                "stacking_with_b1": bool(args.stacking_b1)}
    R.write_results(out_file, payload, prov=prov, settings=settings, data_versions=versions, fold_hash=fhash,
                    debug=debug, overwrite=args.overwrite, log=log)
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WP0: types of found and missed addenda (train CV, aggregates).")
    sub = parser.add_subparsers(dest="command", required=True)
    p_types = sub.add_parser("types")
    p_types.add_argument("--debug-frac", type=float, default=None)
    p_types.add_argument("--overwrite", action="store_true")
    p_types.add_argument("--refresh", action="store_true", help="read the addendum texts again instead of the cache")
    p_sample = sub.add_parser("sample")
    p_sample.add_argument("--n-per-type", type=int, default=12)
    p_sample.add_argument("--n-other", type=int, default=40, help="items of the primary type other (largest group)")
    p_check = sub.add_parser("check")
    p_check.add_argument("--sheet", type=Path, required=True)
    p_6y = sub.add_parser("types6y")
    p_6y.add_argument("--debug-frac", type=float, default=None)
    p_6y.add_argument("--overwrite", action="store_true")
    p_6y.add_argument("--refresh", action="store_true", help="read the addendum texts again instead of the cache")
    p_6y.add_argument("--base-model", default="radbert", help="base model of the encoder in force (default radbert)")
    p_6y.add_argument("--enc-key", default=None, help="settings key of its CV run (default: the RadBERT run)")
    p_6y.add_argument("--stacking-b1", action="store_true", help="the stacking in force includes x_B1 (6y B accepted)")
    args = parser.parse_args(argv)
    processed = Path(load_config().processed)
    command = {"types": cmd_types, "sample": cmd_sample, "check": cmd_check, "types6y": cmd_types6y}[args.command]
    try:
        return command(args, processed)
    except (D.CheckFailed, R.RefusedToWrite, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
