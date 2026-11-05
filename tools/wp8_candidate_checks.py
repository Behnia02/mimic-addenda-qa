#!/usr/bin/env python3
"""WP8 data check of the candidate inputs N1-N7 on the training split (protocol section 6l).

For every candidate: the addendum rate of reports with and without the feature under reference, c1 and c3, the rate
for the candidate's target types (WP0 types, rules v0.3), and the Mantel-Haenszel rate ratio across the ten deciles of
the B3 out-of-fold score (is the signal new beyond B3?). The pass rule of section 6l is applied and written with the
numbers. Nothing is fitted; no model changes.

Stages: (1) train cohort and folds as in the official runs; (2) pass 1 over the cleaned report text: sections,
measurements, sides, repeated words, critical terms, token counts (cached locally); (3) pass 2: rare-token counts
against the training vocabulary; (4) thresholds and section norms without labels; (5) N6 from the report times;
(6) checks -> results/wp8_candidate_checks.json (full run, clean tree).

Privacy: report text is read in batches and never stored or printed; the local cache in <processed>/wp8/ holds ids
and numbers only. Counts of 1 to 9 are never shown.

Usage (repo root, environment active):  python tools/wp8_candidate_checks.py --debug-frac 0.02
                                         python tools/wp8_candidate_checks.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]

from addenda import addendum_types as AT  # noqa: E402
from addenda import wp8_candidates as W  # noqa: E402
from addenda.config import load_config  # noqa: E402
from addenda.models import data as D  # noqa: E402
from addenda.models import metrics as M  # noqa: E402
from addenda.models import results as R  # noqa: E402
from addenda.models import settings as S  # noqa: E402
from addenda.models.cohort import prepare  # noqa: E402
from addenda.small_cells import SUPPRESSED  # noqa: E402

SCRIPT_VERSION = "1.0.1"
FOLDER = "wp8"
CACHE_NAME = "report_rows_{key}.parquet"
OUT_NAME = "wp8_candidate_checks.json"
WP0_CACHE = Path("wp0") / "addendum_types.parquet"
WP0_VERSION = "WP0-types-v0.3"
CHECK_OUTCOMES = ("has_addendum", "has_unannounced_unplanned_addendum")
RATIO_QUANTILE = 0.10
RARE_SHARE_QUANTILE = 0.90
MIN_TOKEN_COUNT = 5
MIN_REPORTS = 1000
RR_MIN = 1.5
MH_MIN = 1.3
N_DECILES = 10

CANDIDATES = {
    "N1": {"name": "impression leaves findings out", "targets": ("added_finding",)},
    "N2": {"name": "measurement conflict", "targets": ("correction",)},
    "N3": {"name": "side conflict", "targets": ("laterality", "correction")},
    "N4": {"name": "dictation artefacts", "targets": ("dictation", "correction")},
    "N5": {"name": "critical finding without documented communication", "targets": ("communication",)},
    "N6": {"name": "earlier addenda of the patient (30-day gap)", "targets": ()},
    "N7": {"name": "missing expected section", "targets": ("added_finding", "other")},
}


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_wp8", REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pass_one(df: pd.DataFrame, processed: Path, key: str, debug: bool, log=print) -> tuple[pd.DataFrame, Counter]:
    folder = Path(processed) / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / CACHE_NAME.format(key=key)
    vocab_cache = folder / f"vocabulary_{key}.parquet"
    if cache.is_file() and vocab_cache.is_file():
        rows = pd.read_parquet(cache)
        if rows["note_id"].astype(str).tolist() == df["note_id"].astype(str).tolist():
            vocab = pd.read_parquet(vocab_cache)
            log("pass 1 loaded from the local cache")
            return rows.drop(columns="note_id"), Counter(dict(zip(vocab["token"], vocab["count"])))
    reader = D.TextReader(D.files(processed)["clean"], df["note_id"], S.B3_TEXT_COLUMN, S.B3_BATCH)
    columns = list(W.report_row("").keys())
    out = {c: np.full(len(df), np.nan) for c in columns}
    vocab: Counter = Counter()
    seen = np.zeros(len(df), dtype=bool)
    t0 = time.time()
    for k, (pos, texts) in enumerate(reader.batches(np.ones(len(df), dtype=bool)), start=1):
        for p, text in zip(pos, texts):
            row = W.report_row(text)
            for c in columns:
                out[c][p] = row[c]
            vocab.update(W.tokens(text))
        seen[pos] = True
        if k % 20 == 0:
            log(f"  pass 1: {M.show(seen.sum())} reports, {(time.time() - t0) / 60:.1f} min")
    if not seen.all():
        raise D.CheckFailed("some reports were not read in pass 1")
    rows = pd.DataFrame(out)
    for c in columns:
        if c != "impression_findings_ratio":
            rows[c] = rows[c].astype("int64")
    if not debug:
        rows.assign(note_id=df["note_id"].astype(str).to_numpy()).to_parquet(cache, index=False)
        pd.DataFrame({"token": list(vocab), "count": list(vocab.values())}).to_parquet(vocab_cache, index=False)
        log(f"pass 1 cached locally in {FOLDER}/ (ids and numbers only)")
    return rows, vocab


def pass_two(df: pd.DataFrame, processed: Path, vocab: Counter, key: str, debug: bool, log=print) -> np.ndarray:
    cache = Path(processed) / FOLDER / f"rare_tokens_{key}.parquet"
    if cache.is_file():
        saved = pd.read_parquet(cache)
        if saved["note_id"].astype(str).tolist() == df["note_id"].astype(str).tolist():
            log("pass 2 loaded from the local cache")
            return saved["n_rare_tokens"].to_numpy()
    reader = D.TextReader(D.files(processed)["clean"], df["note_id"], S.B3_TEXT_COLUMN, S.B3_BATCH)
    rare = np.full(len(df), -1, dtype=np.int64)
    for pos, texts in reader.batches(np.ones(len(df), dtype=bool)):
        rare[pos] = [W.rare_token_count(t, vocab, MIN_TOKEN_COUNT) for t in texts]
    if (rare < 0).any():
        raise D.CheckFailed("some reports were not read in pass 2")
    if not debug:
        pd.DataFrame({"note_id": df["note_id"].astype(str).to_numpy(), "n_rare_tokens": rare}).to_parquet(cache, index=False)
    log("pass 2 done")
    return rare


def report_times(df: pd.DataFrame, processed: Path) -> pd.Series:
    ids = df["note_id"].astype(str)
    table = pq.read_table(D.files(processed)["dataset"], columns=["note_id", "charttime"]).to_pandas()
    table["note_id"] = table["note_id"].astype(str)
    times = table.set_index("note_id")["charttime"].reindex(ids.to_numpy())
    if times.isna().any():
        raise D.CheckFailed("some reports have no charttime")
    return pd.Series(pd.to_datetime(times.to_numpy()), index=df.index)


def wp0_types(df: pd.DataFrame, processed: Path) -> pd.Series:
    path = Path(processed) / WP0_CACHE
    if not path.is_file():
        raise D.CheckFailed("WP0 type cache not found: run tools/wp0_addendum_types.py types first")
    typed = pd.read_parquet(path, columns=["note_id", "primary_type", "types_version"])
    if set(typed["types_version"]) != {WP0_VERSION}:
        raise D.CheckFailed(f"WP0 type cache is not {WP0_VERSION}")
    typed["note_id"] = typed["note_id"].astype(str)
    return df["note_id"].astype(str).map(typed.set_index("note_id")["primary_type"]).fillna("none")


def score_deciles(score: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.zeros(len(score), dtype=np.int8)
    for f in np.unique(folds):
        m = folds == f
        ranks = pd.Series(score[m]).rank(method="first", pct=True).to_numpy()
        out[m] = np.minimum((ranks * N_DECILES).astype(int), N_DECILES - 1)
    return out


def shown_rr(rr: tuple, a: float, c: float):
    if a < 10 or c < 10 or not np.isfinite(rr[0]):
        return SUPPRESSED if (0 < a < 10 or 0 < c < 10) else None
    return [round(v, 2) for v in rr]


def check_candidate(code: str, x: np.ndarray, df: pd.DataFrame, types: pd.Series, deciles: dict) -> dict:
    n1, n0 = int((x == 1).sum()), int((x == 0).sum())
    out = {"candidate": code, "name": CANDIDATES[code]["name"], "targets": list(CANDIDATES[code]["targets"]),
           "reports_with": M.show(n1), "reports_without": M.show(n0), "by_outcome": {}}
    cond2, cond4 = [], []
    for outcome, label in S.OUTCOMES.items():
        y = df[outcome].to_numpy()
        a, c = float(y[x == 1].sum()), float(y[x == 0].sum())
        rr = W.rate_ratio(a, n1, c, n0)
        entry = {"positives_with": M.show(a), "positives_without": M.show(c),
                 "rate_with_%": M.rate_or_hidden(a, n1), "rate_without_%": M.rate_or_hidden(c, n0),
                 "rate_ratio_ci": shown_rr(rr, a, c)}
        if outcome in deciles:
            mh = W.mantel_haenszel_rr(y, x, deciles[outcome])
            entry["mh_rate_ratio_within_b3_deciles_ci"] = shown_rr(mh, a, c)
        out["by_outcome"][label] = entry
        if outcome in CHECK_OUTCOMES:
            cond2.append(a >= 10 and c >= 10 and rr[0] >= RR_MIN and rr[1] > 1)
            mh = W.mantel_haenszel_rr(y, x, deciles[outcome])
            cond4.append(a >= 10 and c >= 10 and np.isfinite(mh[0]) and mh[0] >= MH_MIN and mh[1] > 1)
    targets = CANDIDATES[code]["targets"]
    if targets:
        yt = ((df["has_addendum"] == 1) & types.isin(targets)).to_numpy().astype(int)
        a, c = float(yt[x == 1].sum()), float(yt[x == 0].sum())
        rr = W.rate_ratio(a, n1, c, n0)
        out["target_type"] = {"positives_with": M.show(a), "positives_without": M.show(c),
                              "rate_with_%": M.rate_or_hidden(a, n1), "rate_without_%": M.rate_or_hidden(c, n0),
                              "rate_ratio_ci": shown_rr(rr, a, c)}
        cond3 = bool(a >= 10 and c >= 10 and rr[0] >= RR_MIN)
    else:
        out["target_type"] = "all types (no separate target)"
        cond3 = True
    conditions = {"1_frequency": bool(n1 >= MIN_REPORTS and n0 >= MIN_REPORTS),
                  "2_association_reference_and_c3": bool(all(cond2)),
                  "3_target_type": cond3,
                  "4_new_beyond_b3_reference_and_c3": bool(all(cond4))}
    out["conditions"] = conditions
    out["passes"] = bool(all(conditions.values()))
    return out


def run(args, processed: Path, log=print) -> dict:
    t0 = time.time()
    debug = args.debug_frac is not None
    out_file = REPO_ROOT / "results" / OUT_NAME
    if not debug and out_file.exists() and not args.overwrite:
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = R.provenance(REPO_ROOT, S.DATA_TAG, S.PROTOCOL_VERSION, "tools/wp8_candidate_checks.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, args.debug_frac, log)
    folds = df["fold"].to_numpy()
    key = f"{W.CANDIDATES_VERSION}_{ohash[:12]}"
    rows, vocab = pass_one(df, processed, key, debug, log)
    rows["n_rare_tokens"] = pass_two(df, processed, vocab, key, debug, log)
    ratio_threshold = float(rows["impression_findings_ratio"].quantile(RATIO_QUANTILE))
    share = rows["n_rare_tokens"] / rows["n_tokens"].where(rows["n_tokens"] > 0)
    rare_share_threshold = float(share.quantile(RARE_SHARE_QUANTILE))
    norms = W.expected_sections(df["main_exam_name"], rows["section_mask"])
    features = {
        "N1": W.n1_flag(rows, ratio_threshold),
        "N2": rows["n2_measurement_conflict"].to_numpy().astype("int8"),
        "N3": rows["n3_side_conflict"].to_numpy().astype("int8"),
        "N4": W.n4_flag(rows, rare_share_threshold),
        "N5": rows["n5_critical_unreported"].to_numpy().astype("int8"),
        "N6": W.n6_flag(df["subject_id"], report_times(df, processed), df["has_addendum"]),
        "N7": W.n7_flag(df["main_exam_name"], rows["section_mask"], norms),
    }
    types = wp0_types(df, processed)
    base = load_script("11_baselines")
    try:
        b3 = base.main_run_scores(processed, df, folds, fhash, ohash, debug)
    except D.CheckFailed:
        if not debug:
            raise
        log("DEBUG: no B3 checkpoints for this subsample; random scores used for the deciles")
        rng = np.random.default_rng(S.SEED)
        b3 = {o: rng.random(len(df)) for o in S.OUTCOMES}
    deciles = {o: score_deciles(b3[o], folds) for o in S.OUTCOMES}
    checks = [check_candidate(code, x, df, types, deciles) for code, x in features.items()]
    for c in checks:
        ref = c["by_outcome"]["reference"]
        c3 = c["by_outcome"]["c3"]
        log(f"{c['candidate']} {c['name']}: with {c['reports_with']} | RR ref {ref['rate_ratio_ci']} c3 {c3['rate_ratio_ci']} "
            f"| MH ref {ref.get('mh_rate_ratio_within_b3_deciles_ci')} c3 {c3.get('mh_rate_ratio_within_b3_deciles_ci')} "
            f"| {'PASS' if c['passes'] else 'fail'} {c['conditions']}")
    payload = {
        "candidates_version": W.CANDIDATES_VERSION, "wp0_types_version": WP0_VERSION,
        "rule": {"min_reports_with_and_without": MIN_REPORTS, "rate_ratio_min": RR_MIN, "mh_rate_ratio_min": MH_MIN,
                 "outcomes_for_conditions_2_and_4": [S.OUTCOMES[o] for o in CHECK_OUTCOMES],
                 "b3_deciles": "within fold, out-of-fold scores of the main run"},
        "thresholds": {"n1_impression_findings_ratio_decile_10": round(ratio_threshold, 4),
                       "n4_rare_token_share_decile_90": round(rare_share_threshold, 4),
                       "n4_rare_word": f"fewer than {MIN_TOKEN_COUNT} occurrences in the training reports", "n6_gap_days": 30,
                       "n7_exams_with_norm": M.show(len(norms))},
        "checks": checks,
        "passed": [c["candidate"] for c in checks if c["passes"]],
        "note": "train CV, aggregates only, cells 1-9 hidden; thresholds own choices fixed in protocol 6l before the counts",
    }
    settings = {**S.settings_dict(), "wp8_candidates": {k: v["name"] for k, v in CANDIDATES.items()}}
    R.write_results(out_file, payload, prov=prov, settings=settings, data_versions=versions, fold_hash=fhash,
                    debug=debug, overwrite=args.overwrite, log=log)
    log(f"passed: {payload['passed'] or 'none'}")
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WP8 data check of the candidate inputs N1-N7 (protocol 6l).")
    parser.add_argument("--debug-frac", type=float, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        run(args, Path(load_config().processed))
    except (D.CheckFailed, R.RefusedToWrite, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
