#!/usr/bin/env python3
"""WP8 round 2 (protocol section 6l-b): trigger-based candidates T1-T4 and data-driven candidates D1-D3,
checked at the top of the B3 ranking.

Stages: (1) train cohort and folds as in the official runs; report times, modality group and exam from the dataset;
(2) the round-1 caches (sections, rare words) are reused, pass 3 over the cleaned text adds the section lengths and
counts of the discovery list (cached locally); (3) T1-T4 from the patient's earlier reports; (4) discovery of D1-D3 on
folds 0 and 1, confirmation on folds 2 to 4; (5) pass rule -> results/wp8_round2_checks.json (full run, clean tree).

Privacy: report text is read in batches and never stored or printed; the local caches in <processed>/wp8/ hold ids
and numbers only. Counts of 1 to 9 are never shown; small numbers are written as text.

Usage (repo root, environment active):  python tools/wp8_round2_checks.py --debug-frac 0.02
                                         python tools/wp8_round2_checks.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]

from addenda import wp8_candidates as W  # noqa: E402
from addenda import wp8_round2 as W2  # noqa: E402
from addenda.config import load_config  # noqa: E402
from addenda.models import data as D  # noqa: E402
from addenda.models import metrics as M  # noqa: E402
from addenda.models import results as R  # noqa: E402
from addenda.models import settings as S  # noqa: E402
from addenda.models.cohort import prepare  # noqa: E402
from addenda.small_cells import SUPPRESSED  # noqa: E402

SCRIPT_VERSION = "1.0.0"
FOLDER = "wp8"
OUT_NAME = "wp8_round2_checks.json"
CHECK_OUTCOMES = ("has_addendum", "has_unannounced_unplanned_addendum")
DISCOVERY_FOLDS = (0, 1)
CONFIRMATION_FOLDS = (2, 3, 4)
MIN_REPORTS = 1000
MIN_ZONE_REPORTS = 200
RR_TARGET_MIN = 1.5
ZONE_MIN = 1.3
MAX_DISCOVERED = 3

TRIGGERS = {
    "T1": {"name": "prior exam of the same modality despite no comparison", "targets": ("prior_study",)},
    "T2": {"name": "prior exam of the same exam despite no comparison", "targets": ("prior_study",)},
    "T3": {"name": "missing or almost empty indication", "targets": ("clinical_info",)},
    "T4": {"name": "exam of the same modality within the previous 24 hours", "targets": ("prior_study", "added_finding")},
}


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_r2", REPO_ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_r2", REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dataset_columns(df: pd.DataFrame, processed: Path) -> pd.DataFrame:
    table = pq.read_table(D.files(processed)["dataset"], columns=["note_id", "charttime", "modality_group"]).to_pandas()
    table["note_id"] = table["note_id"].astype(str)
    extra = table.set_index("note_id").reindex(df["note_id"].astype(str).to_numpy())
    if extra["charttime"].isna().any():
        raise D.CheckFailed("some reports have no charttime")
    return pd.DataFrame({"charttime": pd.to_datetime(extra["charttime"].to_numpy()),
                         "modality_group": extra["modality_group"].fillna("unknown").to_numpy()}, index=df.index)


def pass_three(df: pd.DataFrame, processed: Path, key: str, debug: bool, log=print) -> pd.DataFrame:
    cache = Path(processed) / FOLDER / f"properties_{W2.ROUND2_VERSION}_{key}.parquet"
    ids = df["note_id"].astype(str)
    if cache.is_file():
        saved = pd.read_parquet(cache)
        if saved["note_id"].astype(str).tolist() == ids.tolist():
            log("pass 3 loaded from the local cache")
            return saved.drop(columns="note_id")
    reader = D.TextReader(D.files(processed)["clean"], df["note_id"], S.B3_TEXT_COLUMN, S.B3_BATCH)
    columns = list(W2.property_row("").keys())
    out = {c: np.full(len(df), -1, dtype=np.int64) for c in columns}
    t0 = time.time()
    for k, (pos, texts) in enumerate(reader.batches(np.ones(len(df), dtype=bool)), start=1):
        for p, text in zip(pos, texts):
            row = W2.property_row(text)
            for c in columns:
                out[c][p] = row[c]
        if k % 20 == 0:
            log(f"  pass 3: batch {k}, {(time.time() - t0) / 60:.1f} min")
    frame = pd.DataFrame(out)
    if (frame < 0).any().any():
        raise D.CheckFailed("some reports were not read in pass 3")
    if not debug:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        frame.assign(note_id=ids.to_numpy()).to_parquet(cache, index=False)
        log(f"pass 3 cached locally in {FOLDER}/ (ids and numbers only)")
    return frame


def shown(rr: tuple, a: float, c: float):
    if a < 10 or c < 10 or not np.isfinite(rr[0]):
        return SUPPRESSED if (0 < a < 10 or 0 < c < 10) else None
    return [round(v, 2) for v in rr]


def zone_check(x: np.ndarray, df: pd.DataFrame, deciles: dict, mask: np.ndarray) -> tuple[dict, bool]:
    """Condition 3 within the B3 top-20 % zone and ``mask``, under reference and c3 (c1 reported)."""
    entries, ok = {}, []
    for outcome, label in S.OUTCOMES.items():
        y = df[outcome].to_numpy()
        zone = mask & W2.top_zone(deciles[outcome])
        a, c = float(y[zone & (x == 1)].sum()), float(y[zone & (x == 0)].sum())
        rr = W2.zone_mh(y, x, deciles[outcome], mask)
        entries[label] = {"zone_reports_with": M.show(int((zone & (x == 1)).sum())),
                          "zone_positives_with": M.show(a), "zone_positives_without": M.show(c),
                          "zone_rate_with_%": M.rate_or_hidden(a, (zone & (x == 1)).sum()),
                          "zone_rate_without_%": M.rate_or_hidden(c, (zone & (x == 0)).sum()),
                          "zone_mh_rate_ratio_ci": shown(rr, a, c)}
        if outcome in CHECK_OUTCOMES:
            ok.append(a >= 10 and c >= 10 and np.isfinite(rr[0]) and rr[0] >= ZONE_MIN and rr[1] > 1)
    return entries, bool(all(ok))


def overall(x: np.ndarray, df: pd.DataFrame) -> dict:
    out = {}
    n1, n0 = int((x == 1).sum()), int((x == 0).sum())
    for outcome, label in S.OUTCOMES.items():
        y = df[outcome].to_numpy()
        a, c = float(y[x == 1].sum()), float(y[x == 0].sum())
        out[label] = {"rate_with_%": M.rate_or_hidden(a, n1), "rate_without_%": M.rate_or_hidden(c, n0),
                      "rate_ratio_ci": shown(W.rate_ratio(a, n1, c, n0), a, c)}
    return out


def frequency_ok(x: np.ndarray, deciles: dict, mask: np.ndarray) -> bool:
    zone = mask & W2.top_zone(deciles["has_addendum"])
    return bool((x == 1).sum() >= MIN_REPORTS and (x == 0).sum() >= MIN_REPORTS
                and (zone & (x == 1)).sum() >= MIN_ZONE_REPORTS)


def check_trigger(code: str, x: np.ndarray, df: pd.DataFrame, types: pd.Series, deciles: dict) -> dict:
    all_folds = np.ones(len(df), dtype=bool)
    n1, n0 = int((x == 1).sum()), int((x == 0).sum())
    yt = ((df["has_addendum"] == 1) & types.isin(TRIGGERS[code]["targets"])).to_numpy().astype(int)
    a, c = float(yt[x == 1].sum()), float(yt[x == 0].sum())
    rr_t = W.rate_ratio(a, n1, c, n0)
    zone, zone_ok = zone_check(x, df, deciles, all_folds)
    conditions = {"1_frequency": frequency_ok(x, deciles, all_folds),
                  "2_target_type": bool(a >= 10 and c >= 10 and rr_t[0] >= RR_TARGET_MIN),
                  "3_top_of_list_reference_and_c3": zone_ok}
    return {"candidate": code, "name": TRIGGERS[code]["name"], "targets": list(TRIGGERS[code]["targets"]),
            "reports_with": M.show(n1), "reports_without": M.show(n0), "overall": overall(x, df),
            "target_type": {"rate_with_%": M.rate_or_hidden(a, n1), "rate_without_%": M.rate_or_hidden(c, n0),
                            "rate_ratio_ci": shown(rr_t, a, c)},
            "top_zone": zone, "conditions": conditions, "passes": bool(all(conditions.values()))}


def discover(props: pd.DataFrame, df: pd.DataFrame, deciles: dict, folds: np.ndarray, log=print) -> tuple[list, list]:
    disc = np.isin(folds, DISCOVERY_FOLDS)
    ranking = []
    for name in W2.PROPERTIES:
        x, rule = W2.binarise(props[name])
        zone, ok = zone_check(x, df, deciles, disc)
        ref = zone["reference"]["zone_mh_rate_ratio_ci"]
        ranking.append({"property": name, "flag": rule, "discovery_top_zone": zone, "meets_condition_on_discovery": ok,
                        "_rr": ref[0] if isinstance(ref, list) else -1.0, "_x": x})
    ranking.sort(key=lambda r: r["_rr"], reverse=True)
    chosen = [r for r in ranking if r["meets_condition_on_discovery"]][:MAX_DISCOVERED]
    log("discovery (folds 0 and 1), reference zone rate ratio: " + ", ".join(
        f"{r['property']} {r['_rr']:.2f}{' *' if r in chosen else ''}" for r in ranking))
    return ranking, chosen


def confirm(chosen: list, df: pd.DataFrame, deciles: dict, folds: np.ndarray) -> list:
    conf = np.isin(folds, CONFIRMATION_FOLDS)
    out = []
    for i, r in enumerate(chosen, start=1):
        x = r["_x"]
        zone, ok = zone_check(x, df, deciles, conf)
        conditions = {"1_frequency": frequency_ok(x, deciles, conf), "3_top_of_list_reference_and_c3": ok}
        out.append({"candidate": f"D{i}", "property": r["property"], "flag": r["flag"],
                    "reports_with": M.show(int((x == 1).sum())), "overall": overall(x, df),
                    "confirmation_top_zone": zone, "conditions": conditions,
                    "passes": bool(all(conditions.values()))})
    return out


def run(args, processed: Path, log=print) -> dict:
    t0 = time.time()
    debug = args.debug_frac is not None
    out_file = REPO_ROOT / "results" / OUT_NAME
    if not debug and out_file.exists() and not args.overwrite:
        raise FileExistsError(f"{out_file.name} exists already. Use --overwrite after checking it.")
    prov = R.provenance(REPO_ROOT, S.DATA_TAG, S.PROTOCOL_VERSION, "tools/wp8_round2_checks.py", SCRIPT_VERSION)
    if not debug:
        R.assert_full_run_allowed(prov)
    df, versions, fhash, ohash = prepare(processed, args.debug_frac, log)
    folds = df["fold"].to_numpy()
    round1 = load_tool("wp8_candidate_checks")
    key = f"{W.CANDIDATES_VERSION}_{ohash[:12]}"
    rows, vocab = round1.pass_one(df, processed, key, debug, log)
    rare = round1.pass_two(df, processed, vocab, key, debug, log)
    props = pass_three(df, processed, ohash[:12], debug, log)
    extra = dataset_columns(df, processed)
    frame = pd.concat([df[["subject_id", "main_exam_name", "comparison_category"]], extra, props], axis=1)
    props["rare_share"] = rare / rows["n_tokens"].where(rows["n_tokens"] > 0)
    prev_any = W2.previous_time(frame["subject_id"], None, frame["charttime"])
    props["days_since_previous"] = (frame["charttime"] - prev_any).dt.total_seconds() / 86400.0
    props["reports_previous_7_days"] = W2.reports_in_window(frame["subject_id"], frame["charttime"], 7.0)
    triggers = W2.trigger_flags(frame)
    types = round1.wp0_types(df, processed)
    base = load_script("11_baselines")
    try:
        b3 = base.main_run_scores(processed, df, folds, fhash, ohash, debug)
    except D.CheckFailed:
        if not debug:
            raise
        log("DEBUG: no B3 checkpoints for this subsample; random scores used for the deciles")
        rng = np.random.default_rng(S.SEED)
        b3 = {o: rng.random(len(df)) for o in S.OUTCOMES}
    deciles = {o: round1.score_deciles(b3[o], folds) for o in S.OUTCOMES}

    trigger_checks = [check_trigger(code, x, df, types, deciles) for code, x in triggers.items()]
    ranking, chosen = discover(props, df, deciles, folds, log)
    discovered = confirm(chosen, df, deciles, folds)
    for c in trigger_checks + discovered:
        zone = c.get("top_zone") or c.get("confirmation_top_zone")
        log(f"{c['candidate']} {c.get('name', c.get('property'))}: with {c['reports_with']} | zone RR ref "
            f"{zone['reference']['zone_mh_rate_ratio_ci']} c3 {zone['c3']['zone_mh_rate_ratio_ci']} | "
            f"{'PASS' if c['passes'] else 'fail'} {c['conditions']}")
    payload = {
        "round2_version": W2.ROUND2_VERSION, "wp0_types_version": round1.WP0_VERSION,
        "rule": {"min_reports_with_and_without": MIN_REPORTS, "min_zone_reports_with": MIN_ZONE_REPORTS,
                 "target_rate_ratio_min": RR_TARGET_MIN, "zone_mh_rate_ratio_min": ZONE_MIN,
                 "top_zone": "B3 out-of-fold score deciles 9 and 10, within fold",
                 "discovery_folds": "folds 0 and 1", "confirmation_folds": "folds 2, 3 and 4",
                 "max_discovered": "three", "indication_min_words": "three"},
        "triggers": trigger_checks,
        "discovery_ranking": [{k: v for k, v in r.items() if not k.startswith("_")} for r in ranking],
        "discovered": discovered,
        "passed": [c["candidate"] for c in trigger_checks + discovered if c["passes"]],
        "note": "train CV, aggregates only, cells 1-9 hidden; thresholds own choices fixed in protocol 6l-b before the counts",
    }
    settings = {**S.settings_dict(), "wp8_round2_triggers": {k: v["name"] for k, v in TRIGGERS.items()},
                "wp8_round2_properties": list(W2.PROPERTIES)}
    R.write_results(out_file, payload, prov=prov, settings=settings, data_versions=versions, fold_hash=fhash,
                    debug=debug, overwrite=args.overwrite, log=log)
    log(f"passed: {payload['passed'] or 'none'}")
    log(f"Done in {(time.time() - t0) / 60:.1f} min")
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WP8 round 2: trigger-based and data-driven candidates (protocol 6l-b).")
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
