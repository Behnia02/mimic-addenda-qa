#!/usr/bin/env python3
"""Build the MIMIC demo cases for the QA app (D3: the MIMIC queue), in the case format of llm/docs/case_format.md.

What it does
  1. reads the test scores of the final models (scripts/22), the same files scripts/21 evaluates;
  2. ranks every test report by the score of the selected model (Stacking, B3 + RadBERT, reference outcome) and turns
     the score into a risk with the isotonic calibration of scripts/21 (fitted on the train out-of-fold scores);
  3. selects the demo cases WITHOUT looking at any label, among reports with a known exam name that are not very
     short: a seeded sample of the 10 % queue, stratified by position (top 1 %, 1-5 %, 5-10 %), and a seeded sample
     of the reports outside it (the random share of the review budget); at most MAX_PER_EXAM reports of one exam
     name per group, so that a few frequent exams (e.g. post-biopsy mammograms) do not fill the demo;
  4. for the selected reports only, reads the cleaned text (rule R1, addendum text removed), exam, care setting,
     age group, sex, text flags, labels and the addendum type, and counts RadBERT tokens for the truncation flag;
  5. writes one JSON list of cases, checked with core/cases.validate_case, to a folder OUTSIDE the repository
     (default <processed>/demo/mimic_cases.json).

Privacy: the output holds MIMIC text. It is written only under the processed folder, never inside the repository,
and the script prints counts only, never text, identifiers or scores of single reports.

Run with the modelling environment (it needs pandas, pyarrow, transformers and the addenda package), from the
repository root:
  & $HOME\\venvs\\encoder\\Scripts\\python.exe llm/pipeline/build_mimic_cases.py
The app itself runs with the llm venv and only reads the JSON (see llm/README.md).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

BUILDER_VERSION = "0.3.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
LLM_DIR = Path(__file__).resolve().parents[1]

FINAL_MODEL = "Stacking"            # name in scripts/20 CANDIDATES: B3 + RadBERT, final key 7f1a0f767292
ENCODER = "RadBERT"
TEXT_BASELINE = "B3"
MODEL_KEYS = {"stacking": "7f1a0f767292", "b3": "308acb8807b1", "encoder": "abf19e48ca06"}
OUTCOMES = ("reference", "c1", "c3")
CAPACITY = 0.10
SEED = 20261021
STRATA = ((0.0, 1.0, 30), (1.0, 5.0, 30), (5.0, 10.0, 20))  # (from %, to %, cases) inside the 10 % queue
N_RANDOM = 20                                                 # 80 queue + 20 random = 100 cases (80/20 split)
MAX_PER_EXAM = 3                                              # per exam name and group, so one exam cannot fill it
DEMO_START = date(2026, 3, 2)       # demo exam dates; the app moves them so the latest is yesterday
DEMO_DAYS = 5

# Text flags of text_features_R1 -> rule_flags of the app (names of llm/docs/case_format.md where they exist)
FLAG_NAMES = {
    "marker_announced": "addendum_announced",
    "marker_comparison_pending": "comparison_pending",
    "marker_prior_retrieval": "prior_retrieval",
    "marker_birads0": "birads_0",
    "lang_recommendation": "recommendation",
    "lang_hedging": "hedging",
    "lang_clinical_correlation": "clinical_correlation",
    "lang_communication": "communication",
    "lang_technical_limitation": "technical_limitation",
    "lang_preliminary_read": "preliminary_read",
}
EMPTY_TIMESTAMPS = {"assigned_at": None, "opened_at": None, "blind_saved_at": None, "submitted_at": None,
                    "closed_at": None}


# ---------------------------------------------------------------------------------------------- pure functions
# (no pandas, no data: tested in llm/tests/test_build_mimic_cases.py)

def rank_positions(score) -> np.ndarray:
    """Rank 1 = highest score; ties keep the file order (stable), as a fixed rule."""
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="mergesort")
    rank = np.empty(len(score), dtype=np.int64)
    rank[order] = np.arange(1, len(score) + 1)
    return rank


def top_percent(rank, n: int) -> np.ndarray:
    """Position as a share of the set: 0.5 means the report is in the top 0.5 % of all reports."""
    return np.round(100.0 * np.asarray(rank, dtype=np.float64) / n, 2)


def _draw(pool, count: int, rng, exams=None, cap: int = 0) -> list:
    """count indices from pool in a seeded random order, at most ``cap`` per exam name (cap 0 = no limit)."""
    chosen, used = [], {}
    for i in rng.permutation(pool):
        if exams is not None and cap:
            e = exams[i]
            if used.get(e, 0) >= cap:
                continue
            used[e] = used.get(e, 0) + 1
        chosen.append(int(i))
        if len(chosen) == count:
            return chosen
    raise ValueError("more cases requested than reports available in a group")


def select_cases(rank, strata=STRATA, n_random: int = N_RANDOM, eligible=None, capacity: float = CAPACITY,
                 seed: int = SEED, exams=None, max_per_exam: int = 0) -> list:
    """Indices and sources of the demo cases. Uses ranks, the eligibility mask and exam names only, never a label.
    Queue cases: a seeded sample per stratum of position (top 1 %, 1-5 %, 5-10 % of all reports). Random cases: a
    seeded sample of the eligible reports outside the capacity. At most ``max_per_exam`` of one exam name per group.
    Case order follows the queue order."""
    rank = np.asarray(rank)
    n = len(rank)
    ok = np.ones(n, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    pct = 100.0 * rank / n
    rng = np.random.default_rng(seed)
    picked = []
    for low, high, count in strata:
        pool = np.flatnonzero(ok & (pct > low) & (pct <= high))
        picked += [(i, "queue") for i in _draw(pool, count, rng, exams, max_per_exam)]
    outside = np.flatnonzero(ok & (rank > math.floor(capacity * n)))
    picked += [(i, "random") for i in _draw(outside, n_random, rng, exams, max_per_exam)]
    return sorted(picked, key=lambda p: rank[p[0]])


def missing(value) -> bool:
    """None, NaN or a pandas missing value."""
    if value is None:
        return True
    try:
        return bool(value != value)                    # NaN and pd.NA-like values are not equal to themselves
    except (TypeError, ValueError):
        return False


def flag(value) -> bool:
    """A 0/1 or boolean flag; missing counts as not set."""
    return False if missing(value) else bool(value)


def text_or_none(value):
    return None if missing(value) else str(value)


def list_of_text(value) -> list:
    """A list-like or separated text field as a list of strings."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(v) for v in value if not missing(v)]
    if missing(value):
        return []
    return [part.strip() for part in str(value).replace("|", ";").split(";") if part.strip()]


def number_or_none(value, digits=None):
    if missing(value):
        return None
    return int(value) if digits is None else round(float(value), digits)


def rule_flags(row: dict) -> list:
    """Names of the text flags that are set for one report."""
    return [name for column, name in FLAG_NAMES.items() if flag(row.get(column))]


def care_setting(row: dict) -> str:
    if flag(row.get("exam_in_ed")):
        return "Emergency department"
    if flag(row.get("exam_during_stay")):
        return "Inpatient"
    if flag(row.get("has_hadm_id")):
        return "Linked to a hospital stay"
    return "No linked stay"


def demo_dates(n: int, seed: int = SEED) -> list:
    """Seeded demo exam dates over DEMO_DAYS days (MIMIC dates are shifted per patient and are not shown)."""
    rng = np.random.default_rng(seed + 1)
    return [(DEMO_START + timedelta(days=int(d))).isoformat() for d in rng.integers(0, DEMO_DAYS, size=n)]


def build_case(number: int, info: dict) -> dict:
    """One case in the format of case_format.md (schema 0.2) plus the hidden blocks selection extras, ground_truth
    and context. ``info`` holds plain Python values for one report."""
    return {
        "schema_version": "0.2",
        "case_id": f"MIMIC-{number:03d}",
        "data_mode": "mimic",
        "exam_type": info["exam_type"],
        "exam_date": info["exam_date"],
        "report_text": info["report_text"],
        "selection": {
            "source": info["source"],
            "rank_position": info["rank_position"],
            "score": info["risk"],
            "top_percent": info["top_percent"],
            "risk_vs_average": info["risk_vs_average"],
            "in_queue_10pct": info["in_queue"],
            "risk_c1": info["risk_c1"],
            "risk_c3": info["risk_c3"],
            "b3_top_percent": info["b3_top_percent"],
            "encoder_top_percent": info["encoder_top_percent"],
            "truncated": info["truncated"],
            "note_id": info["note_id"],
            "model_keys": dict(MODEL_KEYS),
            "score_meaning": "calibrated risk of a later addendum (reference outcome); not a risk of error",
        },
        "status": "pending",
        "assigned_reviewer": None,
        "rule_flags": info["rule_flags"],
        "checklist": [],
        "u1": None,
        "blind_verdict": None,
        "findings": [],
        "final_outcome": None,
        "outcome_changed": None,
        "change_reason": None,
        "clinical_check": None,
        "timestamps": dict(EMPTY_TIMESTAMPS),
        "history": [],
        "ground_truth": {
            "addendum": info["y"][0],
            "unplanned_addendum": info["y"][1],
            "unannounced_unplanned_addendum": info["y"][2],
            "addendum_type": info["addendum_type"],
            "n_addenda": info.get("n_addenda"),
            "pathology_correlation": info.get("pathology_correlation"),
        },
        "context": {
            "modality": info["modality"],
            "exam_code": info.get("exam_code"),
            "exams_in_report": info.get("exams_in_report", []),
            "interventional": info.get("interventional"),
            "care_setting": info["care_setting"],
            "age_group": info["age_group"],
            "sex": info["sex"],
            "period": info.get("period"),
            "approx_exam_year": info["approx_exam_year"],
            "signed_weekday": info.get("signed_weekday"),
            "signed_hour": info.get("signed_hour"),
            "time_block": info.get("time_block"),
            "n_prior_reports": info.get("n_prior_reports"),
            "n_words": info["n_words"],
            "comparison_category": info.get("comparison_category"),
            "impression_missing": info.get("impression_missing"),
            "n_core_sections": info.get("n_core_sections"),
            "dates_note": "exam_date is a demo date; MIMIC shifts dates per patient. Weekday and hour are real.",
        },
    }


def outside_repo(path: Path, repo: Path = REPO_ROOT) -> bool:
    try:
        path.resolve().relative_to(repo.resolve())
        return False
    except ValueError:
        return True


# ---------------------------------------------------------------------------------------------- data steps

def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_rows(path: Path, columns: list, ids: list):
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["note_id"] + columns, filters=[("note_id", "in", ids)]).to_pandas()
    table["note_id"] = table["note_id"].astype(str)
    if not table["note_id"].is_unique or set(table["note_id"]) != set(ids):
        raise SystemExit(f"{path.name}: the selected reports are not all present exactly once")
    return table.set_index("note_id")


def token_counts(texts: list) -> list:
    """RadBERT tokens per text, counted as the encoder counts them (no special tokens, no truncation)."""
    from transformers import AutoTokenizer

    diag = load_module("encoder_diagnostics", REPO_ROOT / "tools" / "encoder_diagnostics.py")
    _, ft = diag.load_tools()
    ft.apply_options(base_model="radbert")
    tok = AutoTokenizer.from_pretrained(ft.MODEL_NAME, revision=ft.MODEL_REVISION)
    tok.model_max_length = 10**9
    ids = tok(texts, add_special_tokens=False, truncation=False)["input_ids"]
    return [len(x) for x in ids], ft.MAX_LENGTH - 2


def addendum_types(processed: Path, positives: set) -> dict:
    """Primary WP0 type of each selected report with an addendum, as scripts/21 attaches it; {} if not available."""
    if not positives:
        return {}
    try:
        wp0 = load_module("wp0_addendum_types", REPO_ROOT / "tools" / "wp0_addendum_types.py")
        typed = wp0.load_types(processed, positives, refresh=False, debug=True, log=lambda *a, **k: None)
        return dict(zip(typed["note_id"].astype(str), typed["primary_type"]))
    except Exception as error:                                       # the demo can run without types
        print(f"note: addendum types not attached ({type(error).__name__})")
        return {}


def run(processed: Path, out: Path, n_random: int, seed: int, max_per_exam: int = MAX_PER_EXAM) -> list:
    from addenda.models import validation_analyses as A

    sys.path.insert(0, str(LLM_DIR))
    from core import cases as store

    if not outside_repo(out):
        raise SystemExit("The output holds MIMIC text: write it outside the repository (e.g. <processed>/demo/).")

    v21 = load_module("validation_analyses_script", REPO_ROOT / "scripts" / "21_validation_analyses.py")
    scores, ids = v21.evaluation_scores(processed, "test")
    ids = np.asarray(ids).astype(str)
    n = len(ids)
    print(f"test scores read: {n:,} reports, models {', '.join(scores)}")

    rank = rank_positions(scores[FINAL_MODEL][:, 0])
    b3_top = top_percent(rank_positions(scores[TEXT_BASELINE][:, 0]), n)
    enc_top = top_percent(rank_positions(scores[ENCODER][:, 0]), n)

    print("fitting the calibration on the train out-of-fold scores (as scripts/21; a few minutes) ...")
    cohort, train_scores, n_folds = v21.train_oof(processed)
    cal_score, cal_y = v21.pooled(train_scores[FINAL_MODEL], cohort, range(n_folds))
    risk = np.column_stack([A.fit_isotonic(cal_score[:, j], cal_y[:, j]).predict(scores[FINAL_MODEL][:, j])
                            for j in range(len(OUTCOMES))])

    import pyarrow.parquet as pq

    flags_all = pq.read_table(processed / "dataset.parquet",
                              columns=["note_id", "main_exam_unknown", "short_report", "main_exam_name"]).to_pandas()
    flags_all["note_id"] = flags_all["note_id"].astype(str)
    flags_all = flags_all.set_index("note_id").reindex(ids)
    unknown = flags_all["main_exam_unknown"].map(flag).to_numpy(dtype=bool)
    short = flags_all["short_report"].map(flag).to_numpy(dtype=bool)
    eligible = ~(unknown | short)
    print(f"eligible for the demo: {eligible.mean():.1%} of test reports (known exam name, not very short)")
    exams = flags_all["main_exam_name"].astype(str).to_numpy()
    picked = select_cases(rank, STRATA, n_random, eligible, CAPACITY, seed, exams, max_per_exam)
    sel_ids = [ids[i] for i, _ in picked]
    print(f"selected {sum(c for _, _, c in STRATA)} queue cases (top 1 / 1-5 / 5-10 %: "
          f"{' / '.join(str(c) for _, _, c in STRATA)}) and {n_random} random cases, at most {max_per_exam} per exam "
          f"name and group (seed {seed}, no labels used)")
    average = float(cal_y[:, 0].mean())

    labels = v21.labelled_frame(processed, "test").assign(note_id=lambda d: d["note_id"].astype(str))
    labels = labels.set_index("note_id").loc[sel_ids, list(v21.OUTCOME_COLUMNS.values())]
    ds = read_rows(processed / "dataset.parquet",
                   ["main_exam_name", "main_exam_code", "exam_names_all", "modality_group", "interventional",
                    "anchor_year_group", "approx_exam_year", "exam_weekday", "exam_hour", "exam_in_ed",
                    "exam_during_stay", "has_hadm_id", "n_addenda", "addendum_pathology_correlation"], sel_ids)
    clean = read_rows(processed / "text_clean.parquet", ["text_clean", "text_n_words_clean", "cleaning_rule"], sel_ids)
    if set(clean["cleaning_rule"].astype(str)) != {"R1"}:
        raise SystemExit("text_clean.parquet is not the R1 text")
    feats = read_rows(processed / "text_features_R1.parquet",
                      list(FLAG_NAMES) + ["comparison_category", "impression_missing", "n_core_sections"], sel_ids)
    timing = read_rows(processed / "time_features.parquet", ["time_block", "n_prior_reports"], sel_ids)
    groups = read_rows(processed / "fairness_groups.parquet", ["age_group", "gender"], sel_ids)

    texts = [str(clean.at[i, "text_clean"]) for i in sel_ids]
    counts, limit = token_counts(texts)
    positives = {i for i in sel_ids if int(labels.at[i, v21.OUTCOME_COLUMNS["reference"]]) == 1}
    types = addendum_types(processed, positives)
    dates = demo_dates(len(picked), seed)

    cases = []
    for number, ((index, source), note_id, text, tokens, exam_date) in enumerate(
            zip(picked, sel_ids, texts, counts, dates), start=1):
        d, f, g, t = ds.loc[note_id], feats.loc[note_id], groups.loc[note_id], timing.loc[note_id]
        info = {
            "source": source, "note_id": note_id, "exam_type": text_or_none(d["main_exam_name"]) or "Unknown exam",
            "exam_date": exam_date,
            "report_text": text, "rank_position": int(rank[index]), "top_percent": float(top_percent(rank[index], n)),
            "in_queue": bool(rank[index] <= math.floor(CAPACITY * n)),
            "risk": round(float(risk[index, 0]), 4), "risk_c1": round(float(risk[index, 1]), 4),
            "risk_c3": round(float(risk[index, 2]), 4),
            "b3_top_percent": float(b3_top[index]), "encoder_top_percent": float(enc_top[index]),
            "truncated": bool(tokens > limit),
            "rule_flags": rule_flags(f.to_dict()),
            "y": [bool(int(labels.at[note_id, c])) for c in v21.OUTCOME_COLUMNS.values()],
            "addendum_type": types.get(note_id),
            "modality": text_or_none(d["modality_group"]), "care_setting": care_setting(d.to_dict()),
            "age_group": text_or_none(g["age_group"]), "sex": text_or_none(g["gender"]),
            "approx_exam_year": None if missing(d["approx_exam_year"]) else int(d["approx_exam_year"]),
            "n_words": int(clean.at[note_id, "text_n_words_clean"]),
            "risk_vs_average": round(float(risk[index, 0]) / average, 1),
            "exam_code": text_or_none(d["main_exam_code"]), "exams_in_report": list_of_text(d["exam_names_all"]),
            "interventional": flag(d["interventional"]), "period": text_or_none(d["anchor_year_group"]),
            "signed_weekday": text_or_none(d["exam_weekday"]), "signed_hour": number_or_none(d["exam_hour"]),
            "time_block": text_or_none(t["time_block"]), "n_prior_reports": number_or_none(t["n_prior_reports"]),
            "comparison_category": text_or_none(f["comparison_category"]),
            "impression_missing": flag(f["impression_missing"]),
            "n_core_sections": number_or_none(f["n_core_sections"]),
            "n_addenda": number_or_none(d["n_addenda"]), "pathology_correlation": flag(d["addendum_pathology_correlation"]),
        }
        case = build_case(number, info)
        store.validate_case(case)
        cases.append(case)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)
    print(f"{len(cases)} cases written to {out} (builder {BUILDER_VERSION}); "
          f"{sum(c['selection']['truncated'] for c in cases)} truncated; nothing about single reports was printed")
    return cases


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the MIMIC demo cases (outside the repository).")
    parser.add_argument("--n-random", type=int, default=N_RANDOM,
                        help="cases sampled from the reports outside the queue (queue cases: see STRATA)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-per-exam", type=int, default=MAX_PER_EXAM,
                        help="at most this many reports of one exam name per group (0 = no limit)")
    parser.add_argument("--out", type=Path, default=None, help="default: <processed>/demo/mimic_cases.json")
    args = parser.parse_args(argv)
    from addenda.config import load_config

    processed = Path(load_config().processed)
    out = args.out or processed / "demo" / "mimic_cases.json"
    run(processed, out, args.n_random, args.seed, args.max_per_exam)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
