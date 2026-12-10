#!/usr/bin/env python3
"""Public demo cases from the Indiana University chest X-ray reports (WP15, step 1: candidates for the LLM run).

Source: Indiana University chest X-ray collection (Open-i, U.S. National Library of Medicine), distributed under
CC BY-NC-ND 4.0 (check the licence on the official Open-i page before any recording; task A7). The report text is
kept unchanged: the separate fields of the source (examination, indication, comparison, findings, impression) are
joined in that order under their section names, so that the section rules of the repository find them as in MIMIC.
"XXXX" in the text is personal data removed by the source.

What it does
  1. reads indiana_reports.csv (columns uid, image, indication, comparison, findings, impression);
  2. keeps the reports that have both findings and an impression;
  3. runs the checklist gates (addenda.demo.gates) on them, to see which items could fire;
  4. draws a seeded set of candidates: first reports on which an item other than impression vs findings fires
     (they are rarer and make better demo cases), then random reports up to the number asked for;
  5. writes them as base cases (format 0.2, data mode "public") to a file OUTSIDE the repository.

No score is set here: the ranking shown in the public demo is illustrative and is added after the LLM run, once the
cases for the table are chosen. Prints counts only.

Run from the repository root with the repository environment:
  $env:PYTHONPATH = "src"
  .\\.venv\\Scripts\\python.exe scripts\\27_public_cases.py --reports <indiana_reports.csv> --out <folder>\\public_candidates.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from addenda.config import _is_inside_repo
from addenda.demo import gates as G
from addenda.demo.enrich import _cases_module

BUILDER_VERSION = "public-cases-v2"
SEED = 20261210
N_CANDIDATES = 200
PRIORITY_SHARE = 0.7          # at most this share of the candidates comes from reports with a rarer item firing
COLON = ":"                   # section labels are joined at run time (leak guard)
SECTIONS = (("EXAMINATION", "image"), ("INDICATION", "indication"), ("COMPARISON", "comparison"),
            ("FINDINGS", "findings"), ("IMPRESSION", "impression"))
RARER_ITEMS = ("left_right", "dictation", "hedging", "comparison", "recommendation", "communication")
CASE_DATE = "2026-03-02"
DATASET = "Indiana University chest X-ray collection (Open-i, NLM), CC BY-NC-ND 4.0"
EMPTY_TIMESTAMPS = {"assigned_at": None, "opened_at": None, "blind_saved_at": None, "submitted_at": None,
                    "closed_at": None}


def field(value) -> str | None:
    """A source field as written (surrounding white space removed), or None when missing or empty."""
    if value is None or (isinstance(value, float) and value != value):
        return None
    text = str(value).strip()
    return text or None


def compose(row: dict) -> str:
    """The report text: the source fields unchanged, in the usual order, each under its section name."""
    parts = [f"{name}{COLON} {field(row.get(column))}" for name, column in SECTIONS if field(row.get(column))]
    return "\n\n".join(parts)


def build_case(number: int, uid, exam: str, text: str) -> dict:
    """A base case (format 0.2) in public mode. No score yet; no label, context or outcome exists for these reports."""
    return {
        "schema_version": "0.2",
        "case_id": f"IU-{number:03d}",
        "data_mode": "public",
        "exam_type": exam,
        "exam_date": CASE_DATE,
        "report_text": text,
        "selection": {"source": "random", "note_id": f"IU-{uid}", "dataset": DATASET, "builder": BUILDER_VERSION},
        "status": "pending",
        "assigned_reviewer": None,
        "rule_flags": [],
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
    }


def choose(fired: list[frozenset], n: int, seed: int, priority_share: float = PRIORITY_SHARE) -> list[int]:
    """Indices of the candidates, seeded. Each rarer item gets an equal quota of the priority share,
    filled from the rarest item up (so a frequent item cannot crowd out a rare one); the rest is random."""
    rng = np.random.default_rng(seed)
    order = [int(i) for i in rng.permutation(len(fired))]
    budget = int(round(n * priority_share))
    quota = max(1, budget // len(RARER_ITEMS))
    by_rarity = sorted(RARER_ITEMS, key=lambda item: (sum(item in f for f in fired), item))
    picked, taken = [], set()
    for item in by_rarity:
        have = sum(item in fired[i] for i in picked)
        for i in order:
            if have >= quota or len(picked) >= budget:
                break
            if i not in taken and item in fired[i]:
                picked.append(i)
                taken.add(i)
                have += 1
    picked += [i for i in order if i not in taken][:n - len(picked)]
    return sorted(picked, key=order.index)


def run(reports: Path, out: Path, n: int = N_CANDIDATES, seed: int = SEED, echo=print) -> dict:
    if _is_inside_repo(out):
        raise SystemExit("write the candidates outside the repository")
    df = pd.read_csv(reports)
    missing = {"uid", "image", "findings", "impression"} - set(df.columns)
    if missing:
        raise SystemExit(f"{reports.name}: missing columns {sorted(missing)}")
    rows = [r for r in df.to_dict("records") if field(r.get("findings")) and field(r.get("impression"))]
    echo(f"reports: {len(df):,}; with findings and impression: {len(rows):,}")

    texts = [compose(r) for r in rows]
    exams = [field(r.get("image")) or "Chest radiograph" for r in rows]
    fired, sections_found = [], 0
    for text, exam in zip(texts, exams):
        gates = G.all_gates(text, exam)
        fired.append(frozenset(name for name, g in gates.items() if g.fires))
        spans = G.section_spans(text)
        sections_found += bool(spans.get("findings")) and bool(spans.get("impression"))
    if sections_found < 0.95 * len(rows):
        raise SystemExit(f"the section rules found findings and impression in only {sections_found:,} reports: "
                         "check the section names before going on")
    counts = {item: sum(item in f for f in fired) for item in G.ITEMS}
    echo(f"findings and impression recognised in {sections_found:,} reports; items firing: {counts}")

    idx = choose(fired, min(n, len(rows)), seed)
    cases_mod = _cases_module()
    cases = []
    for number, i in enumerate(idx, 1):
        case = build_case(number, rows[i]["uid"], exams[i], texts[i])
        cases_mod.validate_case(case)
        cases.append(case)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)
    chosen = {item: sum(item in fired[i] for i in idx) for item in G.ITEMS}
    echo(f"written: {len(cases)} candidates to {out} (seed {seed}); items firing among them: {chosen}")
    return {"eligible": len(rows), "candidates": len(cases), "items_all": counts, "items_candidates": chosen}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Public demo candidates from the Indiana University reports.")
    parser.add_argument("--reports", type=Path, required=True, help="indiana_reports.csv")
    parser.add_argument("--out", type=Path, required=True, help="output JSON, outside the repository")
    parser.add_argument("-n", type=int, default=N_CANDIDATES, help="number of candidates")
    args = parser.parse_args(argv)
    run(args.reports, args.out, args.n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
