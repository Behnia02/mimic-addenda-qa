#!/usr/bin/env python3
"""Public demo cases for the video (WP15, step 2): the chosen Indiana cases with an ILLUSTRATIVE priority.

Input: public_candidates_llm.json (scripts/27 then scripts/23, gemma4:12b, format 0.3). The cases for the table were
chosen by reading the public reports (2026-12-10); the choice is fixed in this file (TABLE_CASES, LEAD_CASES).

Why the priority is illustrative: the final model (Stacking, B3 + RadBERT) needs MIMIC context features and cannot
score these reports. The rank and score below are made up by a fixed rule, labelled "illustrative" in every case,
and must be described as such in the video. They are not a model output and not a thesis result.

Two commands, run from the repository root with the repository environment:

  build   keeps the chosen cases, sets the illustrative rank and score (lead cases at the top of the queue, the
          cases without points as random draws outside the queue capacity) and writes public_cases.json;
  finish  after llm\\pipeline\\seed_demo_reviews.py has added the simulated reviews, puts the lead cases (and any
          other case named with --pending) back to "pending", so they can be reviewed live in the video.

  $env:PYTHONPATH = "src"
  .\\.venv\\Scripts\\python.exe scripts\\28_public_demo_cases.py build --candidates <i>\\public_candidates_llm.json --out <i>\\public_cases.json
  .\\.venv\\Scripts\\python.exe scripts\\28_public_demo_cases.py finish --base <i>\\public_cases.json --seeded <i>\\public_cases_seeded.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from addenda.config import _is_inside_repo
from addenda.demo.enrich import _cases_module

BUILDER_VERSION = "public-demo-v1"
SEED = 20261211
POOL_SIZE = 3331                 # Indiana reports with findings and an impression: the illustrative ranking runs over them
CAPACITY = 0.10                  # queue = top 10 % of the illustrative ranking, as in the MIMIC demo
BASE_RATE = 0.011                # addendum share in the MIMIC cohort, only to scale the illustrative score
TOP_SCORE = 0.30
DECAY = 150.0
LAST_DAY = date(2026, 12, 9)
DAYS = 28
SCORE_MEANING = ("illustrative priority for the public demo, set by a fixed rule; not a model output "
                 "(the final model needs MIMIC context and cannot score these reports)")

# The lead cases of the video, in queue order (rank 1, 2, 3).
LEAD_CASES = ("IU-193", "IU-198", "IU-200")
# The other queue cases: at least one useful point, chosen by reading the reports (2026-12-10).
QUEUE_CASES = (
    "IU-013", "IU-025", "IU-039", "IU-059", "IU-067", "IU-081", "IU-092", "IU-093", "IU-104", "IU-144",
    "IU-159", "IU-170", "IU-172", "IU-175", "IU-179", "IU-180", "IU-181", "IU-182", "IU-184", "IU-186",
    "IU-188", "IU-190", "IU-191", "IU-192", "IU-194", "IU-196", "IU-124")
# Never in the public demo: left/right false alarms of the rule (different structures, decubitus position),
# wrong dictation questions, and the case with an item in error.
EXCLUDED = ("IU-177", "IU-195", "IU-197", "IU-199", "IU-068", "IU-087", "IU-174")
N_RANDOM = 6                     # cases without any point, drawn at random: most reports have nothing to flag
TABLE_CASES = LEAD_CASES + QUEUE_CASES


def _read(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit(f"{path.name}: expected a list of cases")
    return data


def _write(path: Path, cases: list[dict]) -> None:
    if _is_inside_repo(path):
        raise SystemExit("write the demo cases outside the repository")
    cases_mod = _cases_module()
    for case in cases:
        cases_mod.validate_case(case)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def has_points(case: dict) -> bool:
    return any(v["status"] == "points" for v in case["checklist_status"].values())


def has_error(case: dict) -> bool:
    return any(v["status"].startswith("error") for v in case["checklist_status"].values())


def illustrative_score(rank: int) -> float:
    """A fixed, decreasing rule: about 0.30 at rank 1, close to the base rate far down the list."""
    return round(TOP_SCORE * math.exp(-(rank - 1) / DECAY) + BASE_RATE / 2, 3)


def illustrative_ranks(n_queue: int, n_lead: int, n_random: int, rng) -> tuple[list[int], list[int]]:
    """Queue ranks: the lead cases 1..n_lead, the others a seeded sorted draw inside the capacity.
    Random ranks: a seeded draw outside the capacity."""
    capacity = math.floor(CAPACITY * POOL_SIZE)
    others = sorted(int(r) for r in rng.choice(np.arange(n_lead + 1, capacity + 1), n_queue - n_lead, replace=False))
    outside = sorted(int(r) for r in rng.choice(np.arange(capacity + 1, POOL_SIZE + 1), n_random, replace=False))
    return list(range(1, n_lead + 1)) + others, outside


def build(candidates: Path, out: Path, seed: int = SEED, echo=print) -> dict:
    cases = {c["case_id"]: c for c in _read(candidates)}
    missing = [cid for cid in TABLE_CASES if cid not in cases]
    if missing:
        raise SystemExit(f"cases not in {candidates.name}: {missing}")
    if set(TABLE_CASES) & set(EXCLUDED) or len(set(TABLE_CASES)) != len(TABLE_CASES):
        raise SystemExit("the case lists overlap")
    bad = [cid for cid in TABLE_CASES if has_error(cases[cid]) or cases[cid]["data_mode"] != "public"]
    if bad:
        raise SystemExit(f"cases in error or not public: {bad}")

    rng = np.random.default_rng(seed)
    pool = [cid for cid, c in cases.items()
            if cid not in TABLE_CASES and cid not in EXCLUDED and not has_points(c) and not has_error(c)]
    random_ids = sorted(str(x) for x in rng.choice(pool, N_RANDOM, replace=False))

    # The other queue cases keep a seeded order; the lead cases stay on top.
    others = [str(x) for x in rng.permutation(QUEUE_CASES)]
    queue_ids = list(LEAD_CASES) + others
    queue_ranks, random_ranks = illustrative_ranks(len(queue_ids), len(LEAD_CASES), N_RANDOM, rng)
    days = rng.integers(0, DAYS, size=len(queue_ids) + N_RANDOM)

    chosen = []
    for k, (cid, rank, source) in enumerate(
            [(c, r, "queue") for c, r in zip(queue_ids, queue_ranks)]
            + [(c, r, "random") for c, r in zip(random_ids, random_ranks)]):
        case = copy.deepcopy(cases[cid])
        case["exam_date"] = (LAST_DAY - timedelta(days=int(days[k]))).isoformat()
        case["selection"].update({
            "source": source,
            "rank_position": rank,
            "score": illustrative_score(rank),
            "top_percent": round(100.0 * rank / POOL_SIZE, 2),
            "in_queue_10pct": source == "queue",
            "illustrative": True,
            "score_meaning": SCORE_MEANING,
            "builder": BUILDER_VERSION,
            "lead_case": cid in LEAD_CASES,
        })
        chosen.append(case)
    chosen.sort(key=lambda c: c["selection"]["rank_position"])
    _write(out, chosen)

    points = {}
    for c in chosen:
        for item, v in c["checklist_status"].items():
            points[item] = points.get(item, 0) + (v["status"] == "points")
    echo(f"written: {len(chosen)} cases to {out} ({len(queue_ids)} queue, {N_RANDOM} random; seed {seed}); "
         f"lead cases at ranks 1-{len(LEAD_CASES)}: {', '.join(LEAD_CASES)}")
    echo(f"cases with a point per item: {points}")
    return {"cases": len(chosen), "queue": len(queue_ids), "random": N_RANDOM, "points": points}


def finish(base: Path, seeded: Path, pending=LEAD_CASES, echo=print) -> dict:
    """Put the named cases back to their state before the simulated reviews (pending, nothing recorded)."""
    before = {c["case_id"]: c for c in _read(base)}
    after = _read(seeded)
    ids = {c["case_id"] for c in after}
    unknown = [cid for cid in pending if cid not in ids or cid not in before]
    if unknown:
        raise SystemExit(f"cases not found: {unknown}")
    restored = 0
    for i, case in enumerate(after):
        if case["case_id"] in pending:
            restored += case["status"] != "pending"
            fresh = copy.deepcopy(before[case["case_id"]])
            fresh["exam_date"] = case["exam_date"]          # keep the dates the seed script may have moved
            after[i] = fresh
    _write(seeded, after)
    status = {}
    for c in after:
        status[c["status"]] = status.get(c["status"], 0) + 1
    echo(f"pending again: {', '.join(pending)} ({restored} had a simulated review); by status: {status}")
    return {"restored": restored, "status": status}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Public demo cases with an illustrative priority (WP15).")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="choose the cases and set the illustrative priority")
    b.add_argument("--candidates", type=Path, required=True, help="public_candidates_llm.json")
    b.add_argument("--out", type=Path, required=True, help="public_cases.json, outside the repository")
    f = sub.add_parser("finish", help="after the simulated reviews: lead cases back to pending")
    f.add_argument("--base", type=Path, required=True, help="public_cases.json (written by build)")
    f.add_argument("--seeded", type=Path, required=True, help="public_cases_seeded.json (changed in place)")
    f.add_argument("--pending", nargs="*", default=list(LEAD_CASES), help="cases to keep pending")
    args = parser.parse_args(argv)
    if args.command == "build":
        build(args.candidates, args.out)
    else:
        finish(args.base, args.seeded, tuple(args.pending))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
