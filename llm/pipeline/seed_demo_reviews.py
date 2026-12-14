#!/usr/bin/env python3
"""Add simulated reviews to the MIMIC demo cases, so that the dashboard, the findings tracker and the
patient-group tables are not empty in the demo (B8; disclosure of simulated figures: B11).

What it does
  1. reads the demo cases written by build_mimic_cases.py (or enriched by scripts/23_llm_enrich.py);
  2. picks pending queue and random-share cases with a fixed seed, using only selection.source, never
     ground_truth, score or rank, so the simulated findings say nothing about the model;
  3. moves each picked case through the real workflow functions (core/workflow.py) to a target status,
     with simulated times after its exam date; the app's reset (_shift_seed_dates) later moves every
     date and time together, so the latest event becomes yesterday and the gaps stay the same;
  4. writes a NEW file next to the input (default <input>_seeded.json); the input is never changed.

Everything it adds is simulated: reviewer names come from core/demo_config.py, all texts are generic
placeholders and contain no report text. Say so in the recording and in the thesis (B11).

Privacy: the input holds MIMIC text. The output is written only outside the repository, and the script
prints counts of simulated actions only, never text, identifiers or scores of single reports.

Run with the llm environment, from the llm/ folder:
  python pipeline/seed_demo_reviews.py --in "$DEMO_SEED_FILE"
Then point DEMO_SEED_FILE at the new file and press "Reset demo data" in the profile menu.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

LLM_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = LLM_DIR.parent
sys.path.insert(0, str(LLM_DIR))

from core import cases as store  # noqa: E402
from core import workflow as wf  # noqa: E402
from core.demo_config import REVIEWERS  # noqa: E402

SEED = 20261208
# target status -> (queue cases, random-share cases). Large enough that the dashboard shows numbers, not
# "too few" (a rate needs at least 10 cases): 14 closed cases and 10 completed random-share reviews.
PLAN = {
    "assigned": (2, 1),     # the two queue cases are overdue (assigned more than OVERDUE_DAYS ago)
    "in_review": (2, 0),
    "revealed": (1, 1),
    "done": (11, 6),
    "forwarded": (4, 2),
    "closed": (12, 2),
}
OVERDUE_DAYS = 7
DEMO_SPAN_DAYS = 12          # simulated "today" = latest exam date + this many days
LANE_OWNERS = {  # as on screens 1 and 4
    "report_discrepancy": "Original reader",
    "pending_images": "Image import team, then the original reader",
    "clinical_history_missing": "Original reader with the referring physician",
    "follow_up": "Follow-up tracking (owner open)",
    "communication": "Original reader",
    "planned_correlation": "Existing correlation step",
}
LANE_WEIGHTS = {"report_discrepancy": 4, "pending_images": 2, "clinical_history_missing": 1,
                "follow_up": 2, "communication": 1, "planned_correlation": 1}
WHAT_WHERE = {  # generic placeholders, no report text
    "report_discrepancy": "Simulated: wording in the impression does not match the findings",
    "pending_images": "Simulated: comparison with the prior study still to be done",
    "clinical_history_missing": "Simulated: clinical question unclear without the history",
    "follow_up": "Simulated: recommended follow-up imaging to be tracked",
    "communication": "Simulated: communication of an important finding not documented",
    "planned_correlation": "Simulated: pathology correlation announced after biopsy",
}
BLIND_NOTE = "Simulated: possible issue noted in the blind review"


class Clock:
    """Replaces workflow._now, so every recorded time is the simulated time, not the real one."""

    def __init__(self) -> None:
        self.t = datetime.now(timezone.utc)

    def now(self) -> str:
        return self.t.isoformat(timespec="seconds")


CLOCK = Clock()


def outside_repo(path: Path, repo: Path = REPO_ROOT) -> bool:
    try:
        path.resolve().relative_to(repo.resolve())
        return False
    except ValueError:
        return True


def _exam_start(case: dict) -> datetime:
    return datetime.fromisoformat(case["exam_date"]).replace(hour=9, tzinfo=timezone.utc)


def _pick(rng: random.Random, weights: dict) -> str:
    keys = [k for k in weights if k in store.LANES or k in store.BLIND_OPTIONS]
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


def _findings(rng: random.Random, option: str) -> list[dict]:
    out = []
    for n in range(1 if rng.random() < 0.7 else 2):
        lane = "report_discrepancy" if (n == 0 and option == "possibly_significant") else _pick(rng, LANE_WEIGHTS)
        significance = None
        if lane == "report_discrepancy":
            significance = "possibly_significant" if option == "possibly_significant" else rng.choice(["minor", "possibly_significant"])
        urgent = significance == "possibly_significant" and rng.random() < 0.7
        out.append(wf.new_finding(WHAT_WHERE[lane], lane, significance, urgent, rng.random() < 0.15))
    return out


def _resolve(case: dict, finding: dict, rng: random.Random) -> None:
    """As on screen 4: the addendum question for three finding types, a decision from the list for the others."""
    lane = finding["lane"]
    owner = LANE_OWNERS[lane]
    if finding["urgent"] and not finding.get("contact"):
        wf.document_urgent_contact(case, finding["finding_id"], rng.choice(sorted(store.CONTACT_METHODS)), owner)
    if lane not in store.ADDENDUM_LANES:
        wf.resolve_finding(case, finding["finding_id"], rng.choice(store.OWNER_DECISIONS[lane]), owner)
        return
    if rng.random() < 0.8:
        main = rng.choice([c for c in store.ADDENDUM_CATEGORIES if c != "Other"])
        review = wf.owner_review(True, catalogue={"main_reason": main, "announced": rng.random() < 0.2,
                                                  "changes_management": rng.choice(sorted(store.YES_NO_UNSURE))})
        decision = store.ADDENDUM_WRITTEN
    else:
        reason = rng.choice([r for r in store.NO_ADDENDUM_REASONS if r != "other"])
        review = wf.owner_review(False, no_reason=reason)
        decision = store.NO_ADDENDUM
    wf.resolve_finding(case, finding["finding_id"], decision, owner, review=review)


def simulate(case: dict, target: str, rng: random.Random, today: datetime, overdue: bool) -> None:
    """Move one pending case to the target status through the workflow, with simulated times."""
    reviewer = rng.choice(REVIEWERS)
    hours = lambda a, b: timedelta(hours=rng.uniform(a, b))
    minutes = lambda a, b: timedelta(minutes=rng.uniform(a, b))

    if target == "assigned":
        CLOCK.t = today - (timedelta(days=rng.uniform(OVERDUE_DAYS + 1, OVERDUE_DAYS + 4)) if overdue
                           else hours(26, 48))
    elif target in {"in_review", "revealed"}:
        CLOCK.t = today - timedelta(days=rng.uniform(2, 4))
    else:
        CLOCK.t = _exam_start(case) + timedelta(days=rng.uniform(0.5, 3))
    wf.assign_case(case, reviewer)
    if target == "assigned":
        return

    CLOCK.t += hours(1, 20)
    wf.open_case(case, reviewer)
    if target == "in_review":
        return

    has_findings = target in {"forwarded", "closed"}
    weights = ({"minor_discrepancy": 35, "possibly_significant": 25, "information_missing": 15, "no_concern": 25}
               if has_findings else {"no_concern": 80, "minor_discrepancy": 20})
    option = _pick(rng, weights)
    CLOCK.t += minutes(3, 12)
    wf.save_blind_verdict(case, reviewer, option, None if option == "no_concern" else BLIND_NOTE)
    if target == "revealed":
        return

    CLOCK.t += minutes(1, 4)
    for point in case["checklist"]:
        wf.react_to_checklist(case, reviewer, point["item_id"], rng.choice(["confirm", "dismiss"]))
    if rng.random() < 0.9:
        wf.answer_clinical_check(case, reviewer, "checked")
    else:
        wf.answer_clinical_check(case, reviewer, "comment", "Simulated: images not reviewed in the demo")
    findings = _findings(rng, option) if has_findings else []
    changed = (option == "no_concern") == has_findings     # findings after "no concern", or none after a concern
    reason = {"prompted_by": rng.choice(sorted(store.CHANGE_PROMPTS)), "text": None} if changed else None
    wf.submit_review(case, reviewer, findings, changed, reason)
    for f in case["findings"]:      # B3: urgent findings are communicated the same day
        if f["urgent"]:
            CLOCK.t += hours(0.5, 4)
            wf.document_urgent_contact(case, f["finding_id"], rng.choice(sorted(store.CONTACT_METHODS)),
                                       LANE_OWNERS[f["lane"]])
    if target == "done":
        return

    to_resolve = case["findings"] if target == "closed" else (case["findings"][:1] if len(case["findings"]) > 1
                                                              and rng.random() < 0.5 else [])
    for f in to_resolve:
        CLOCK.t += timedelta(days=rng.uniform(0.3, 2))
        _resolve(case, f, rng)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Add simulated reviews to the demo cases (outside the repository).")
    parser.add_argument("--in", dest="inp", type=Path, required=True, help="demo cases from build_mimic_cases.py")
    parser.add_argument("--out", type=Path, default=None, help="default: <input>_seeded.json next to the input")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    out = args.out or args.inp.with_name(args.inp.stem + "_seeded.json")
    if not outside_repo(out):
        raise SystemExit("The output holds MIMIC text: write it outside the repository.")
    if out.resolve() == args.inp.resolve():
        raise SystemExit("Write to a new file; the input is never changed.")

    cases = json.loads(args.inp.read_text(encoding="utf-8"))
    if any(c.get("schema_version") == store.SCHEMA_VERSION for c in cases):
        print("note: input is format 0.2 (before the LLM step); for the final demo run build -> enrich -> seed")
    rng = random.Random(args.seed)
    latest_exam = max(datetime.fromisoformat(c["exam_date"]) for c in cases).replace(tzinfo=timezone.utc)
    today = latest_exam.replace(hour=18) + timedelta(days=DEMO_SPAN_DAYS)

    pools = {}
    for route in ("queue", "random"):
        pools[route] = [i for i, c in enumerate(cases) if c["selection"].get("source") == route and c["status"] == "pending"]
        rng.shuffle(pools[route])
    need = {route: sum(p[j] for p in PLAN.values()) for j, route in enumerate(("queue", "random"))}
    for route, n in need.items():
        if len(pools[route]) < n:
            raise SystemExit(f"not enough pending {route} cases for the plan")

    original_now = wf._now
    wf._now = CLOCK.now          # every time the workflow records is the simulated time
    try:
        done = Counter()
        for target, per_route in PLAN.items():
            for route, n in zip(("queue", "random"), per_route):
                for _ in range(n):
                    case = cases[pools[route].pop()]
                    simulate(case, target, rng, today, overdue=(target == "assigned" and route == "queue"))
                    case["simulated_review"] = True   # the app header then says "simulated reviews" (B11)
                    done[(target, route)] += 1
    finally:
        wf._now = original_now   # never leave the simulated clock in the workflow (tests, other callers)

    for c in cases:
        store.validate_case(c)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)

    findings = [f for c in cases for f in c["findings"]]
    print(f"simulated reviews: {sum(need.values())} cases ({need['queue']} queue, {need['random']} random)")
    print("by status: " + ", ".join(f"{t} {sum(done[(t, r)] for r in ('queue', 'random'))}" for t in PLAN))
    print(f"findings: {len(findings)} ({sum(f['owner_status'] == 'resolved' for f in findings)} resolved, "
          f"{sum(bool(f['urgent']) for f in findings)} urgent)")
    completed_random = sum(bool(c.get("simulated_review")) and c["status"] in {"done", "forwarded", "closed"}
                           and c["selection"].get("source") == "random" for c in cases)
    decided_addendum = sum(f["owner_status"] == "resolved" and f["lane"] in store.ADDENDUM_LANES for f in findings)
    print(f"completed random-share reviews: {completed_random}; decided findings that could need an addendum: "
          f"{decided_addendum} (the dashboard shows a rate from 10 on)")
    print(f"written to {out}; nothing about single reports was printed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

