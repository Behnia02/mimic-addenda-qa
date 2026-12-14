#!/usr/bin/env python3
"""Score the blind reading of the model choice (WP7, plan O12). Prints counts and shares only, never text.

Inputs
  - the two enriched case files of the choice set (format 0.3), as given to 25_llm_compare_view.py --blind;
  - the side key written by that run (<page>_key.json), opened only now;
  - the reading of the first reader, and optionally of the second reader: one line per question shown,
    "case;question;answer", for example "CHO-004;X2;S", where the answer is S (a sensible question for a
    reviewer), N (not sensible) or ? (cannot judge). The question numbers are those on the blind page.

Criteria (fixed before the run, decision log):
  1. primary: share of shown questions judged S, per model, with ? left out (and the count of ? reported);
  2. secondary: share of verified quotes (kept / kept + dropped), share of LLM items with status error,
     questions per report; seconds per report come from the two run summaries;
  3. a difference of 5 percentage points or less on the primary criterion is a tie, decided by speed.
Agreement of the two readers on the shared questions: Cohen's kappa on S / N (pairs with a ? left out).

Run from the repository root with the repository environment:
  .\\.venv\\Scripts\\python.exe scripts\\26_llm_blind_score.py <file A> <file B> --key <key.json>
      --reading <reader1.txt> [--second <reader2.txt>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ITEMS = ("left_right", "dictation", "impression_findings", "hedging", "comparison", "recommendation",
         "communication")                       # the order of the blind page (25_llm_compare_view.py)
RULE_ITEMS = ("left_right", "comparison")
ANSWERS = ("S", "N", "?")


def load_cases(path: Path) -> dict[str, dict]:
    return {c["case_id"]: c for c in json.loads(Path(path).read_text(encoding="utf-8"))}


def shown_questions(case: dict, side: str) -> list[tuple[str, str]]:
    """(label, item) of every question of one side, in the order of the blind page (rule items left out)."""
    pts = [p for item in ITEMS if item not in RULE_ITEMS for p in case["checklist"] if p["item"] == item]
    return [(f"{side}{n}", p["item"]) for n, p in enumerate(pts, 1)]


def read_answers(path: Path) -> dict[tuple[str, str], str]:
    out = {}
    for k, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = [x.strip() for x in line.split(";")]
        if len(parts) < 3 or parts[2].upper() not in ANSWERS:
            raise SystemExit(f"{Path(path).name} line {k}: expected 'case;question;S|N|?'")
        out[(parts[0], parts[1].upper())] = parts[2].upper()
    return out


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Cohen's kappa for two raters on S / N."""
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a == "S" for a, _ in pairs) / n
    pb = sum(b == "S" for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def automatic(cases: dict[str, dict]) -> dict:
    kept = sum(1 for c in cases.values() for p in c["checklist"] if p["source"] == "llm")
    dropped = sum(len(c["checklist_dropped"]) for c in cases.values())
    fired = errors = 0
    for c in cases.values():
        for item, st in c["checklist_status"].items():
            if item in RULE_ITEMS or st["status"] == "not_applicable":
                continue
            fired += 1
            errors += st["status"] == "error"
    return {"verified_quotes": round(kept / (kept + dropped), 3) if kept + dropped else None,
            "items_in_error": round(errors / fired, 3) if fired else None,
            "questions_per_report": round(kept / len(cases), 2)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Score the blind reading of the model choice (counts only).")
    parser.add_argument("file_a", type=Path)
    parser.add_argument("file_b", type=Path)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--reading", type=Path, required=True)
    parser.add_argument("--second", type=Path, default=None)
    args = parser.parse_args(argv)

    a, b = load_cases(args.file_a), load_cases(args.file_b)
    sides = json.loads(args.key.read_text(encoding="utf-8"))["sides"]
    by_model = {a[next(iter(a))]["llm_run"]["model"]: a, b[next(iter(b))]["llm_run"]["model"]: b}
    expected, item_of = {}, {}
    for cid, side_models in sides.items():
        for side, model in side_models.items():
            for q, item in shown_questions(by_model[model][cid], side):
                expected[(cid, q)] = model
                item_of[(cid, q)] = item

    first = read_answers(args.reading)
    missing = sorted(set(expected) - set(first))
    extra = sorted(set(first) - set(expected))
    if extra:
        raise SystemExit(f"{len(extra)} answered question(s) are not on the page, e.g. {extra[0][0]} {extra[0][1]}")

    result = {"questions_shown": len(expected), "answered": len(expected) - len(missing), "models": {}}
    for model, cases in by_model.items():
        ans = [first[k] for k, m in expected.items() if m == model and k in first]
        s, n_, q = ans.count("S"), ans.count("N"), ans.count("?")
        result["models"][model] = {"shown": sum(m == model for m in expected.values()), "S": s, "N": n_, "?": q,
                                   "primary_share_S": round(s / (s + n_), 3) if s + n_ else None,
                                   **automatic(cases)}
    by_item = {}
    for k, model in expected.items():
        if k in first:
            cell = by_item.setdefault(item_of[k], {}).setdefault(model, {"S": 0, "N": 0, "?": 0})
            cell[first[k]] += 1
    result["by_item"] = by_item
    shares = [v["primary_share_S"] for v in result["models"].values()]
    if None not in shares:
        diff = round(abs(shares[0] - shares[1]) * 100, 1)
        result["primary_difference_points"] = diff
        result["tie_by_rule"] = diff <= 5.0
    if args.second:
        second = read_answers(args.second)
        pairs = [(first[k], second[k]) for k in second if k in first and "?" not in (first[k], second[k])]
        result["second_reader"] = {"questions": len(second), "pairs_S_or_N": len(pairs), "kappa": kappa(pairs)}
    if missing:
        result["not_answered_examples"] = [f"{c} {q}" for c, q in missing[:5]]
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
