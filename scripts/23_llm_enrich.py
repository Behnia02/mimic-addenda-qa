#!/usr/bin/env python3
"""Run the local LLM step (Ollama) on a file of demo cases and write the enriched cases (format 0.3).

Examples (from the repository root)
  # gates only, no LLM: how many items fire and how many calls a run makes
  # (with --mimic it also checks the splits and that every text is the cleaned R1 text)
  python scripts/23_llm_enrich.py --cases llm/examples/demo_cases.json --dry-run

  # synthetic seed (the output must be outside the repository)
  python scripts/23_llm_enrich.py --cases llm/examples/demo_cases.json --out /tmp/demo_cases_llm.json \
      --model qwen3:8b --purpose demo --no-think

  # MIMIC demo cases (default input and output in <processed>/demo/)
  python scripts/23_llm_enrich.py --mimic --model qwen3:8b --purpose demo --no-think

The script prints counts only, never report text. In MIMIC mode the output and the call log hold MIMIC text and
stay in <processed>/demo/ (refused anywhere inside the repository). Ollama cloud features must be disabled.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from addenda.demo import enrich as E
from addenda.demo import llm_client as C


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Local LLM step for the demo cases (Ollama).")
    ap.add_argument("--cases", type=Path, help="input cases (format 0.2); default with --mimic: "
                                               "<processed>/demo/mimic_cases.json")
    ap.add_argument("--out", type=Path, help="output file (format 0.3), outside the repository; "
                                             "default with --mimic: <processed>/demo/mimic_cases_llm.json")
    ap.add_argument("--mimic", action="store_true", help="use the MIMIC demo cases in <processed>/demo/")
    ap.add_argument("--model", help="local Ollama model, e.g. qwen3:8b")
    ap.add_argument("--purpose", choices=E.PURPOSES, help="demo (display only) or analysis (validation only)")
    ap.add_argument("--host", default=C.DEFAULT_HOST)
    ap.add_argument("--no-think", action="store_true", help="switch off the thinking mode (e.g. qwen3)")
    ap.add_argument("--limit", type=int, help="only the first N cases (development)")
    ap.add_argument("--dry-run", action="store_true", help="gates only, no LLM call")
    args = ap.parse_args(argv)

    processed = None
    if args.mimic:
        from addenda.config import load_config
        processed = Path(load_config().processed)
        args.cases = args.cases or processed / "demo" / "mimic_cases.json"
    if args.cases is None:
        ap.error("give --cases or --mimic")

    if args.dry_run:
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
        cases = cases[:args.limit] if args.limit else cases
        summary = E.dry_run(cases)
        if args.mimic:
            try:
                summary["splits"] = E.check_mimic(cases, processed, args.purpose or "demo")
            except E.EnrichError as e:
                print(f"STOPPED: {e}", file=sys.stderr)
                return 2
            summary["text_matches_R1"] = True
        print(json.dumps(summary, indent=2))
        return 0
    if not (args.model and args.purpose):
        ap.error("--model and --purpose are required for a run")
    if args.out is None and not args.mimic:
        ap.error("give --out (a file outside the repository)")
    out = args.out or args.cases.with_name(args.cases.stem + "_llm.json")
    try:
        E.run(args.cases, out, args.model, args.purpose, host=args.host,
              think=False if args.no_think else None, processed=processed, limit=args.limit)
    except (E.EnrichError, C.PreflightError) as e:
        print(f"STOPPED, nothing written: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
