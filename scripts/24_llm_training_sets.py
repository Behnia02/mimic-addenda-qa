#!/usr/bin/env python3
"""Draw the three disjoint sets of training reports for the LLM step (development, choice, wording), once.

Run from the repository root with the repository environment (Windows PowerShell):
  $env:PYTHONPATH = "src"; .\\.venv\\Scripts\\python.exe scripts\\24_llm_training_sets.py

Writes <processed>/demo/training_sets/{development,choice,wording}_cases.json (format 0.2, MIMIC text, never
committed or shared) and manifest.json (counts and hashes only, for the decision log). Prints counts only.
See src/addenda/demo/training_sets.py for the rules of the draw.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from addenda.config import load_config
from addenda.demo import training_sets as S


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Draw the training sets of the LLM step (outside the repository).")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: <processed>/demo/training_sets")
    parser.add_argument("--candidates", type=int, default=S.N_CANDIDATES,
                        help="seeded candidates the sets are drawn from (raise it if a minimum cannot be met)")
    args = parser.parse_args(argv)
    processed = Path(load_config().processed)
    out_dir = args.out_dir or processed / "demo" / "training_sets"
    try:
        S.run(processed, out_dir, n_candidates=args.candidates)
    except S.SetsError as error:
        print(f"STOPPED, nothing written: {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
