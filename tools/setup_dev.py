#!/usr/bin/env python3
"""One-time setup per clone. Run from the repo root:  python tools/setup_dev.py

- installs the project + dev tools into the ACTIVE Python environment
- registers the nbstripout git filter (strips notebook outputs from commits,
  keeps them in your local files) and makes it mandatory
- installs the pre-commit hooks (MIMIC leak guard)
- creates config.yaml from the template if it does not exist
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*cmd: str) -> None:
    print("  $", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> int:
    if not (ROOT / ".git").exists():
        print("Run this inside the cloned git repository.")
        return 1

    print("1/4 Installing project and dev tools ...")
    run(sys.executable, "-m", "pip", "install", "-e", ".[dev]")

    print("2/4 Registering nbstripout git filter ...")
    run(sys.executable, "-m", "nbstripout", "--install")
    # Fail loudly instead of silently committing outputs if nbstripout breaks
    run("git", "config", "filter.nbstripout.required", "true")

    print("3/4 Installing pre-commit hooks ...")
    run(sys.executable, "-m", "pre_commit", "install")

    print("4/4 Local config ...")
    cfg = ROOT / "config.yaml"
    if cfg.exists():
        print("  config.yaml already exists - left unchanged")
    else:
        shutil.copy(ROOT / "config.example.yaml", cfg)
        print("  created config.yaml -> now edit it and set your local MIMIC paths")

    clean = subprocess.run(
        ["git", "config", "--get", "filter.nbstripout.clean"],
        cwd=ROOT, capture_output=True, text=True,
    ).stdout.strip()
    if not clean:
        print("\nERROR: nbstripout filter is not registered. Ask the team for help.")
        return 1

    print("\nSetup complete. Notebook outputs stay on your machine; git only sees clean notebooks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
