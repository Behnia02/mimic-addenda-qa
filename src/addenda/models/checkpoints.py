"""Local checkpoints of per-report scores (never committed; outside the repo under processed/model_runs).

A checkpoint folder name contains the fold hash, the order hash and a hash of every setting that changes the scores, so
scores are only reused for exactly the same reports, folds and settings.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def settings_key(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


def run_dir(processed: Path, kind: str, fold_hash: str, order_hash: str, settings: dict, debug: bool) -> Path:
    folder = processed / "model_runs" / f"{kind}_{fold_hash[:12]}_{order_hash[:12]}_{settings_key(settings)}_{'debug' if debug else 'full'}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with np.load(path) as saved:
        return {k: saved[k] for k in saved.files}


def save(path: Path, arrays: dict) -> None:
    partial = path.with_name(path.name + ".partial.npz")
    np.savez(partial, **arrays)
    partial.replace(path)
