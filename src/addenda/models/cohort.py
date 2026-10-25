"""Cohort preparation shared by all modelling scripts: train cohort, folds, debug subsample, hashes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import data as D
from . import folds as F
from . import settings as S
from .metrics import show


def prepare(processed: Path, debug_frac: float | None, log=print):
    """Train cohort with folds (checked against the fold file and the committed fold hash); optional debug subsample.

    Returns (df, data versions, fold hash, order hash). The fold hash is computed on all train patients before the
    debug subsample, so a debug run uses the real folds.
    """
    df, versions = D.load_train_cohort(processed)
    subjects = F.assign_folds(df["subject_id"])
    fhash = F.fold_hash(subjects)
    log(F.check_or_write_fold_file(processed / "cv_folds.parquet", subjects, write=debug_frac is None))
    if debug_frac is None and not fhash.startswith(S.EXPECTED_FOLD_HASH_PREFIX):
        raise D.CheckFailed("fold assignment differs from the committed results: check salt and data build")
    df = df.merge(subjects, on="subject_id", how="left", validate="many_to_one")
    if debug_frac is not None:
        rng = np.random.default_rng(S.SEED)
        keep = set(rng.choice(subjects["subject_id"].to_numpy(), size=int(debug_frac * len(subjects)), replace=False))
        df = df[df["subject_id"].isin(keep)].reset_index(drop=True)
        log(f"DEBUG run on {debug_frac:.0%} of the train patients")
    log(f"train reports: {show(len(df))} | fold hash {fhash[:16]}")
    return df, versions, fhash, F.order_hash(df["note_id"])


def load_selected(results_dir: Path, fhash: str) -> dict:
    """Selected B2 set per outcome from results/ablation_b2.json (written by scripts/11_baselines.py), same folds only."""
    import json

    path = results_dir / "ablation_b2.json"
    if not path.is_file():
        raise D.CheckFailed("results/ablation_b2.json not found: run scripts/11_baselines.py first")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["fold_assignment_sha256"] != fhash:
        raise D.CheckFailed("ablation_b2.json was computed on other folds")
    return {o: saved["selected_b2"][label] for o, label in S.OUTCOMES.items()}
