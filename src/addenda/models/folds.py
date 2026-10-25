"""Patient-grouped cross-validation folds (protocol P6).

Fold = SHA-256 of "<salt>|<subject_id>", first 8 bytes as an unsigned integer, modulo the number of folds. The rule
gives every laptop the same assignment; ``processed/cv_folds.parquet`` stores it once and is checked on every run.
The fold hash (content of the assignment) and the order hash (row order of the reports) go into results and
checkpoint names, so stored scores are only reused for exactly the same reports in the same order.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .settings import FOLD_SALT, N_FOLDS


class FoldFileMismatch(RuntimeError):
    pass


def fold_of(subject_id, salt: str = FOLD_SALT, n_folds: int = N_FOLDS) -> int:
    digest = hashlib.sha256(f"{salt}|{subject_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % n_folds


def assign_folds(subject_ids, salt: str = FOLD_SALT, n_folds: int = N_FOLDS) -> pd.DataFrame:
    """One row per distinct subject (as string) with its fold."""
    subjects = pd.DataFrame({"subject_id": pd.unique(pd.Series(subject_ids).astype(str))})
    subjects["fold"] = subjects["subject_id"].map(lambda s: fold_of(s, salt, n_folds)).astype("int8")
    return subjects


def fold_hash(subjects: pd.DataFrame) -> str:
    """SHA-256 of the sorted "subject|fold" lines (identical to the notebooks)."""
    s = subjects.sort_values("subject_id")
    return hashlib.sha256("\n".join(s["subject_id"] + "|" + s["fold"].astype(str)).encode("utf-8")).hexdigest()


def order_hash(note_ids) -> str:
    """SHA-256 of the report order (note_id as strings, one per line)."""
    return hashlib.sha256("\n".join(pd.Series(note_ids).astype(str)).encode("utf-8")).hexdigest()


def check_or_write_fold_file(path: Path, subjects: pd.DataFrame, write: bool) -> str:
    """Compare with the stored fold file; write it if missing and ``write`` is True. Returns what happened."""
    if path.is_file():
        stored = pq.read_table(path, columns=["subject_id", "fold"]).to_pandas()
        stored["subject_id"] = stored["subject_id"].astype(str)
        check = subjects.merge(stored, on="subject_id", how="outer", suffixes=("", "_file"), indicator=True)
        if not ((check["_merge"] == "both").all() and (check["fold"] == check["fold_file"]).all()):
            raise FoldFileMismatch(f"{path.name} differs from the hash assignment (older build?): delete it and rerun")
        return "fold file exists and matches the hash assignment"
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        subjects.to_parquet(path, index=False)
        return "fold file written"
    return "fold file not written (debug run)"
