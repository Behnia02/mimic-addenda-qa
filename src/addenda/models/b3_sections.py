"""Section-aware B3 (B3-sec, protocol section 6j): separate TF-IDF vocabularies for impression, findings and the rest.

Question: does B3 improve if the same word can carry a different weight depending on the section it is in?

- Sections come from the frozen parser C3-v1 (``addenda.sections``), unchanged. Three parts per report:
  ``impression`` (bodies of all impression headers), ``findings`` (bodies of all findings headers) and ``other``
  (everything else: text before the first header, and every other header with its body). A report without impression
  and findings headers goes entirely to ``other``. The impression / findings header labels themselves are dropped
  (their presence is already an input through F2).
- Known parser limit (C3 record 10.3): a sub-heading inside the findings ends the findings section, so the text after
  it lands in ``other``. No text is lost; it is only filed under another part.
- Feature budget held constant: one word 1-2-gram and one char_wb 3-5-gram vectoriser per part, each with
  ``PER_VECTORISER`` = (word cap + char cap of B3) // 6 features, so B3-sec never has more features than B3.
- Everything else (cohort, folds, negative sample, weights, C, selected B2 features) is B3's: the variant reuses
  ``addenda.models.text.fit_score`` with only the vectoriser replaced.

Pure functions plus a parquet writer and a batch reader; report text is never printed or logged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from addenda.sections import SECTIONS_VERSION, split_sections

from . import data as D
from .settings import B3_CHAR_MAX, B3_MIN_DF, B3_WORD_MAX

B3SEC_VERSION = "B3-sec-v1"
PARTS = ("impression", "findings", "other")
PER_VECTORISER = (B3_WORD_MAX + B3_CHAR_MAX) // (2 * len(PARTS))        # 66,666


def split_parts(text) -> tuple[str, str, str]:
    """(impression, findings, other) of one cleaned report; see the module docstring for the rule."""
    text = text if isinstance(text, str) else ""
    sections = split_sections(text)
    if not sections:
        return "", "", text
    impression, findings, other = [], [], [text[:sections[0].header.start]]
    for section in sections:
        name = section.header.section
        if name == "impression":
            impression.append(section.body.strip())
        elif name == "findings":
            findings.append(section.body.strip())
        else:
            other.append(text[section.header.start:section.header.end] + section.body)
    join = lambda parts: "\n".join(p for p in parts if p)     # noqa: E731
    return join(impression), join(findings), "".join(other)


def _vectorisers(per: int) -> list:
    return [TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=B3_MIN_DF, max_features=per,
                            sublinear_tf=True, dtype=np.float32),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=B3_MIN_DF, max_features=per,
                            sublinear_tf=True, dtype=np.float32)]


class SectionedVectoriser:
    """Six TF-IDF vectorisers (word and char per part) on a 2-D array [reports x PARTS] of texts.

    A vectoriser whose part has no term left after min_df (possible on tiny debug samples) contributes zero columns
    instead of stopping the run; its vocabulary size is then 0.
    """

    def __init__(self, per: int = PER_VECTORISER):
        self.per = per
        self.vectorisers = {part: _vectorisers(per) for part in PARTS}
        self.fitted = {part: [False, False] for part in PARTS}

    def fit_transform(self, texts: np.ndarray):
        texts = np.asarray(texts, dtype=object)
        blocks = []
        for j, part in enumerate(PARTS):
            column = texts[:, j]
            for i, vectoriser in enumerate(self.vectorisers[part]):
                try:
                    blocks.append(vectoriser.fit_transform(column))
                    self.fitted[part][i] = True
                except ValueError:                      # empty vocabulary after pruning
                    blocks.append(sparse.csr_matrix((len(column), 0), dtype=np.float32))
        return sparse.hstack(blocks, format="csr")

    def transform(self, texts: np.ndarray):
        texts = np.asarray(texts, dtype=object)
        blocks = []
        for j, part in enumerate(PARTS):
            column = texts[:, j]
            for i, vectoriser in enumerate(self.vectorisers[part]):
                blocks.append(vectoriser.transform(column) if self.fitted[part][i]
                              else sparse.csr_matrix((len(column), 0), dtype=np.float32))
        return sparse.hstack(blocks, format="csr")

    def vocabulary_sizes(self) -> dict:
        return {f"{part} {kind}": (len(v.vocabulary_) if self.fitted[part][i] else 0)
                for part in PARTS for i, (kind, v) in enumerate(zip(("word", "char"), self.vectorisers[part]))}


def fit_vectorisers(texts):
    """Drop-in for ``text.fit_vectorisers``: ([vectoriser], sparse matrix of the training sample)."""
    vectoriser = SectionedVectoriser()
    return [vectoriser], vectoriser.fit_transform(texts)


def settings() -> dict:
    return {"b3_variant": "sections", "b3sec_version": B3SEC_VERSION, "sections_version": SECTIONS_VERSION,
            "b3sec_parts": list(PARTS), "b3sec_per_vectoriser": PER_VECTORISER,
            "b3sec_total_feature_cap": PER_VECTORISER * 2 * len(PARTS)}


def _split_batch(note_ids, texts) -> pa.Table:
    parts = [split_parts(t) for t in texts]
    columns = {"note_id": pa.array(list(note_ids), type=pa.string())}
    for j, part in enumerate(PARTS):
        columns[part] = pa.array([p[j] for p in parts], type=pa.large_string())
    return pa.table(columns)


def materialise_parts(source: Path, column: str, note_ids, out_path: Path, batch_size: int, n_jobs: int = 1,
                      log=print) -> Path:
    """Write the three parts of the given reports once (local run folder, never committed); reuse a finished file."""
    if out_path.is_file():
        log("B3-sec: section parts loaded from the run folder")
        return out_path
    wanted = set(pd.Series(note_ids).astype(str))
    partial = out_path.with_name(out_path.name + ".partial")

    def batches():
        for batch in pq.ParquetFile(source).iter_batches(columns=["note_id", column], batch_size=batch_size):
            part = batch.to_pandas()
            part = part[part["note_id"].astype(str).isin(wanted)]
            if len(part):
                yield part["note_id"].astype(str).to_numpy(), part[column].to_numpy(dtype=object)

    writer, n = None, 0
    try:
        jobs = Parallel(n_jobs=n_jobs, return_as="generator")(delayed(_split_batch)(ids, texts) for ids, texts in batches())
        for table in jobs:
            if writer is None:
                writer = pq.ParquetWriter(partial, table.schema)
            writer.write_table(table)
            n += table.num_rows
    finally:
        if writer is not None:
            writer.close()
    if n != len(wanted):
        partial.unlink(missing_ok=True)
        raise D.CheckFailed(f"B3-sec: {n} reports split into parts, expected {len(wanted)}")
    partial.replace(out_path)
    log(f"B3-sec: section parts written ({n:,} reports)")
    return out_path


class PartsReader:
    """Like ``data.TextReader``, but yields (row positions in df, array [reports x PARTS] of texts)."""

    def __init__(self, path: Path, note_ids, batch_size: int):
        lacking = [p for p in PARTS if p not in D.columns_of(path)]
        if lacking:
            raise D.CheckFailed(f"{path.name} lacks the parts {lacking}")
        self.path, self.batch_size = path, batch_size
        self.position = pd.Series(np.arange(len(note_ids)), index=pd.Series(note_ids).astype(str).to_numpy())

    def batches(self, mask: np.ndarray):
        for batch in pq.ParquetFile(self.path).iter_batches(columns=["note_id", *PARTS], batch_size=self.batch_size):
            part = batch.to_pandas()
            pos = part["note_id"].astype(str).map(self.position)
            keep = pos.notna().to_numpy()
            pos = pos[keep].to_numpy(dtype=np.int64)
            inside = mask[pos]
            if inside.any():
                texts = part.loc[keep, list(PARTS)].fillna("").to_numpy(dtype=object)[inside]
                yield pos[inside], texts
            del part


def part_shares(path: Path) -> dict:
    """Share (%) of the cohort's reports with a non-empty impression / findings / other part (aggregates only)."""
    counts, n = dict.fromkeys(PARTS, 0), 0
    for batch in pq.ParquetFile(path).iter_batches(columns=list(PARTS), batch_size=50_000):
        frame = batch.to_pandas()
        n += len(frame)
        for part in PARTS:
            counts[part] += int((frame[part].fillna("").str.strip() != "").sum())
    return {f"{part} non-empty_%": round(100 * counts[part] / n, 1) if n else None for part in PARTS}


def adoption(boot_rows: list, label: str, reference: str = "B3 TF-IDF LR") -> dict:
    """Rule of protocol 6j: adopt if label - reference at 3 % is >= 1 point with CI above 0 in >= 2 of 3 outcomes."""
    key = f"{label} - {reference}"
    per_outcome = {}
    for row in boot_rows:
        if row["capacity_%"] == 3 and row["metric"] == "recall_%":
            estimate, low, _high = row[key]
            per_outcome[row["outcome"]] = {"recall_%_difference": row[key], "meets": bool(estimate >= 1 and low > 0)}
    meeting = sum(v["meets"] for v in per_outcome.values())
    return {"rule": "adopt if the difference in recall at 3 % is >= 1 point with the 95 % CI above 0 in at least "
                    "2 of the 3 outcomes (protocol 6j)",
            "per_outcome": per_outcome, "outcomes_meeting": f"{meeting} of {len(per_outcome)}", "adopt": meeting >= 2}


def peak_memory_gb() -> float | None:
    """Peak resident memory of this process in GB (macOS reports bytes, Linux kilobytes); None where unavailable."""
    try:
        import resource
    except ImportError:                                  # Windows: psutil, if installed
        try:
            import psutil
            return round(getattr(psutil.Process().memory_info(), "peak_wset", 0) / 1e9, 2) or None
        except ImportError:
            return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / 1e9 if sys.platform == "darwin" else peak / 1e6, 2)
