"""B3: TF-IDF (word 1-2-grams + char_wb 3-5-grams) + selected B2 features + logistic regression (protocol section 6, v1.2).

Vectorisers and regressions are fitted on all reference positives plus a random share of reference negatives of the
training rows, with inverse-probability weights (negatives x 1 / share), so the weighted sample represents the full
training rows; c1 and c3 positives are subsets of the reference positives. Every report of each scored set is scored,
in batches, with the text read from disk and never kept as a whole.
"""

from __future__ import annotations

import gc
import os
import time

import numpy as np
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .baselines import fit_counting
from .design import design
from .settings import (B2_MAX_ITER, B3_CHAR_MAX, B3_MIN_DF, B3_NEG_FRAC, B3_USE_CHAR, B3_WORD_MAX,
                       REFERENCE_OUTCOME)

B3_JOBS = max(1, min(4, (os.cpu_count() or 2) - 1))


def fit_vectorisers(texts):
    vectorisers = [TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=B3_MIN_DF, max_features=B3_WORD_MAX,
                                   sublinear_tf=True, dtype=np.float32)]
    if B3_USE_CHAR:
        vectorisers.append(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=B3_MIN_DF, max_features=B3_CHAR_MAX,
                                           sublinear_tf=True, dtype=np.float32))
    return vectorisers, sparse.hstack([v.fit_transform(texts) for v in vectorisers], format="csr")


def transform_batch(vectorisers, pos, texts):
    return pos, sparse.hstack([v.transform(texts) for v in vectorisers], format="csr")


def fit_score(df, reader, selected: dict, train_mask, seed: int, score_masks: dict, c_by_outcome: dict, label: str,
              neg_frac: float = B3_NEG_FRAC, log=print, fit_vec=None) -> dict:
    """Fit B3 on ``train_mask`` (all positives + a seeded share of negatives) and score every report of each mask.

    Returns {mask name: {outcome: scores of the reports in that mask, in df order}}.
    ``fit_vec`` replaces ``fit_vectorisers`` (texts -> (objects with ``transform``, sparse matrix)); used by the
    section-aware variant B3-sec (protocol 6j), whose reader yields one row of section texts per report.
    """
    t0 = time.time()
    y_ref = df[REFERENCE_OUTCOME].to_numpy()
    draw = np.random.default_rng(seed).random(len(df))
    in_sample = train_mask & ((y_ref == 1) | (draw < neg_frac))
    weight = np.where(y_ref == 1, 1.0, 1.0 / neg_frac)
    parts = list(reader.batches(in_sample))
    sample_pos = np.concatenate([p for p, _ in parts])
    sample_text = np.concatenate([t for _, t in parts])
    del parts
    vectorisers, T_sample = (fit_vec or fit_vectorisers)(sample_text)
    del sample_text
    log(f"{label}: {len(sample_pos):,} training reports vectorised after {(time.time() - t0) / 60:.1f} min")
    train, sample = df[train_mask], df.iloc[sample_pos]
    models = {}
    for outcome, C in c_by_outcome.items():
        X_train, transformer = design(train, **selected[outcome])
        transformer.fit(X_train)
        X_sample, _ = design(sample, **selected[outcome])
        S_sample = sparse.csr_matrix(transformer.transform(X_sample), dtype=np.float32)
        model = LogisticRegression(C=C, solver="liblinear", max_iter=B2_MAX_ITER)
        fit_counting(model, sparse.hstack([T_sample, S_sample], format="csr"), sample[outcome], f"B3 C={C:g}",
                     sample_weight=weight[sample_pos])
        models[outcome] = (transformer, model)
        del X_train, X_sample, S_sample
    del T_sample, train, sample
    gc.collect()
    log(f"{label}: models fitted after {(time.time() - t0) / 60:.1f} min")
    out = {}
    for name, mask in score_masks.items():
        scores = {o: np.full(len(df), np.nan) for o in models}
        jobs = Parallel(n_jobs=B3_JOBS, return_as="generator")(
            delayed(transform_batch)(vectorisers, pos, texts) for pos, texts in reader.batches(mask))
        for pos, T_batch in jobs:
            block = df.iloc[pos]
            for outcome, (transformer, model) in models.items():
                X_batch, _ = design(block, **selected[outcome])
                S_batch = sparse.csr_matrix(transformer.transform(X_batch), dtype=np.float32)
                scores[outcome][pos] = model.predict_proba(sparse.hstack([T_batch, S_batch], format="csr"))[:, 1]
        if any(np.isnan(scores[o][mask]).any() for o in models):
            raise RuntimeError(f"{label}: some reports of '{name}' were not scored")
        out[name] = {o: scores[o][mask] for o in models}
    del vectorisers, models
    gc.collect()
    log(f"{label}: done in {(time.time() - t0) / 60:.1f} min")
    return out
