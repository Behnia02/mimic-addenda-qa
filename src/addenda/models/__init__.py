"""Modelling code for the addenda review queue (ported from notebooks 05-07; protocol docs/modelling_protocol.md).

Modules
-------
settings    fixed settings of the protocol (seed, capacities, fold salt, B3 and GBM settings)
data        train cohort loader with version checks, report-text reader
folds       patient-grouped fold assignment by hash, fold file, fold and order hashes
metrics     top-k capacity metrics with seeded tie-break, pooled summaries with small-cell suppression
bootstrap   patient-level paired bootstrap of capacity metrics
results     provenance and the results writer (refuses debug runs and dirty trees)

Rules: train split only; per-report scores stay local; only aggregates are written.
"""
