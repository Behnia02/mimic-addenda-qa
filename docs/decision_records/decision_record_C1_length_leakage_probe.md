# C1 length-leakage sanity check

**Status:** completed diagnostic

## Purpose

Check whether C1 text cleaning materially increases predictability of
`has_addendum` from report length alone.

This is a diagnostic for cleaning-induced leakage, not a modelling baseline
and not a replacement for the planned sensitivity analysis of full models.

## Data use

- Fit on the training split only.
- Evaluate on the validation split only.
- Do not use test-set rows for model fitting, tuning, diagnostic metrics,
  model selection or interpretation. Only train and validation split
  assignments are materialised for this diagnostic.
- Use the existing patient-level split assignments.
- Use the modelling cohort: exclude reports flagged as
  `addendum_only_report` by the primary R2 cleaning rule from all three
  comparisons (raw, R1 and R2), so the evaluated cohort is identical.

## Text versions

Evaluate report length separately for:

1. raw report text;
2. C1-R1 cleaned text;
3. C1-R2 cleaned text (primary cleaning rule).

## Predictor

Use one predictor only:

`log1p(number of words)`

Word counts are computed independently for raw, R1 and R2 text.

## Outcome

Use `has_addendum`, the outcome currently available at this preprocessing
stage.

## Model

Fit a univariate logistic regression separately for raw, R1 and R2.

No class rebalancing is applied for this diagnostic.

## Evaluation

Report on the validation split:

- outcome prevalence;
- AUPRC for raw;
- AUPRC for R1;
- AUPRC for R2;
- absolute AUPRC difference between R1 and raw;
- absolute AUPRC difference between R2 and raw.

Prevalence is reported as context, but the primary diagnostic comparison is
R1/R2 versus raw because report length is already known to be associated with
the outcome before cleaning.

## Interpretation

No hard pass/fail threshold is pre-specified.

Evidence of concern would be a meaningful increase in validation AUPRC for
R1 or R2 relative to raw text, suggesting that cleaning itself amplified a
length-based shortcut.

A similar or lower AUPRC after cleaning would not support evidence of
cleaning-induced length leakage.

## Governance

Only aggregate metrics are written to the repository.

No report text, `note_id`, `subject_id`, or other identifiers are written to
the output.

## Result

The diagnostic was run after completion of the C1 R1 and R2 preprocessing.

Validation prevalence was 0.011061.

Validation AUPRC:

- raw: 0.024243
- R1: 0.024242
- R2: 0.024195

Absolute AUPRC differences versus raw:

- R1 minus raw: -0.000001
- R2 minus raw: -0.000048

Report length therefore retained predictive signal for `has_addendum`, as
already observed in the EDA, but neither R1 nor R2 increased length-only
predictability relative to raw text.

This diagnostic provides no evidence that C1 cleaning introduced or amplified
a length-based shortcut.

All provenance and row-alignment checks passed. Test-set rows were not used
for fitting or evaluation.

## Automated regression tests

Four synthetic regression tests were added in
`tests/test_length_leakage_probe.py` to verify:

- Successful execution and valid evaluation outputs.
- Independence of validation metrics from changes to test-set data.
- Detection of misaligned report identifiers.
- Rejection of incorrect R2 cleaning provenance.

All four tests passed. These tests use synthetic data only and are
included in the automated pytest suite executed by GitHub Actions.

The complete repository test suite passed with 41 tests.
No preprocessing logic, real-data analysis or scientific results
were changed.
