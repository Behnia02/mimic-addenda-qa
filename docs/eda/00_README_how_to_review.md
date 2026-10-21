# How to review the EDA hand-over documents

> **Historical (2026-10-01).** This page guided the hand-over meeting of 1 October. The decisions it asks for have been taken since then (`docs/decision_records/decision_log.md`); the status changes it describes are done. For the current state start with `docs/document_map.md`.

**What this is:** the documents produced by the EDA (training split only) for the team, the data quality / cleaning team and later modelling. Nothing here contains MIMIC text or row-level data — aggregates only.

**Time needed:** about 60–90 minutes for everything; 20 minutes for the essentials (steps 1–3).

---

## Recommended reading order

| step | file | what it is | what to look for | time |
|---|---|---|---|---|
| 1 | `eda_findings.md` | the full story of the EDA in one file, chapter by chapter | the three outcome definitions at the top; the tables in sections 2, 7 and 9 | 15 min |
| 2 | `data_quality_outline.md` | one-page to-do list: decide → implement → fix in build → limitations | section 1 "Decide first" — these are the team decisions | 5 min |
| 3 | `decision_record_C7_outcome_definition.md` | **the most important decision**: which addenda count as the outcome | §1 problem, §5 proposed decision, §12 open questions | 15 min |
| 4 | `decision_record_C1_inline_addenda.md` | text cleaning rule (leakage) | §2.6 why R2 replaced R1; §4.1 exact rule; §10 open questions | 10 min |
| 5 | `decision_record_C2_short_reports.md`, `decision_record_C3_section_extraction.md` | two smaller decisions | §4 proposed decision in each | 10 min |
| 6 | `data_preparation_handover.md` | how cleaning is done (ground rules) + all tasks C1–C7 and F1–F6 | §1 ground rules, §2 task table, §2b feature tasks | 10 min |
| 7 | `build_change_requests.md` | changes for the build script | the priority table at the top | 5 min |
| 8 | `analysis_specification.md` | the frozen project decisions, proposed update v0.3 | change log at the bottom; sections marked [proposed] | 10 min |
| — | `data_quality_log.md` | reference: every single finding with numbers (A–G) | only when you need the details behind a statement | as needed |

## How to use them in the team meeting

1. Everyone reads steps 1–3 beforehand.
2. Go through the **open questions** at the end of C7, C1, C2, C3 and tick / decide them (fill in "Decided on / by").
3. Assign owners for data preparation (C1, C3, F1–F6), the build changes and the manual audit.
4. After the decisions: change the status in each record from PROPOSED to APPROVED and the spec from v0.3 (proposed) to v0.3.

## Where the files go in the repo

All files belong in `docs/` (or `docs/eda/` for `eda_findings.md`). Commit them as markdown only — never with notebook outputs, CSV / parquet files or row-level data.

## Glossary of short names

- **RR / AR:** original radiology report / linked addendum.
- **c1 / c3:** outcome definitions (c1 = without pathology-correlation addenda; c3 = additionally without addenda planned in the report).
- **Type A / type B:** planned pathology correlation / comparison with prior images.
- **O/E:** observed / expected — rate compared with what the exam mix predicts (1 = as expected).
- **adj. OR:** odds ratio from the multivariable model (effect beyond all other variables).
- **R1 / R2:** two versions of the text-cleaning rule (R2 also removes "ADDENDUM AT ATTENDING REVIEW" blocks).
- **G1–G26, A–F:** entry numbers in the data-quality log.
