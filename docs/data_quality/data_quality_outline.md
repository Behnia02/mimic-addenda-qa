# Data quality outline — what the cleaning / data-preparation team needs to do

**Status:** end of EDA (training split only), 2026-10-01. **Update 2026-10-14:** BCR-1, BCR-2, BCR-3 (type A and c1) and BCR-6 are implemented (build v1.1.5 / v1.1.6) and F7 is implemented in `src/addenda/features.py`; see `build_change_requests.md`. The lists below show the state at the end of the EDA.
**Purpose:** short, prioritised overview of all data-quality findings. Details and numbers: `data_quality_log.md` (sections A–G); exact rules: decision records C1, C2, C3, C7; build changes: `build_change_requests.md`; process and ground rules: `data_preparation_handover.md`.

---

## 1. Decide first (team)

| # | topic | recommendation | document |
|---|---|---|---|
| C7 | **outcome definition** — about 21 % of addenda are planned pathology correlations (type A), another 9.4 % of unplanned addenda are announced / planned in the report | c1 (exclude type A) primary; **c3** (also exclude planned markers) after audit confirmation; manual audit of the rules | `decision_record_C7_outcome_definition.md` |
| C1 | **inline addenda in the report text** (leakage) | rule **R2** (truncate at plain and attending-review ADDENDUM headers, keep announcements, exclude 14 addendum-only reports) | `decision_record_C1_inline_addenda.md` |
| C2 | very short reports | keep + flag | `decision_record_C2_short_reports.md` |
| C3 | section extraction | upper-case label + colon, fixed variant list, fallback without IMPRESSION | `decision_record_C3_section_extraction.md` |

## 2. Implement (data preparation, all splits, once)

1. C1 text cleaning → `text_clean`, `addendum_only_report` (exclude from cohort).
2. C3 sections → section texts, `n_core_sections`, `weak_struct`.
3. Feature construction F1–F6 (relative length with train lookup, comparison category, language flags, planned-marker flags, time block).
4. C7 outcome columns (after decision; type-A flag in the build, planned markers from `text_clean`).
5. Acceptance checks per record; aggregate summary in `results/`.

## 3. Fix in the build (build owner)

High: `language` "?" → `unknown` (G7); fix or drop the inline-addendum flags (hard line wrapping, G18); outcome columns after the C7 decision. Low / optional: stay label (G17), `n_prior_reports` (G16), `approx_exam_year` midpoint (G11), modifier pattern (C8), exam-name recovery (C3 DU). → `build_change_requests.md`.

## 4. Already handled — no action

Link validation and missing notes (A1–A3), main exam and `unknown` category (C1–C3 DU, G13), modality map (C9), date-shifting consequences (D1–D5), age cap (E1), admission / ED variables as sensitivity only (E4, E5), redundant columns documented (G8).

## 5. Document as limitations (thesis)

- `unknown` exam type is mainly a de-identification artefact (G13).
- Label noise: reports supplemented inline without a linked addendum (A6, G19).
- Timing of inline content inferred from wording (C1 R1 vs R2).
- Type-A share of addenda rises over time (11.7 → 30.7 %, G15); template change around 2012–13 (G23); random patient split does not test temporal validity.
- Rule-based outcome / marker definitions until validated by the audit.

## 6. Lessons for every text rule

- MIMIC report text is **hard-wrapped (~80 characters)**: never rely on case-insensitive line-start patterns; join wrapped lines or use upper-case label + colon.
- Text columns are Arrow strings: pandas `.str` regex runs on RE2 → pass real Unicode characters, not `\uXXXX` escapes.
- Decide on train only, implement once, apply to all splits, freeze before the test set is used.
