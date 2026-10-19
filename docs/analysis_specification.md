# Analysis Specification — MIMIC-IV Radiology Addenda

**Status:** DRAFT **v0.3 (proposed)** — updated after the EDA; sections marked **[proposed]** depend on team decisions C1 and C7 (C3 was accepted on 2026-10-19; see change log).
**Purpose:** one page of frozen decisions that `01_build_dataset.py`, `02_audit_and_split.py`, data preparation and the models all follow.
Every decision references the Data Understanding (DU, `00_data_understanding.ipynb`) or EDA (`03_eda.ipynb`) finding it is based on.
Changes after approval are dated and explained at the bottom.

---

## 1. Population and unit of analysis

- **Unit:** one original radiology report (RR). **Population:** all 2,295,635 RRs in `radiology.csv` (MIMIC-IV-Note v2.2). (DU 2.3)
- Addenda (AR) are never rows of the analytical dataset; their text is used only to define the outcome (C7) and for the manual audit. (DU 4)
- **Exclusion [proposed]:** addendum-only "original" reports (`addendum_only_report`, ≈ 20 on full data; no report-time text) (C1, EDA 5.5). Very short reports and reports without exam type stay in, with flags (C2). (DU 7.1, 3.2)

## 2. Outcome [proposed — decision record C7]

- `has_addendum` = 1 if the RR is the parent in a valid link (both notes present, RR → AR, same patient, one-to-one); else 0. 25,600 positives (1.115 %). (DU 4.2–4.5)
- **c1** `has_unplanned_addendum` = `has_addendum` and the AR text is not a radiology–pathology correlation (frozen type-A regex; 20.7 % of positives on train). (EDA 2.2)
- **c3** = c1 and no planned marker in the RR (announcement, comparison not possible at signing, BI-RADS 0, prior-film retrieval; 9.4 % of unplanned positives on train). (EDA 5.3d, 6.5, 7.3b)
- **Primary outcome:** c1, or c3 if adopted after the manual audit; the other definitions are reported as sensitivity analyses / illustration of the definition effect.
- `possible_inline_addendum` is not used (inflated by hard line wrapping, G18).

## 3. Predictors

**Allowed (known when the report is signed):**

| Group | Variables |
|---|---|
| Text | `text_clean` (§4); section texts (C3) for section-based models |
| Exam | main exam (one-hot with rare names merged + regularisation, or out-of-fold target encoding), exam lines (1 / 2 / ≥ 3 / unknown) (EDA 2.3, 9.4) |
| Patient | age (group or spline; capped at 91) (DU 5.3, EDA 8.2) |
| Time | time block from hour of day (late night / early morning / day / evening) (EDA 3.2) |
| Structure / language [proposed] | relative length (train lookup), weak structure / number of core sections, comparison category, six language-family flags, planned-marker flags (feature tasks F1–F5; EDA 6–7, 9.4) |
| Optional | `short_report` (C2), number of previous reports (G16) |

**Not on top of the main-exam encoding (redundant, G8):** `modality_group`, `interventional`, `main_exam_unknown`, `combined_exam`.

**Excluded (leakage / identifiers):** `storetime` and turnaround time, `note_seq`, `note_id`, `subject_id`, `hadm_id`, AR text/metadata,
billing modifiers, sedation lines, `cpt_code`, `dod`, `dischtime`, `discharge_location`, `deathtime`, `hospital_expire_flag`,
`admit_provider_id`, calendar year, report volume per patient. (DU 8.3, G1)

**Outcome columns are never predictors:** `has_addendum`, `n_addenda`, `addendum_pathology_correlation` (type A, derived from the addendum text), `has_unplanned_addendum` (c1) and, later, c3 and the planned-marker flags that define it (K5). In the build they have the roles `outcome`, `outcome_sensitivity` or `excluded`.

**Sensitivity only:** all admission / ED-derived variables (explained by exam type, EDA 4; exam precedes admission for ≈ 27 % of linked reports). (DU 6.3)

**Fairness only, not features:** `gender`, `race` (grouped), `insurance`, `language` (with "?" → unknown, G7), `marital_status`. (DU 5.2, 6.2)

## 4. Text cleaning and sections [C1 proposed; C3 accepted on 2026-10-19]

Chosen on the training split only and applied identically to all splits in one step (handover protocol `data_preparation_handover.md`).

- **C1 rule R1 (main), R2 (sensitivity analysis):** normalise Unicode whitespace; truncate at the first plain addendum header (wrapping-safe patterns); remove sentences referring to an existing addendum; keep announcements; flag `addendum_only_report`. R1 keeps the attending-review blocks; R2 also truncates at attending-review headers. Main rule recorded in the decision summary of 2026-10-17, final once the second reviewer's agreement is known (decision record C1, section 11).
- **C3:** upper-case label + colon at line start, fixed variant list; IMPRESSION with fallback FINDINGS / full text; core-section count. Implemented in `src/addenda/sections.py` (`C3-v1`, record section 9). Accepted on 2026-10-19 as implemented, parser unchanged (decision record C3, section 8); the features stay provisional until the cleaning rule is final (C1).

## 5. Exam processing

- **Main exam** = first exam line that is not a billing modifier, sedation line or de-identified name; if none → "unknown". (DU 3.3d, 3.3e)
- **Modality grouping:** reviewed mapping `config/modality_map.json` (two reviews). (DU 3.3)

## 6. Joins

All joins are **left joins from the RR**; the build asserts exactly one row per RR afterwards.
`radiology_detail` via `note_id`; `patients` via `subject_id`; `admissions` via `hadm_id`. (DU 3.5, 5.1, 6.1)

## 7. Split

- **Patient-level** split by `subject_id`: 70 % train / 15 % validation / 15 % test via a deterministic SHA-256 hash bucket of `salt|subject_id` (salt `mimic-radiology-addenda-v1`, 1,000,000 buckets; `02_audit_and_split.py` v1.1.6-B-reviewed). **Not stratified** — prevalence balance is checked as a diagnostic (`split_summary.json`); a stability check guarantees unchanged assignments across re-runs.
- Audit checks per partition: report count, positives, prevalence, modality mix, period shares (already in the script); positives / prevalence for type A and c1 are reported per partition (build / audit v1.1.6, BCR-3); c3 once the c3 column exists.
- Test set is used **once**, for the locked final pipeline.

## 8. Evaluation

- Natural prevalence in validation and test; class weights allowed in training only.
- **Primary:** precision, recall and lift at review capacities **3 %, 5 %, 10 %** for the primary outcome; random baseline precision = its prevalence.
- **Baselines:** B0 random; B1 exam-name queue (EDA 7.4: c3 lift ≈ 4.6 at 3 %, out-of-sample within train); B2 logistic regression on core features; B3 TF-IDF + logistic regression with exam metadata.
- **Secondary:** AUPRC, calibration (reliability curve, Brier score); performance by period (`anchor_year_group`: exact, unlike the approximate exam year) and for procedure reports.
- Uncertainty: patient-level bootstrap (1,000 resamples), 95 % intervals.

## 9. Sensitivity analyses

1. Text cleaning: C1 R1 vs R2; raw text only as reference.
2. Outcome definitions: primary vs c1 / c3 vs `has_addendum`.
3. Admission variables (§3 "sensitivity only").
4. Label noise: inline-supplemented negatives relabelled (C1 §8).
5. Section-based vs full-text input (C3).
6. Optional: time-based split by anchor period (temporal validity).

## 10. Fairness check [updated after EDA 8]

- Test set, primary outcome; selection rate, precision and recall at 3 / 5 / 10 %, AUROC / AUPRC per group; main comparison recall at 3 %; patient-level bootstrap CIs.
- Groups: sex, age group (all reports); race (white / black / merged Asian–Hispanic–other / unknown), insurance, language (linked subset only). Marital status and small race groups descriptive only (< 100 expected test positives).
- Interpretation against the exam-standardised O/E of EDA 8.2 (e.g. higher selection of young patients reflects a real higher addendum risk); results under `has_addendum` only to illustrate the workflow-driven sex difference (EDA 8.3).

## 11. Reporting rules

Only aggregates leave the local machine; cells < 10 are suppressed (positives and negatives); no report text, note IDs or de-identification placeholders in any committed file or figure; outputs cleared before commits.

---

## Open for team decision

- [x] Weekday dropped (not preserved by date shifting); hour of day kept as time block.
- [ ] C7: primary outcome c1 or c3; type B; manual audit.
- [ ] C1: main rule R1 with R2 as sensitivity analysis (recorded in the decision summary of 2026-10-17, final once the second reviewer's agreement is known; decision record C1, section 11); exclusion of addendum-only reports.
- [x] C3: header rule and section-based input (accepted on 2026-10-19, decision record C3, section 8).
- [ ] C2: keep + flag short reports.
- [ ] Split proportions 70/15/15 OK?
- [ ] Add MIMIC-IV-ED to separate outpatients from ED patients without admission? (default: no) (DU 6.4)

## Change log

| Date | Change | Reason |
|---|---|---|
| 2026-09-29 | v0.2: option B (raw text in build, cleaning after EDA); extended outcome removed from dataset; admission/ED variables sensitivity-only; weekday dropped; modality map as reviewed JSON | build v1.1-B review with team |
| 2026-09-30 | Reviewed modality map merged (`config/modality_map.json`); `modality_group` and `interventional` are model features (no longer draft-only) | second review completed by team |
| 2026-10-01 | **v0.3 (proposed):** split description corrected to the implemented method (SHA-256 hash, not stratified; replaces "seed 42, stratified"); outcome definitions c1 / c3 (C7); text cleaning rule R2 and section rule (C1, C3); exclusion of addendum-only reports; structure / language features F1–F6; redundant exam columns not used on top of the main exam (supersedes the 2026-09-30 entry for `modality_group` / `interventional` in models with main-exam encoding); baselines B0–B3; sensitivity list and fairness plan updated | EDA (training split) — decision records C1, C2, C3, C7 |
| 2026-10-14 | **Build / audit v1.1.5-B-reviewed (BCR-1, BCR-2):** `language` "?" is recoded to `unknown` (no longer `non_english`; wording "language unknown / not recorded as English"); the four build flags for inline addenda are removed (cleaning of inline addenda is only done by the C1 step); build summary reports `language_group` counts (small cells suppressed). Split assignments are unchanged. Datasets and summaries from v1.1.4 must be rebuilt locally | data-quality log G7, G18; `build_change_requests.md` |
| 2026-10-14 | **F6 implemented** (`src/addenda/features.py`, `time_block`): fixed mapping late night 23–02 / early morning 03–06 / day 07–15 / evening 16–22 from `exam_hour`; computed when features are assembled for modelling, not stored in the build; no training statistics, so no train-only lookup | handover §2b F6; EDA 3.2 |
| 2026-10-14 | **C7 type-A rule implemented as a pure module** (`src/addenda/outcomes.py`, `OUTCOMES_VERSION = "C7-v1"`): frozen pattern from C7 §5.1, `pathology_correlation()` and `unplanned_addendum()` (c1); `has_addendum` remains the reference outcome, the new flags are candidate classifications (change log K1, K3). Wired into the build in v1.1.6 (see the next entry). Known limitation: the pattern does not match "discordant" / "discordance"; measured on train: 25 addenda (+0.68 % of type A), rule kept frozen pending team decision. Acceptance check run locally with `tools/c7_rule_counts.py`: type A train 3,695 / validation 771 / test 815 (total 5,281)  | C7 record §5.1; `build_change_requests.md` BCR-3 |
| 2026-10-14 | **Build / audit v1.1.6-B-reviewed (BCR-3, BCR-6):** two outcome columns, `addendum_pathology_correlation` (type A) and `has_unplanned_addendum` (c1), are derived in the build from the addendum text (frozen rule `OUTCOMES_VERSION = "C7-v1"`; the text is never stored); `has_addendum` remains the reference outcome and the new columns are candidate classifications until the manual audit (K1, K3); `approx_exam_year` uses the midpoint of the anchor window (≈ 1 year later than before; use only coarse periods); 54 columns; `02_audit_and_split.py` checks and reports both outcomes per partition; split assignments unchanged. Closing check: type A 3,695 / 771 / 815, c1 14,192 / 3,031 / 3,096 | C7 record §5–§7; `build_change_requests.md` BCR-3, BCR-6 |
| 2026-10-14 | **F7 implemented** (`src/addenda/features.py`, `previous_report_count`, `FEATURES_VERSION = "F6-F7-v1"`): number of reports of the same patient with a strictly earlier `charttime` (ties are simultaneous; first report = 0); computed when features are assembled, not stored in the build; no outcome, text or split used; optional candidate feature to test (K5), caveat: left truncation of the history. Checked on the real dataset (`tools/verify_f6_f7.py`, train): c1 rate by number of previous reports reproduces EDA G16 | data-quality log G16; handover §2b F7 |
| 2026-10-18 | **Build / audit v1.1.7-B-reviewed (BCR-10):** the link statistics of the build summary show no small cell, shown or derivable: the reasons for excluded candidate links are pooled (`excluded_reason_counts`, `excluded_reason_pooled_categories`, `excluded_reason_zero_categories`); `orphan_addenda` and `requested_link_note_ids_found` are no longer published; the new `addenda_without_valid_parent` replaces the orphan count. The audit checks the total of excluded links and `addenda_without_valid_parent` (Data Understanding chapter 4), that the published reasons add up and that no published reason is below 10. No data column, row or split changes. New test `tests/test_results_no_small_cells.py`: no committed result JSON may contain an integer between 1 and 9. BCR-10b: markdown cells of the Data Understanding notebook edited the same way (small counts and the numbers that reveal them are not shown; patient counts rounded with ≈) | outline M1 (cells < 10 hidden, no derivable cells); acceptance criterion of M8; `build_change_requests.md` BCR-10 |
| 2026-10-18 | **Exam-period bins defined once (M10, BCR-6 follow-up):** `src/addenda/periods.py`, `exam_period()`, labels ≤ 2010 / 2011–13 / 2014–16 / 2017–19 / ≥ 2020, following the `anchor_year_group` windows. Used by `02_audit_and_split.py` and by the EDA notebooks (`03_eda_B`, `03_eda_Combination`) instead of two different sets. No change in the build, the split or any result file (`split_summary.json` byte-identical), so build / audit stay v1.1.7. EDA period results (computed with the start-year rule) keep their values under labels shifted by one year (shares and rates of table 3.3 checked); performance by period is reported by `anchor_year_group`, which is exact | outline M10; `build_change_requests.md` BCR-6 |
| 2026-10-18 | **Text features F1 to F5 implemented (M9), provisional:** `src/addenda/sections.py` (`SECTIONS_VERSION = "C3-v1"`), `src/addenda/text_features.py` (`TEXT_FEATURES_VERSION = "F2-F5-v1"`), `src/addenda/relative_length.py` (`RELATIVE_LENGTH_VERSION = "F1-v1"`), `src/addenda/small_cells.py`, run by `scripts/08_text_features.py` with `--text-rule R1` (main) or `R2` (sensitivity) and `--compare`. Fixed patterns copied from the EDA; the only learned object is the F1 lookup, fitted on train reports (addendum-only excluded) and applied unchanged to all splits. Output files carry the text rule, the rules version and a provisional flag (outline 9.2, 9.3). F5 flags are predictors only under `has_addendum`, with an ablation, never under c3 (outline 9.5). Summaries in `results/` are aggregates with cells below 10 hidden and not derivable (each group of cells that add up to the total is published once, small cells are pooled, sums of pooled cells are not shown); R1 and R2 counts are not published side by side. Decision C3 itself is still pending; manual validation of the extraction: `tools/c3_validation_sample.py` | outline M9; decision record C3 sections 9 and 10; handover section 2b |
| 2026-10-18 | **Disclosure added (ground rule 2):** the validation split was used once, for the length-leakage probe (`scripts/05_length_leakage_probe.py`); the result was not used to choose between R1 and R2. The probe, its decision record and its result file were removed (commit `f089df1`, history at `0ccdacd`); the question is answered on train by `scripts/04_clean_qa.py`. Written down in the handover, section 1 | handover section 1 (ground rules) |
| 2026-10-18 | **Manual validation of the section extraction (C3): acceptance rule fixed before the sample was drawn and before any rating was read.** Random sample of 150 train reports (rule R1, addendum-only excluded, seed 20261018), one reader, four questions. Rule: the lower end of the 95 % Wilson interval of the share rated yes is at least 0.90 for the headers question and for the impression question on the random sample (not-applicable answers left out of the denominator; 143 of 150 yes). The five targeted strata (5 reports each) do not enter the rule. The result is reported as true / false in `results/c3_validation.json`. Written down in decision record C3, section 10 | handover section 1 (ground rule 8); decision record C3 section 10 |
| 2026-10-19 | **Reading guide of the C3 manual validation recorded** (decision record C3, section 10.1): final version and the dated history of its refinements during the reading (the last, at 01:20, replaced the instruction that an exam title introducing the findings counts as the findings header by a rule based on the words of the label). The acceptance rule of 2026-10-18 is unchanged. Written before the analysis was run | decision record C3 section 10.1 |
| 2026-10-19 | **Decision record C1 brought in line with the decision on the main text rule** (M2, decision summary of 2026-10-17: R1 main rule, R2 sensitivity analysis, final once the second reviewer's agreement is known). Section 11 of the record filled from that summary, with an update notice at the top; the status line, section 4 and open question 1 point to it. The specification now names R1 as the main rule (text-cleaning line and open-items list). The parts of the record that describe the earlier proposal (R2 primary) stay unchanged as history. Documentation only; no number or code changed | decision record C1 section 11 |
| 2026-10-19 | **Manual validation of the section extraction (C3): result.** Analysis run once, after the acceptance rule of 2026-10-18 and the reading guide were written and pushed. Random sample of 150 train reports, reader 1: both statements of the rule are true (headers and impression, lower end of the 95 % Wilson interval at least 0.90), so C3-v1 is kept as described in the record. Findings, not part of the rule: 98 yes, 22 no, 30 not applicable (81.7 % of the rated, 95 % interval 73.8 to 87.6 %). `results/c3_validation.json` added; one design parameter allowed in the small-cell test. Section 8 of the record stays pending; the text-feature files stay provisional | decision record C3 section 10.2; results/c3_validation.json |
| 2026-10-19 | **Additional analysis tool for the C3 manual validation added** (`tools/c3_validation_notes.py` and its tests). It counts the words of the reader's notes (the vocabulary of decision record C3, section 10.1) and recomputes the acceptance statement for the headers question under the stricter reading (reports with the note "title as findings" counted as no). Exploratory and written after the result was known; it does not change the acceptance rule or the result. Counts of 1 to 9 are hidden in the output; exact numbers and review ids stay in a local file, notes are never printed or written | decision record C3 section 10.1; tools/c3_validation_notes.py |
| 2026-10-19 | **Manual validation of the section extraction (C3): additional analysis of the reader's notes (exploratory, after the result was known).** 19 of the 22 findings errors of the random sample carry the note word sub header: a sub-heading inside the findings ends the section, because any header ends a section. Counting the reports noted as exam title introducing the findings (fewer than 10) as no on the headers question, the headers statement would be false; it is true under the final guide used for the rule. Both readings are reported; the acceptance rule and its result (10.2) are unchanged. Options for the team listed, none decided | decision record C3 section 10.3; tools/c3_validation_notes.py |
| 2026-10-19 | **Findings-cut count tool added** (`tools/c3_findings_cut_count.py` and its tests). Descriptive tool for the question raised by the manual validation (decision record C3, section 10.3): on all train reports (addendum-only excluded, one text rule) it counts how often the findings end at a header that is not a canonical section (cut inside: a canonical header follows later; cut trailing: none follows), the labels of those headers (only above a threshold), the share of the text after the cut, and the same for the reports whose model input is the findings. With the reader's file it crosses the indicator with the reader's answer on the random sample. It does not change the parser, uses no outcome and no addendum text, and a cut is an indicator and not an error rate. Output: aggregates only, counts of 1 to 9 hidden (small cells of a breakdown pooled); exact numbers, all labels and review ids stay in a local file | decision record C3 section 10.3; tools/c3_findings_cut_count.py |
| 2026-10-19 | **Findings-cut count tool, version 0.2.0** (`tools/c3_findings_cut_count.py` and its tests, replacing version 0.1.0). The first count with version 0.1.0 on the train reports showed a blind spot: a findings header with no text (typically directly followed by a sub-heading, which ends the section) was counted among the reports without a findings header. Version 0.2.0 puts these reports in a group of their own and describes it (what follows the findings header, the labels of the headers that follow, the model input of these reports), shows the three group sizes as one breakdown, and tightens the small-cell rule for the crossing with the reader (when the hidden cells of a column add up to less than 10, the smallest other non-zero cell is hidden too). Same scope and same purpose: the parser is not changed, no outcome and no addendum text is used, and a cut or an empty section is an indicator and not an error rate. Output: aggregates only, counts of 1 to 9 hidden; exact numbers, all labels and review ids stay in a local file | decision record C3 section 10.3; tools/c3_findings_cut_count.py |
| 2026-10-19 | **Manual validation of the section extraction (C3): count of the findings cut in all train reports (descriptive, after the result was known).** Of 1,604,666 train reports, 136,058 (8.5 %) have a findings header without text (99.9 % followed by a sub-heading) and 55,788 (3.5 %) have findings cut inside; the findings are the model input in 104,293 reports (6.5 %) and 1.4 % of those are cut. The model input would change for at most 2,725 reports (0.17 %) if the parser kept the findings across a sub-heading; the structure features count header presence and are not affected. All reports of the random sample with a findings header and no text are rated no by the reader. The acceptance rule and its result (10.2) are unchanged; the options for the team (10.3) stand, none decided | decision record C3 section 10.4; tools/c3_findings_cut_count.py |
| 2026-10-19 | **Data-quality log and handover: answers to open checks that the repository already held.** H4 closed: announced markers +50 and any marker +45 against the EDA, tolerance 642 reports, inside it (cause not tested directly). G22: the prevalence of the cohort is 1.11 % with or without the 14 addendum-only reports. F1: definition compared with EDA 9.1 (same reference and cut points; the pipeline uses the modality median for strata under 50 reports, 0.7 % of the reports; the EDA printed no shares). H3: pointer to the count of the cut and empty findings (C3 record 10.4). No code, test or result changes | data_quality_log.md H3, H4, G22; data_preparation_handover.md F1 |
| 2026-10-19 | **Decision C3 (section extraction) recorded: accepted as implemented in C3-v1.** The proposal of the decision record is kept and the parser is not changed. The limits found in the manual validation (headers statement under the two readings of an exam title, findings incomplete in about 12 % of the train reports by the indicators, model input affected in at most 0.17 %) are described with the numbers of record sections 10.2 to 10.4. The comparison of section-based input with the full text stays as the sensitivity analysis. The text-derived features stay `provisional` until the cleaning rule (C1) is final. No code, test or result changes | decision record C3 sections 7 and 8; confirmed on 2026-10-19 |
