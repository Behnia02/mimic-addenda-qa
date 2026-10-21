# EDA → Data Preparation: handover protocol

**Purpose:** how findings from the EDA are handed to the data cleaning / quality team, so that every cleaning step is decided correctly (without leakage) and implemented identically for everyone.
**Related documents:** `docs/analysis_specification.md` (frozen decisions), `docs/data_quality/data_quality_log.md` (quality log, leakage list), `docs/modality_mapping_rules.md`.

---

## 1. Ground rules (apply to every cleaning step)

1. **Decide on train, apply to all.** The EDA looks only at the training split. Every cleaning rule is *chosen* on train and then *applied* identically to train, validation and test.
2. **Validation and test are never inspected** to design, check or tune a cleaning rule — no looking at their texts, counts or distributions.
3. **Cleaning happens once, on the whole dataset.** The cleaning script runs over `dataset.parquet` (all splits); the split stays a separate assignment (`subject_split.parquet`). Never clean one split on its own.
4. **Rules are fixed, not learned.** A cleaning rule must not depend on data statistics (e.g. "drop the 1 % longest reports" computed on the full data). If a threshold is needed, it is computed on train and then written down as a fixed number.
5. **One implementation.** Each rule lives in one place (a function in `src/addenda/` or one preparation script). Notebooks and models import it; nobody re-implements a rule in a notebook.
6. **Freeze before the test set is used.** Once the final model is evaluated on test, no cleaning rule changes any more. A later change means a new, documented analysis version.
7. **Deployment logic.** A rule is only valid if it could also be applied to a new report at the moment it is written (e.g. removing text that is added later is fine; using information from the future is not).
8. **Everything documented.** Every decision gets a decision record (§3) and an entry in the change log of the analysis specification.

**Disclosed exception to ground rule 2.** The validation split was used once, for a length-leakage probe (`scripts/05_length_leakage_probe.py`, with its decision record `decision_record_C1_length_leakage_probe.md` and `results/length_leakage_probe.json`). The probe asked whether the cleaning makes report length reveal the outcome. Its result was context only: it was not used to choose between R1 and R2 and not to change any rule. The probe was removed on 2026-10-18 (commit `f089df1`; the files are in the history at `0ccdacd`). The same question is answered on train by `scripts/04_clean_qa.py` (length quantiles before and after cleaning, by outcome; `results/cleaning_qa.json`).

**Amendment of ground rule 2 (2026-10-19).** Outcome counts per partition (type A, c1 and `has_addendum` in train / validation / test) are allowed as split diagnostics: aggregates only, cells below 10 pooled, and never a reason to change a frozen rule. They are reported by the audit script and checked in decision record C7, section 7. Disclosure: the type A and c1 counts were first computed in build / audit v1.1.6 (2026-10-14), after the type-A pattern of decision record C7, section 5.1 (written from the training split, EDA 2.2g) had been implemented as `C7-v1`; the pattern has not changed since. The counts of `has_addendum` are part of the split audit (specification, section 7). Type A is 20.7 / 20.3 / 20.8 % of the addenda in train / validation / test. The texts of validation and test are still never read.

---

## 2. Current cleaning tasks

| # | Task | Source | Status | Decided by |
|---|---|---|---|---|
| C1 | **Inline addenda in the report text** — rule **R2**: cut at plain the ADDENDUM header followed by a colon and "ADDENDUM AT ATTENDING REVIEW" headers (wrapping-safe), drop references to an existing addendum, keep announcements, flag + exclude 14 addendum-only reports; Unicode whitespace normalisation; R1 (keep attending-review blocks) as sensitivity analysis | DU 7.3, 7.4; EDA 5.1–5.6, 7.3b–7.3d; log A5, A6, G18–G22, G26 | **decided:** R1 main rule, R2 sensitivity analysis (decision summary of 2026-10-17; the R2-primary wording in this row is the proposal of the hand-over); version C1-v2.3, taken as final for the features on 2026-10-20 (decision log, decision A); decision record `decision_record_C1_inline_addenda.md`, section 11 | EDA team → team |
| C2 | Very short reports (< 20 words, 6,217 full / 4,320 train) — keep and flag, or exclude? | DU 7.1; EDA 6.3–6.3b | **decided 2026-10-21: keep + flag**, `short_report` descriptive only (no fragments / templates found; breast US short reports refer to a combined mammography report; unplanned O/E 1.36); decision record `decision_record_C2_short_reports.md` | EDA team → team |
| C3 | Section extraction (IMPRESSION / FINDINGS / COMPARISON …) with normalised header variants — upper-case label + colon at line start (wrapping-robust), fixed variant list; fallback FINDINGS / full text without IMPRESSION; core-section count for weak structure; run after C1 | DU 7.2; EDA 6.4–6.4d | **accepted 2026-10-19** (kept as implemented in C3-v1); decision record `decision_record_C3_section_extraction.md`, section 8 | EDA team → team |
| C4 | Hidden missing values in fairness attributes ("?", "UNKNOWN", "OTHER") | DU 6.2 | done in build (recoded) — `language` "?" → `unknown` since build v1.1.5 (log G7, BCR-1) | cleaning team |
| C5 | Modality grouping of exam names | DU 3.3 | done — two reviews, `config/modality_map.json` merged | team |
| C6 | Billing modifier without leading "-" ("79 UNRELATED …", 17 reports) | modality review | **not done:** the build is frozen in `data-v1.0`; documented limitation (17 reports; BCR-7, decision log 2026-10-21) | cleaning team |
| C7 | **Outcome definition — planned vs unplanned addenda**: type-A pathology correlations (AR text, 20.7 % of positives) → c1; additionally planned markers in the report (announcement, comparison not possible at signing, BI-RADS 0, prior-film retrieval; 9.4 % of unplanned positives) → c3 | EDA 2.2–2.4, 5.3b–5.4, 6.5, 7.3–7.4; log G14, G15, G20, G24, G25 | **reference outcome `has_addendum`, c1 and c3 exploratory** (decided 2026-10-19); type A and c1 in the build (v1.1.6); c3 written by `scripts/10_c3_outcome.py` since 2026-10-20 (train 12,846 positives); audit design and tools: decision record `decision_record_C7_outcome_definition.md`, section 8.1 | whole team |

### 2b. Feature construction tasks (from EDA 9.4)

Implemented once in `src/addenda/`, run over all splits after C1 / C3 (and C7 for F5); train-derived lookups computed on the training split only and stored as fixed values (ground rule 4).

| # | Task | Rule source | Acceptance checks (training split) |
|---|---|---|---|
| F1 | **Relative length** = log(1 + words of `text_clean`) minus the **train** median of the same main exam × exam lines; fallback: modality median, then overall median | EDA 6.2, 9.1 | lookup table stored (no validation / test data used); share "much longer" (> +0.5) and "much shorter" (< −0.5) as in EDA 9.1. Implemented: `src/addenda/relative_length.py` (`RELATIVE_LENGTH_VERSION = "F1-v1"`), run by `scripts/08_text_features.py`; the lookup is fitted on train reports only (addendum-only reports excluded), a main exam × lines stratum needs at least 50 reports, otherwise the modality median (also at least 50), then the overall median; stored as a local JSON (`relative_length_lookup_<rule>.json`, aggregates only); column `rel_length_source` says which level was used. The shares are reported in the summary. Checked on 2026-10-19 against the EDA notebook (`03_eda_Combination.ipynb`, 9.1): same reference (main exam × lines group) and same cut points (−0.5, −0.15, 0.15, 0.5). One difference: the notebook uses the median of the stratum whatever its size, the pipeline falls back to the modality median for strata with fewer than 50 reports (11,586 reports, 0.7 % of the train reports), so a recomputation in the notebook can differ by up to 0.7 points in the shares. The notebook prints no shares of the groups, so there is no EDA reference value to compare with |
| F2 | **Number of core sections** (impression, findings, indication/history, comparison, technique; fixed label list) and `weak_struct` = ≤ 1 | EDA 6.4b, C3 | `weak_struct` ≈ 65,455 reports (4.1 %). Implemented: `src/addenda/sections.py` (`SECTIONS_VERSION = "C3-v1"`) and `src/addenda/text_features.py` (`TEXT_FEATURES_VERSION = "F2-F5-v2"` since 2026-10-20, final; `F2-F5-v1` before); columns `n_core_sections`, `weak_struct`, `impression_missing`, `section_input_source`; compared with the EDA value in `acceptance_vs_eda` of the summary (tolerances fixed before the run) |
| F3 | **Comparison category** from the COMPARISON(S) section: pending / outside / none / prior referenced / empty / no section (fixed patterns, priority order) | EDA 6.5 | pending 4,016; none 326,952; prior referenced 808,654. Implemented: column `comparison_category` (pending, outside, none, prior_referenced, empty_section, no_section); first COMPARISON header only, text cut at 300 characters, priority pending, outside, none, prior referenced; patterns copied from EDA 6.5 |
| F4 | **Six language-family flags** (recommendation, preliminary read, hedging, technical limitation, clinical correlation, communication; fixed patterns) | EDA 7.1 | shares 12.0 / 1.3 / 17.4 / 11.9 / 2.0 / 6.6 %. Implemented: columns `lang_recommendation`, `lang_preliminary_read`, `lang_hedging`, `lang_technical_limitation`, `lang_clinical_correlation`, `lang_communication` and `n_language_families`; patterns copied verbatim from EDA 7.1, ASCII word boundaries as in the EDA engine, no negation handling by design; the summary measures phrases that a line break or "follow up" written as two words hides (reported, not corrected) |
| F5 | **Planned-marker flags**: announcement (C1 future/conditional pattern), comparison pending (= F3 pending), BI-RADS 0 / incomplete, prior-film retrieval | EDA 5.3d, 6.5, 7.3b; C7 §5.1 | 9,932 reports with ≥ 1 marker. Implemented: columns `marker_announced`, `marker_comparison_pending` (= F3 pending), `marker_birads0`, `marker_prior_retrieval`, `marker_any`; the announcement rule of C7 section 5.1 is applied to the cleaned text (a sentence with the addendum stem and a future or conditional word), without the EDA priority "header, reference, announcement", so the count can differ slightly from the EDA value (tolerance 0.04 % of the train reports). Since `F2-F5-v2` (2026-10-20) the "ADDENDUM AT ATTENDING REVIEW" header that R1 keeps is not an announcement; full run (train, R1): `marker_announced` 2,615, `marker_any` 9,952 (EDA 2,590 and 9,932; data-quality log H4). Use as predictors only under `has_addendum` and c1, each with the ablation of the specification, §3.1; never under c3 |
| F6 | **Time block** from `exam_hour`: late night 23–02, early morning 03–06, day 07–15, evening 16–22 | EDA 3.2 | Implemented: `time_block()` in `src/addenda/features.py` (`FEATURES_VERSION`, currently `"F6-F7-v1"`), tests in `tests/test_features.py`; every hour 0–23 maps to exactly one block; no training statistics involved; checked on the real dataset with `tools/verify_f6_f7.py` (no missing values, all four blocks occur); written for every report by `scripts/09_time_features.py` (column `time_block` of `<processed>/time_features.parquet`, a local file; summary `results/time_features_summary.json`, train split only; closing check in `build_change_requests.md`, run on the real data on 2026-10-19 with all expected values); final, not provisional |
| F7 | **Number of previous reports** of the same patient (strictly earlier `charttime`; ties are simultaneous; first report = 0) | EDA 3.4b, G16 | Implemented: `previous_report_count()` in `src/addenda/features.py` (`FEATURES_VERSION = "F6-F7-v1"`), tests in `tests/test_features.py`; no outcome, text or split used; optional candidate feature (K5); caveats: left truncation of the history (G16); the order uses the exam time (`charttime`), not the signing time, so for exams close in time the count can include a report that was signed later (not related to the outcome; its size is not measured); checked on the real dataset with `tools/verify_f6_f7.py`: c1 rate by number of previous reports (train) 1.10 / 1.06 / 0.90 / 0.78 / 0.70 % for 0 / 1–3 / 4–10 / 11–25 / > 25, identical to EDA G16; written for every report by `scripts/09_time_features.py` (column `n_prior_reports`, same file as F6), computed over all reports of each patient in the dataset, which are all in one split; not part of the build (BCR-5); the groups of the summary are defined once in `addenda.features`; closing check run on the real data on 2026-10-19 (all expected values); under the broader outcome has_addendum the rate by group is not monotone (log G16), so, by the decision of 2026-10-19, the models use the five fixed groups and F7 stays only if the ablation of the analysis specification §3.1 supports it (grouped cross-validation on the training split since 2026-10-20; the validation split is not used to select features); the shape is described, not a gate |

All counts refer to the training split with 14 addendum-only reports excluded and the C1 rule R1 (C1-v2.3); small deviations under R2 are expected (attending-review blocks removed).

**Running the feature step.** After `03_clean_text.py` (and `04_clean_qa.py`): `python scripts/08_text_features.py --workers 4` computes F1 to F5 for rule R1 (main analysis); `--text-rule R2` does the same for the sensitivity analysis (needs `text_clean_R2.parquet`); `--compare` compares the two. Outputs: `<processed>/text_features_<rule>.parquet` (one row per report, no text, no split, no outcome; provenance columns `text_rule`, `rules_version`, `sections_version`, `text_features_version`, `relative_length_version`, `provisional`), the F1 lookup (local JSON), and in `results/` the summaries `text_features_summary.json` (R1: aggregates, comparison with the EDA values, cells below 10 hidden), `text_features_summary_R2.json` (R2: provenance and integrity checks only, no feature counts) and `text_features_r1_vs_r2.json` (number of train reports whose value differs between R1 and R2, out of the train reports whose cleaned text differs between the two rules: 149 on 2026-10-20; a change in a report whose cleaned text is the same stops the run; the earlier tolerance of 0.02 % was removed because it could never fail). The R1 and R2 feature counts are not published side by side, because their difference could reveal a small cell. The text-derived features are final since 2026-10-20 (`F2-F5-v2`, `provisional` = 0; decision log, decision A). F5 flags are predictors only under `has_addendum` and c1, each with the ablation of the specification §3.1, and never under c3. The sections are validated by hand with `tools/c3_validation_sample.py` (C3 record, section 10).

**Running the c3 step.** After the feature step: `python scripts/10_c3_outcome.py` writes the c3 outcome for rule R1 (`<processed>/outcome_c3_R1.parquet`, local; `results/c3_outcome_summary.json`), `--text-rule R2` the same for the sensitivity analysis (summary without counts). c3 = c1 and `marker_any` = 0; acceptance check against the EDA (12,850 ± 100); train 12,846 on 2026-10-20.

Items already handled in the build (age cap, main exam, joins, recodes) are documented in the build change notes and are not repeated here. Build fixes found in the EDA are collected in `build_change_requests.md`.

---

## 3. Decision record (one per cleaning decision)

Copy this block for every decision the EDA hands over.

```markdown
### Decision C<number>: <short title>

- **Problem:** what was found (with chapter reference, e.g. DU 7.4 / EDA 4.2)
- **Evidence (train split only):** aggregate numbers that support the decision
- **Options considered:** A / B / C with pros and cons
- **Decision:** the chosen option, stated as an exact rule
  (e.g. regular expression, threshold as a fixed number, list of values)
- **Applies to:** all splits (train, validation, test) — always
- **Implementation:** function / script and where it lives
- **Acceptance checks:** what the cleaning script must verify afterwards
  (e.g. "row count unchanged", "0 remaining plain headers")
- **Expected effect:** e.g. number of reports changed on train (aggregate)
- **Sensitivity analysis:** how the effect of this rule is tested later (if applicable)
- **Decided on / by:** date, names
```

---

## 4. Example: the handover for C1 (inline addenda)

> **Superseded by the actual decision record** `decision_record_C1_inline_addenda.md`. The illustrative rule originally given here (truncate at `^[ \t]*ADDENDUM\b`, remove every "addendum" mention, check "0 remaining matches") turned out to be wrong in EDA Chapter 5: the line-start regex fires on hard-wrapped sentences (G18), and removing every mention deletes legitimate announcements written at signing (G20). The structure of the handover below still applies.

What the EDA team delivers to the cleaning team:

1. **Comparison on train** of the candidate rules — per rule: number of reports changed, number of reports that would become empty or very short, share of positives vs negatives affected, and how much of the "addendum" signal remains afterwards.
2. **Local spot checks** (train only, not shared) of a sample of affected reports per rule, described in words.
3. **One chosen rule**, written as an exact specification (regular expressions, order of steps, fixed thresholds).
4. **Acceptance checks** for the script: row count unchanged; changed reports on train identical to the EDA; on full data ≈ the number found on train × (all reports / train reports).

What the cleaning team does:

1. Implements the rule once (`src/addenda/text.py` or a preparation script).
2. Runs it over the **whole** dataset → `text_clean` for all splits.
3. Runs the acceptance checks and writes an aggregate summary (JSON) to `results/`.
4. Adds the decision to the change log of the analysis specification.
