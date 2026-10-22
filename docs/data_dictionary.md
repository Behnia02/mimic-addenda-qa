# Data dictionary

Columns of the analytical dataset and of the feature files. All files stay in the local processed folder; none of them is in
the repository. The column list, the types and the roles in the first part are taken from `scripts/01_build_dataset.py`
(`OUTPUT_COLUMNS`, the type lists and `COLUMN_ROLES`); `tests/test_column_roles.py` checks that this document lists every
column with the role used in the code, and that section 2 lists every column of the feature files written by
`08_text_features.py`, `09_time_features.py` and `10_c3_outcome.py` (except `note_id` and the provenance columns).

Roles (analysis specification, section 3): **key**, **outcome**, **outcome (sensitivity)**, **feature** (may enter a model),
**sensitivity only**, **fairness only**, **descriptive only** and **excluded** (never a model input).

## 1. Analytical dataset (`dataset.parquet`, 54 columns, one row per original report)

### Identifiers and outcomes

| Column | Type | Role | Meaning |
|---|---|---|---|
| `note_id` | string | key | Identifier of the original report (note type RR). One row per original report. |
| `subject_id` | string | key | Patient identifier. All splits are made by this column. |
| `hadm_id` | string | key | Hospital admission identifier written on the report. Missing when the report is not linked to a hospital stay. |
| `charttime` | datetime | excluded | Date-shifted time of the report. MIMIC shifts dates per patient, so only differences and the hour of the day are meaningful, not the calendar date. |
| `text` | string | excluded | Raw text of the original report as in MIMIC. It can contain addendum content written inside the report, so a cleaned text (`text_clean`, see below) is the only text used for modelling. |
| `has_addendum` | int8 | outcome | Reference outcome. 1 if at least one validated addendum is linked to the report (`n_addenda` > 0), else 0. |
| `n_addenda` | int16 | excluded | Number of validated addenda linked to the report. |
| `addendum_pathology_correlation` | int8 | excluded | Type-A flag of the frozen rule `C7-v1` (decision record C7, section 5.1): 1 if the linked addendum text matches the rule, else 0 (also 0 without an addendum). Derived from the addendum text, so it is descriptive and audit-only and never a model input. |
| `has_unplanned_addendum` | int8 | outcome (sensitivity) | Outcome c1: 1 if the report has an addendum and the addendum is not type A, else 0. A candidate classification, exploratory until the manual audit. |

### Exam metadata

Source: the radiology detail table. A report can have several exam lines. A line is a billing modifier if its name starts with `-` followed by a word, a sedation line if the name contains SEDATION, a de-identified line if the name consists only of underscores, and a regular exam line otherwise.

| Column | Type | Role | Meaning |
|---|---|---|---|
| `exam_name_line1` | string | excluded | Name of the first exam line of any kind. |
| `exam_code_line1` | string | excluded | Code of the same first line. |
| `exam_names_all` | string | excluded | Distinct exam names of all lines, in order, joined with ` | `. |
| `exam_codes_all` | string | excluded | Distinct exam codes of all lines, in order, joined with ` | `. |
| `main_exam_name` | string | feature | Name of the first regular exam line. `unknown` if the report has no regular exam line. |
| `main_exam_code` | string | excluded | Catalogue code of the same line (missing if there is none). Not used: `main_exam_name` is the feature. |
| `main_exam_unknown` | int8 | feature | 1 if the report has no regular exam line, else 0. |
| `modality_group` | string | feature | Group of `main_exam_name` from the reviewed mapping `config/modality_map.json` (xray, ct, mr, ultrasound, mammography, fluoroscopy, nuclear_medicine, intervention, other, unknown); see `docs/modality_mapping_rules.md`. If the reviewed mapping is absent, the build writes a rule-based draft and moves `modality_group` and `interventional` to descriptive only. |
| `n_exam_lines` | int32 | excluded | Number of exam lines of any kind. |
| `n_regular_exam_lines` | int32 | feature | Number of regular exam lines. |
| `n_exam_codes_unique` | int32 | excluded | Number of distinct exam codes. |
| `combined_exam` | int8 | feature | 1 if the report has two or more regular exam lines, else 0. |
| `interventional` | int8 | feature | 1 if `modality_group` is `intervention`, else 0. |
| `has_billing_modifier` | int8 | excluded | 1 if at least one line is a billing modifier, else 0. |
| `has_sedation_line` | int8 | excluded | 1 if at least one line is a sedation line, else 0. |
| `has_exam_name` | int8 | excluded | 1 if the report has exam lines at all, else 0 (then `main_exam_name` and `modality_group` are `unknown`). |
| `cpt_code_primary` | string | excluded | First CPT code row of the report. Kept for documentation; the time at which a CPT code is assigned is unknown. |
| `cpt_codes_all` | string | excluded | Distinct CPT codes joined with ` | `. |
| `n_cpt_code_rows` | int32 | excluded | Number of CPT code rows. |
| `has_cpt` | int8 | excluded | 1 if the report has at least one CPT code row, else 0. |

### Patient and time

Source: the patients table and `charttime`. MIMIC de-identification shifts each patient to an anchor year inside a three-year group.

| Column | Type | Role | Meaning |
|---|---|---|---|
| `gender` | string | fairness only | Gender as recorded in the patients table. |
| `anchor_year_group` | string | descriptive only | Three-year group of the patient's anchor year (for example `2014 - 2016`). |
| `age_at_report` | Int16 | feature | `anchor_age` + (year of `charttime` - `anchor_year`), capped at 91 (the MIMIC age cap). Negative values become missing. |
| `years_from_anchor` | Int16 | descriptive only | Year of `charttime` minus `anchor_year`. |
| `approx_exam_year` | Int16 | descriptive only | Approximate calendar year of the exam: midpoint of the anchor year group plus `years_from_anchor`. Accurate to about one year. The period variable of the audit and of the temporal summaries is built from it (`addenda.periods`). |
| `exam_hour` | Int8 | feature | Hour of `charttime` (0 to 23). The hour of the day is kept by the date shifting. |
| `exam_weekday` | Int8 | excluded | Day of the week of `charttime` (0 = Monday). Date shifting does not keep the real weekday, so it is not used. |

### Care setting at the time of the exam

Source: the admissions table, joined by `hadm_id`. Reports without `hadm_id` get `no_admission` in the grouped columns below; the raw columns `admission_type`, `language` and `race` are then missing.

| Column | Type | Role | Meaning |
|---|---|---|---|
| `has_hadm_id` | int8 | sensitivity only | 1 if `hadm_id` is present, else 0. |
| `exam_during_stay` | int8 | sensitivity only | 1 if `charttime` lies between admission and discharge time, else 0. |
| `exam_in_ed` | int8 | sensitivity only | 1 if `charttime` lies between ED registration and ED out time, else 0. |
| `has_ed_timestamps` | int8 | sensitivity only | 1 if both ED timestamps are present, else 0. |
| `exam_before_admission` | int8 | sensitivity only | 1 if `charttime` is before the admission time, else 0. |
| `exam_within_24h_before_admission` | int8 | sensitivity only | 1 if the admission time is 0 to 24 hours after `charttime`, else 0. |
| `admission_type` | string | excluded | Admission type as recorded. Excluded: the grouped version is used. |
| `admission_type_group` | string | sensitivity only | Admission type grouped as emergency, urgent, elective_surgical, observation or other; `no_admission` without an admission. |
| `admission_location` | string | sensitivity only | Admission location as recorded; `unknown` if not available; `no_admission` without an admission. |
| `insurance` | string | fairness only | Insurance as recorded; `unknown` if missing; `no_admission` without an admission. |
| `language` | string | excluded | Language as recorded. Excluded: the grouped version is used. |
| `language_group` | string | fairness only | `english`, `unknown` (recorded as `?`; since build v1.1.5, BCR-1) or `no_admission`. MIMIC-IV v2.2 records no other language, so language is descriptive only, not a fairness group (decision M4). |
| `marital_status` | string | fairness only | Marital status as recorded; `unknown` if missing; `no_admission` without an admission. |
| `race` | string | excluded | Race as recorded. Excluded: the grouped version is used. |
| `race_group` | string | fairness only | Race of the report's own stay, grouped as white, black, hispanic, asian, other or unknown; `no_admission` without an admission. The fairness evaluation uses the hybrid definition built from it (`race_group_def` of `fairness_groups.parquet`, section 2; decision M4). |

### Raw text length

Computed on the raw text, before cleaning. They are recalculated on the cleaned text in the text feature file.

| Column | Type | Role | Meaning |
|---|---|---|---|
| `text_n_chars` | int32 | descriptive only | Number of characters of `text`. |
| `text_n_words` | int32 | descriptive only | Number of whitespace-separated words of `text`. |
| `short_report` | int8 | descriptive only | 1 if `text_n_words` is below 20, else 0. Kept in the cohort (decision C2, option b). Short breast-ultrasound reports usually refer to a combined mammography report, where the findings are written; short X-ray reports are mostly genuine one-sentence reports. Computed on the raw text; the count on the cleaned text is the same except for the 14 addendum-only reports, which are excluded (4,334 = 4,320 + 14 on train). Used for subgroup reporting and the sensitivity analysis without short reports, not as a model input (it overlaps with the relative length F1). |

## 2. Feature files (one row per report, no text, no split, no outcome)

These files are written by the feature scripts and joined to the dataset by `note_id`. They are descriptive notes on what each
column means; their definitions are in the modules named below.

### Cleaned text (`text_clean.parquet`, `text_clean_R2.parquet`; script `03_clean_text.py`)

`text_clean` (report text after the cleaning rule of decision C1, R1 main and R2 sensitivity), `addendum_only_report`,
`text_n_words_clean`, `rules_version` and `cleaning_rule`. The only text used for modelling. Rules: `docs/text_cleaning_rules.md`.

### Text features (`text_features_R1.parquet`, `text_features_R2.parquet`; script `08_text_features.py`, modules `addenda.text_features`, `addenda.sections`, `addenda.relative_length`)

Final since 2026-10-20 (`F2-F5-v2`, `provisional` = 0; decision log, decision A). They carry `text_rule`,
`rules_version`, `sections_version`, `text_features_version`, `relative_length_version` and `provisional`. The models
choose among them by the rules of the analysis specification, section 3.

| Column | Meaning |
|---|---|
| `n_core_sections` | Number of the five core sections found (impression, findings, indication or history, comparison, technique). |
| `weak_struct` | 1 if at most one core section is found. |
| `impression_missing` | 1 if the report has no impression section. |
| `section_input_source` | Part of the report used as model input: `impression`, `findings` or `full`, in this order of preference. |
| `comparison_category` | Category of the comparison section: `no_section`, `empty_section`, `pending`, `outside`, `none` or `prior_referenced`. |
| `lang_recommendation`, `lang_preliminary_read`, `lang_hedging`, `lang_technical_limitation`, `lang_clinical_correlation`, `lang_communication` | 1 if a pattern of the language family occurs in the cleaned text. Fixed patterns; negation is not handled. |
| `n_language_families` | Number of language families present. |
| `marker_announced`, `marker_comparison_pending`, `marker_birads0`, `marker_prior_retrieval`, `marker_any` | Planned-marker flags (F5): announced addendum, comparison pending, BI-RADS 0 or incomplete, prior-film retrieval, and any of them. The "ADDENDUM AT ATTENDING REVIEW" header that rule R1 keeps is not an announcement (`F2-F5-v2`). They define outcome c3, so they are never predictors under c3; under `has_addendum` and c1 they enter a model only with an ablation (analysis specification, section 3.1; decision log, decision E). |
| `rel_log_length` | log(1 + words of the cleaned text) minus the train median for the same main exam and exam-line group (fallback: modality group, then overall). The lookup is fitted on the training split only. |
| `rel_length_source` | Level of the median used: `exam_lines`, `modality` or `overall`. |

### Time features (`time_features.parquet`; script `09_time_features.py`, module `addenda.features`)

| Column | Meaning |
|---|---|
| `features_version` | Version of the rules. |
| `time_block` | Block of `exam_hour`: `late_night` (23 to 2), `early_morning` (3 to 6), `day` (7 to 15) or `evening` (16 to 22). |
| `n_prior_reports` | F7: number of reports of the same patient with a strictly earlier `charttime` (ties are simultaneous; first report = 0). History before MIMIC or outside this hospital is unknown (left truncation). Candidate feature, encoded as the five fixed groups of `prior_report_group()` (0 / 1-3 / 4-10 / 11-25 / > 25); it enters a model only by the entry rule of the analysis specification, section 3.1 (ablation in grouped cross-validation on the training split). |

### Outcome c3 (`outcome_c3_R1.parquet`, `outcome_c3_R2.parquet`; script `10_c3_outcome.py`, module `addenda.outcomes`)

One row per report. Provenance columns `text_rule`, `rules_version`, `text_features_version`, `outcomes_version` and
`c3_outcome_version`. The R1 file is the c3 outcome of the analysis; the R2 file is for the sensitivity analysis of the
cleaning rule.

| Column | Meaning |
|---|---|
| `has_unannounced_unplanned_addendum` | Outcome c3: 1 if `has_unplanned_addendum` (c1) = 1 and `marker_any` = 0 in the cleaned text of the same rule, else 0. Exploratory, reported alongside the reference outcome (decision record C7). Train, rule R1: 12,846 positives (0.801 %), EDA 12,850. Never a predictor. |

### Fairness groups (`fairness_groups.parquet`; script `06_privacy_fairness_checks.py`, module `addenda.fairness_groups`)

One row per report of all splits, local only. Version column `fairness_groups_version` (`M4-v1`). Decision M4 (decision log,
2026-10-21). **Fairness only: never joined into a model input.** Written by `python scripts/06_privacy_fairness_checks.py
--groups-only` (no text is read) and by every full run of the script.

| Column | Meaning |
|---|---|
| `race_group_def` | Hybrid race group: the report's own stay if informative, else the patient's most frequent informative value over all admissions (ties: latest admission), else `not_recorded`. The fallback also uses admissions after the report, which is acceptable for evaluation only. |
| `language_group_def` | Same hybrid rule for language (`english` or `not_recorded`); descriptive only. |
| `age_group` | EDA age groups of `age_at_report`: 17-29, 30-44, 45-59, 60-69, 70-79, 80+. |
| `gender` | As recorded; `not_recorded` if missing. |
| `insurance`, `marital_status` | Value of the report's own stay; `no_admission` without a stay; `not_recorded` for the build value `unknown`. |
| `has_linked_stay` | 1 if the report is linked to a hospital stay (`has_hadm_id`). Results are shown for all reports and for reports with a linked stay only. |

## 3. Redundant columns (data-quality log G8, BCR-9)

Some columns are functions of others, so a linear model must not use them on top of the columns they come from:

- `interventional` = (`modality_group` is `intervention`);
- `main_exam_unknown` = (`modality_group` is `unknown`) = (`n_regular_exam_lines` is 0); confirmed identical on the training split (log G8);
- `combined_exam` = (`n_regular_exam_lines` is 2 or more);
- `modality_group` is a function of `main_exam_name` (the reviewed mapping) and `short_report` a function of `text_n_words`;
- `admission_type_group`, `language_group` and `race_group` are functions of `admission_type`, `language` and `race`.

Of the eight feature columns, only `main_exam_name`, `n_regular_exam_lines`, `age_at_report` and `exam_hour` carry independent information (log G8).