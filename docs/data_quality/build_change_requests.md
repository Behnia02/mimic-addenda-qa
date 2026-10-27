# Build change requests — `scripts/01_build_dataset.py` (after EDA)

**Status:** BCR-1 and BCR-2 **implemented in code** (build / audit v1.1.5-B-reviewed); BCR-3 and BCR-6 **implemented in v1.1.6-B-reviewed** — all verified by local rebuilds on 2026-10-14 (see the "Closing check" sections at the end); BCR-5 is covered by F7 in `src/addenda/features.py`, written to a file by `scripts/09_time_features.py` (no build change; closing check for F6 / F7 at the end); BCR-10 (small cells in the link statistics) **implemented in v1.1.7-B-reviewed**; the period bins of BCR-6 are defined once in `src/addenda/periods.py` (2026-10-18, no new build version); BCR-9 done (data dictionary, section 3); BCR-4, BCR-7 and BCR-8 not done and closed as documented limitations on 2026-10-21 (the build is frozen in the git tag `data-v1.0`; decision log). Collected during the EDA (training split only), for the build owner.
**Base version:** build v1.1.4-B-reviewed. **Source:** data-quality log (sections C–G), decision records C1 / C3 / C7.
**Rule:** each change → new build version (and, where noted, a matching change in `02_audit_and_split.py`), change-log entry in the analysis specification, re-run of the reproducibility check, PR with review. Cleaning rules (C1, C3) and feature construction (F1–F7) belong to **data preparation**, not to the build (see `data_preparation_handover.md`).

---

## Priority overview

| # | change | why | priority | depends on |
|---|---|---|---|---|
| BCR-1 | `language` "?" → `unknown` | mislabelled as `non_english` (89,268 train reports) | **high** — implemented and verified v1.1.5 (2026-10-14) | — |
| BCR-2 | fix or drop `inline_addendum_section` / `possible_inline_addendum` | inflated by hard line wrapping (only 34 % true headers) | **high** — implemented and verified v1.1.5 (dropped, 2026-10-14) | — |
| BCR-3 | outcome columns for C7 | planned addenda (type A, planned markers) | **high** — type A and c1 implemented and verified in v1.1.6 (2026-10-14); c3 is not a build column: it is written in data preparation by `scripts/10_c3_outcome.py` (2026-10-20); acceptance conditions 1 (BCR-10) and 2 (clean-checkout re-run, accepted 2026-10-27) met, closed | C7 decision (reference outcome stays `has_addendum`) |
| BCR-4 | rename `no_admission` / `has_hadm_id` | misleading label | low — not done; limitation (2026-10-21) | — |
| BCR-5 | `n_prior_reports` | first-report effect largely explained by missing comparison | optional / low — implemented as F7 `previous_report_count()` in `src/addenda/features.py` (no build change) | — |
| BCR-6 | `approx_exam_year` at window midpoint | systematically ≈ 1 year too early | low — implemented and verified in v1.1.6 (2026-10-14); period bins unified in `addenda.periods` (2026-10-18) | — |
| BCR-7 | billing modifier without leading "-" | 17 reports misclassified | optional — not done; limitation (2026-10-21) | — |
| BCR-8 | recover exam names via `exam_code` | ≈ 5.7 % of de-identified names recoverable | optional — not done; limitation (2026-10-21) | — |
| BCR-9 | document redundant columns | perfect collinearity in linear models | documentation — done in `docs/data_dictionary.md`, section 3 (2026-10-19) | — |
| BCR-10 | link statistics without small cells | two per-reason counts below 10 were published, and two more published numbers made them derivable; small-cell rule and acceptance of the implementation | **high** — implemented in v1.1.7 (2026-10-18) | — |

---

## Details

### BCR-1 — `language` "?" (log G7, E8)
- **Now:** `load_context` maps NA → `missing`, `ENGLISH` → `english`, everything else → `non_english`; raw `language` in v2.2 only has `ENGLISH` and "?" → all 89,268 `non_english` train reports have language "?"; `missing` is empty.
- **Change:** "?" → `unknown`. Thesis wording: "language unknown / not recorded as English".
- **Check:** `non_english` category empty; `unknown` count = former `non_english` count.
- **Implemented (v1.1.5-B-reviewed):** `recode_language_group()` in `01_build_dataset.py` (NA/blank → `missing`, "?" → `unknown`, `ENGLISH` → `english`, anything else → `non_english`; comparison after trim + upper-case). Reports without a linked stay keep `no_admission` (set afterwards in `add_derived`, so a "?" can only be `unknown` for a linked stay). The build summary now reports `language_group_counts` (counts < 10 suppressed, with complementary suppression of the next-smallest cell) and two critical checks: `language_question_mark_always_unknown` and `language_group_values_valid`. Tests: `tests/test_language_recode.py`.
- **Expected after rebuild (train):** `unknown` = 89,268; `non_english` = 0 (the category stays defined in case another MIMIC version records other languages); `missing` = 0 (confirmed on the full data, v1.1.5).

### BCR-2 — inline-addendum flags (log G18, A5)
- **Now:** `ADDENDUM_HEADER_RE = ^[ \t]*ADDENDUM\b` (IGNORECASE, MULTILINE) also matches a mid-sentence "addendum" that starts a physical line after hard wrapping (~80 characters). Of 1,380 flagged train reports only 475 contain a true header; `possible_inline_addendum` = `addendum_mention` (G8).
- **Change:** drop both flags (preferred; cleaning flags come from C1 in data preparation), **or** rebuild with wrapping-safe logic (join single newlines; case-sensitive `ADDENDUM` at paragraph start or "addendum + label + colon").
- **General rule for all line-start regexes on report text:** respect hard wrapping.
- **Implemented (v1.1.5-B-reviewed):** option "drop" chosen. The four columns `inline_addendum_section`, `addendum_mention`, `possible_inline_addendum` and `addendum_header_at_start` are no longer built (52 output columns); `02_audit_and_split.py` no longer requires or checks them. Inline-addendum handling lives only in the C1 cleaning step (`03_clean_text.py`, `RULES_VERSION`). Tests: `tests/test_build_schema.py`. EDA notebooks pinned to v1.1.4 still use the old columns and must be re-run against v1.1.4 data or updated.
- **Also update `02_audit_and_split.py`:** `inline_addendum_section`, `possible_inline_addendum` (and `addendum_mention`, `addendum_header_at_start` if dropped) are in `REQUIRED_COLUMNS` and in the check `binary_flags_are_binary` → remove them there too, otherwise the audit fails.

### BCR-3 — outcome columns (decision record C7)
- **After the team decision:** `addendum_pathology_correlation` (type A, regex on AR text, frozen), `has_unplanned_addendum` (c1); if c3 is adopted, planned-marker flags come from data preparation (F5, need `text_clean`) and the c3 outcome is derived there.
- **Checks:** type-A flagged addenda on train = 3,695; `has_unplanned_addendum` ≤ `has_addendum`; no AR text in `dataset.parquet`.
- **Also update `02_audit_and_split.py`:** add the new outcome column(s) to `REQUIRED_COLUMNS`, a binary check, and positives / prevalence per partition in `summarize_partition` (spec §7).
- **Implemented (v1.1.6-B-reviewed, 2026-10-14):** `read_addendum_outcome_flags()` in `01_build_dataset.py` reads the AR text of the validated links chunk by chunk, applies the frozen type-A rule (`src/addenda/outcomes.py`, `OUTCOMES_VERSION = "C7-v1"`) and keeps only two integer columns, `addendum_pathology_correlation` (type A, role `excluded`: descriptive / audit use, never a model input) and `has_unplanned_addendum` (c1, role `outcome_sensitivity`); the addendum text is never stored, printed or logged. `has_addendum` remains the reference outcome (change log K1, K3); c1 and type A are candidate classifications until the manual audit. `02_audit_and_split.py` requires both columns and checks that they are binary, that type A only occurs on reports with an addendum and that c1 = `has_addendum` − type A, and reports type-A and c1 counts and rates per partition. The build summary reports the type-A counts by modality and `anchor_year_group` with small cells pooled (no derivable cells) and four new critical checks (all validated addenda have text, type A only on reports with an addendum, flag count matches, c1 = positives − type A). Tests: `tests/test_outcomes.py`, `tests/test_outcome_wiring.py`, `tests/test_build_schema.py`, `tests/test_pool_small_cells.py`. Known limitation of the rule: "discordant" / "discordance" is not matched (25 addenda on train, +0.68 % of type A; rule kept frozen, C7 record §5.1).

### BCR-4 — stay label (log G17)
- `no_admission` → `no_linked_stay` (all six admission-based variables); `has_hadm_id` → `linked_to_stay`; or document clearly in the data dictionary.
- If `has_hadm_id` is renamed, update `02_audit_and_split.py` (`REQUIRED_COLUMNS`, check `hadm_flag_matches_identifier`, `summarize_partition` → `with_hadm_id`).

### BCR-5 — `n_prior_reports` (log G16)
- Rank of `charttime` within patient (ties = simultaneous). EDA 9.2: first report adj. OR 1.03 (n.s.); only > 25 previous reports slightly protective (0.91). Optional; known at report time, no leakage across the patient split.

### BCR-6 — `approx_exam_year` (log G11, G4)
- Uses the start year of the 3-year `anchor_year_group` → ≈ 1 year too early. Use the midpoint (start + 1) or only coarse periods.
- Note: `02_audit_and_split.py` reported period shares with bins ≤ 2010 / 2011–13 / 2014–16 / 2017–19 / ≥ 2020, the EDA used ≤ 2009 / 2010–12 / 2013–15 / ≥ 2016 → aligned on 2026-10-18 (last bullet of this section).
- **Implemented (v1.1.6-B-reviewed, 2026-10-14):** `approx_exam_year` = midpoint of the anchor window, `(start + end) // 2`, plus years from anchor. Effect (shares, because the populations differ: new rule on the full data, old start-year rule on train, G4): < 2008 drops from 1.9 % to ≈ 0.02 % (401 reports) and > 2019 rises from 0.8 % to ≈ 3.2 % (72,872 reports). The midpoint removes the systematic early bias (if the real anchor year is spread evenly over the window) but not the ±1-year uncertainty, and by the out-of-period criterion it is not better (2.7 % outside 2008–2019 before, ≈ 3.2 % now), because it moves more reports above the MIMIC period → only coarse periods should be used (D4, D5, G4, G11). The period bins in `02_audit_and_split.py` are unchanged (see the bullet "Bins aligned" below). Tests: `tests/test_approx_exam_year.py`.
- **Bins aligned (2026-10-18):** the bins are now defined once, in `src/addenda/periods.py` (`exam_period()`; ≤ 2010 / 2011–13 / 2014–16 / 2017–19 / ≥ 2020), and used by `02_audit_and_split.py` and by the EDA notebooks `03_eda_B` and `03_eda_Combination`. They follow the anchor windows (2008–10, 2011–13, 2014–16, 2017–19). For 3-year windows the midpoint is exactly the start year + 1, so every `approx_exam_year` of v1.1.6 is the old value + 1, and the old EDA bins (≤ 2009 / 2010–12 / 2013–15 / ≥ 2016) select the same reports as ≤ 2010 / 2011–13 / 2014–16 / ≥ 2017 (the two highest bins merged). Checked on the training split of the rebuilt dataset (2026-10-18): for the three lower periods the shares of reports (23.4 / 24.0 / 25.2 %) and the rates of the EDA table 3.3 are reproduced (`has_addendum` 1.04 / 1.00 / 1.20 %, unplanned 0.91 / 0.85 / 0.94 %, type-A share of addenda 11.7 / 15.1 / 21.3 %). The old top period (≥ 2016, 27.4 % of reports) is now 2017–19 (24.2 % of reports, type-A share 30.8 %) plus ≥ 2020 (3.2 %, 29.5 %). So the EDA period results stay valid under labels shifted by one year; only analyses that stratify or adjust by period (6.4d, 9.3) can differ slightly in the top period. `≥ 2020` is an approximation artefact (the notes end in 2019), kept visible. No change in the build, the split or any result file: `split_summary.json` is byte-identical before and after the refactoring (checked locally), so the script version stays v1.1.7. Stratification and performance by period use `anchor_year_group` (C7 record §8): it is exact and not affected by BCR-6. Tests: `tests/test_periods.py`.

### BCR-7 — billing modifier pattern (log C8)
- "79 UNRELATED PROCEDURE …" without leading "-" (17 reports) → extend modifier pattern.

### BCR-8 — exam-name recovery (log C3, G13)
- ≈ 5.7 % of de-identified exam names recoverable via `exam_code`; small effect; optional.

### BCR-9 — redundant columns (log G8)
- (`possible_inline_addendum` = `addendum_mention` was redundant in v1.1.4; both columns are removed in v1.1.5, BCR-2.) `interventional` = (modality == intervention); `main_exam_unknown` = (modality == unknown) = (exam lines == 0); `combined_exam` = (exam lines ≥ 2) → documented in the data dictionary (section 3); models must not use them on top of the one-hot categories.

### Note (2026-10-19) — role of `main_exam_code`
- `main_exam_code` was the only output column without a role in `COLUMN_ROLES`. It is now in the role `excluded`, like the other exam-code columns: `main_exam_name` is the feature and the code adds nothing to it. No value of the dataset changes, so the build version stays `1.1.7-B-reviewed`; `results/build_summary.json` lists the column under `excluded`. `tests/test_column_roles.py` checks that every output column has exactly one role and that the summary agrees with the code.

### BCR-10 — small cells in the link statistics
- **Problem:** `links.excluded_reason_counts` in `build_summary.json`, and the reference numbers in `02_audit_and_split.py`, showed two exclusion reasons with fewer than 10 cases. Two more published numbers made the same cells derivable: addenda in radiology − valid pairs − `orphan_addenda` is the number of addenda whose parent is missing, and `requested_link_note_ids` − `requested_link_note_ids_found`, together with candidate links − valid pairs, gives the sum of the two smallest reasons. The rule "no cell below 10, shown or derivable" was not met.
- **Change (v1.1.7-B-reviewed):**
  1. `publish_excluded_reasons()` in `01_build_dataset.py` pools all reasons with cases (`pool_small_cells`) and lists the reasons without cases by name (`excluded_reason_zero_categories`).
  2. `publish_link_stats()` keeps `orphan_addenda` and `requested_link_note_ids_found` out of the summary (`PRIVATE_LINK_STATS`); they are computed but not written.
  3. New `links.addenda_without_valid_parent` = addenda in radiology − valid pairs (all addenda that cannot be linked to a valid original report). The split into "no link at all" and "parent missing" is not published.
  4. `02_audit_and_split.py` checks the total number of excluded links and `addenda_without_valid_parent` against the Data Understanding references, that the published reasons add up, that no published reason is below 10, that `addenda_without_valid_parent` equals addenda − valid pairs, and that the private statistics are absent.
  No data column and no row changes.
- **Guards:** `tests/test_excluded_reasons.py` (synthetic data, includes a control that shows the two derivations would work on the unfiltered statistics and a list of the reviewed keys of `links`); `tests/test_results_no_small_cells.py` fails if any committed `results/*.json` contains an integer between 1 and 9 (it prints the JSON path, never the value).
- **BCR-10b (Data Understanding notebook):** 19 markdown cells of `00_Data_Understanding.ipynb` (owner: Ben) were edited the same way: counts below 10 read "fewer than 10", the numbers that would reveal one by subtraction (split of the excluded links, orphan addenda, notes only in `radiology_detail` by note type) are not shown, and patient counts that would reveal one are rounded with "≈". Code cells are untouched; outputs are never committed, so re-running them prints the exact numbers only on the local machine.
- **Not covered:** earlier versions of the files in the git history.

---

## Closing check for BCR-1 / BCR-2 (run locally after the v1.1.5 rebuild)

Run `01_build_dataset.py` then `02_audit_and_split.py`, then the check tool of that time (`tools/verify_bcr1_bcr2.py`, valid only for build v1.1.5, 52 columns; removed on 2026-10-19 and in the git history; `tools/verify_bcr3.py` is the check for the current build); compare with `results/build_summary.json` and `results/split_summary.json`:

| check | expected |
|---|---|
| `script_version` (build and split summaries) | `1.1.5-B-reviewed` |
| `dataset.eligible_rows` / `positives` | 2,295,635 / 25,600 (unchanged) |
| number of columns in `dataset.parquet` | 52; none of the four removed inline-addendum columns |
| `language_group_counts.non_english` | 0 (category absent from the output) |
| `language_group_counts.unknown` | = former `non_english` count (all splits; 89,268 in train) |
| `critical_checks.language_question_mark_always_unknown`, `language_group_values_valid` | true |
| split assignments | unchanged (stability check: 0 changes; split does not depend on these columns) |
| `build_summary.json` | no `n_inline_addendum_section`, `n_addendum_mention`, `n_possible_inline_addendum`, `n_addendum_header_at_start`, `positives_with_possible_inline_addendum` |
| `note_id` order and `text` | unchanged, so existing `text_clean` sidecars stay aligned |

**Result (2026-10-14, full data):** all checks passed. 2,295,635 reports, 25,600 positives, 52 columns; `non_english` absent (0); `unknown` = 89,268 (train) / 18,049 (validation) / 19,222 (test), i.e. 126,539 in total; split sizes unchanged (train 1,604,680 / validation 343,716 / test 347,239).

## Closing check for BCR-3 / BCR-6 (run locally after the v1.1.6 rebuild)

Run `01_build_dataset.py` then `02_audit_and_split.py`, then `python tools/verify_bcr3.py`; compare with `results/build_summary.json` and `results/split_summary.json`:

| check | expected |
|---|---|
| `script_version` (build and split summaries) | `1.1.6-B-reviewed` |
| `dataset.eligible_rows` / `positives` | 2,295,635 / 25,600 (unchanged) |
| number of columns in `dataset.parquet` | 54 (`addendum_pathology_correlation`, `has_unplanned_addendum` added); no addendum text column |
| type A (`addendum_pathology_correlation`) | 3,695 train / 771 validation / 815 test (5,281 in total) |
| c1 (`has_unplanned_addendum`) | = `has_addendum` − type A: 14,192 train / 3,031 validation / 3,096 test (20,319 in total) |
| `outcomes.addendum_text_found` / `addendum_text_blank` | 25,600 / 0 |
| `critical_checks` | all 17 true |
| `approx_exam_year` | = window midpoint + years from anchor for every report |
| split assignments | unchanged (train 1,604,680 / validation 343,716 / test 347,239) |

**Result (2026-10-14, full data):** all checks passed. Type A 3,695 / 771 / 815 (20.7 % / 20.3 % / 20.8 % of the addenda in each split), c1 14,192 / 3,031 / 3,096; `tools/c7_rule_counts.py` (an independent pass over the addenda) gives the same type-A counts.

## Closing check for BCR-10 (run locally after the v1.1.7 rebuild)

Run `01_build_dataset.py` then `02_audit_and_split.py`, copy `build_summary.json` and `split_summary.json` to `results/`, then `python -m pytest -q`:

| check | expected |
|---|---|
| `script_version` (build and split summaries) | `1.1.7-B-reviewed` |
| `links.excluded_reason_counts` | one pooled cell (`pooled_small_cells`) equal to candidate links − valid pairs (135); no other cell |
| `links.excluded_reason_pooled_categories` / `excluded_reason_zero_categories` | the three "missing note" reasons / the four other reasons |
| `links.orphan_addenda`, `links.requested_link_note_ids_found` | absent |
| `links.addenda_without_valid_parent` | 120 = addenda − valid pairs |
| split summary | `reference_checks` has 10 entries (was 8) and `audit_checks` 33 (was 31), all true; the per-reason and orphan reference checks are gone |
| everything else | unchanged: 2,295,635 reports, 25,600 positives, 54 columns, split sizes and assignments; `dataset.parquet` and `subject_split.parquet` have the same SHA-256 as before the rebuild |
| `pytest` | `tests/test_results_no_small_cells.py` passes (no integer 1–9 in any `results/*.json`) |

**Result (2026-10-18, full data):** all checks passed. `dataset.parquet` and `subject_split.parquet` have the same SHA-256 as before the rebuild (`e2a55dd3…`, `c9544962…`), so no row, column or split assignment changed. `build_summary.json` and `split_summary.json` are at `1.1.7-B-reviewed`; the only changes are in `links.*` (pooled exclusion reasons; `orphan_addenda` and `requested_link_note_ids_found` removed; `addenda_without_valid_parent` added) and in the reference checks (`reference_checks` 10 entries, `audit_checks` 33, all true). `tools/verify_bcr3.py`: all checks passed. `pytest`: 153 passed, 22 xfailed, including the new results guard.

## Closing check for F6 / F7 (run locally after `02_audit_and_split.py`)

Run `python scripts/09_time_features.py` (reads four columns of `dataset.parquet` and the split manifest: no text, no outcome), then `python tools/verify_f6_f7.py` (reads the outcome columns to print the rate table), then `python -m pytest -q`:

| check | expected |
|---|---|
| `time_features_summary.json`, `features_version` and `provisional` | `F6-F7-v1` and false |
| `n_rows` and `n_train_reports` | equal to `dataset.eligible_rows` of `build_summary.json` and to the train size of `split_summary.json` |
| `checks` | all true; `soft_checks` true |
| `time_block_train` | four blocks, no pooled cell, shares add up to 100 % |
| `n_prior_reports_train` | the five groups 0 (first) / 1-3 / 4-10 / 11-25 / > 25, no pooled cell |
| `tools/verify_f6_f7.py` | ALL CHECKS PASSED; the rate of the unplanned outcome (c1) by group equals the EDA G16 values 1.10 / 1.06 / 0.90 / 0.78 / 0.70 % |
| `<processed>/time_features.parquet` | one row per report in the order of `dataset.parquet`; columns `note_id`, `features_version`, `time_block`, `n_prior_reports`; stays outside the repository |
| `pytest` | `tests/test_results_no_small_cells.py` passes with the new summary (no integer 1-9 in any `results/*.json`) |

**Result (2026-10-19, full data):** all expected values were met. `scripts/09_time_features.py` 0.1.0 wrote `time_features.parquet` and the summary; `features_version` is `F6-F7-v1` and `provisional` is false. `n_rows` (2,295,635) equals `dataset.eligible_rows` of `build_summary.json` and `n_train_reports` (1,604,680) equals the train size of `split_summary.json`; `tests/test_time_features_summary_file.py` keeps both ties from now on. The seven integrity checks and the soft check are true; no cell is pooled or hidden. Train shares of the time blocks: day 64.1 %, evening 23.4 %, late night 6.3 %, early morning 6.2 %. Train shares of the number of previous reports: 0 (first) 10.8 %, 1-3 20.3 %, 4-10 25.2 %, 11-25 23.0 %, > 25 20.7 %. `tools/verify_f6_f7.py`: ALL CHECKS PASSED; the c1 rate by group is 1.10 / 1.06 / 0.90 / 0.78 / 0.70 %, identical to EDA G16. `time_features.parquet` has the four documented columns, the same number of rows as `dataset.parquet` and the same `note_id` sequence (checked on that column only), no missing `time_block` or `n_prior_reports`, and stays outside the repository. `pytest`: 644 passed, 22 xfailed, including the no-small-cells test with the new summary.

**Observation on the inclusion rule for F7 (a fact, not a decision).** The same tool prints the rate of the broader outcome `has_addendum` by group (train): 1.14 / 1.30 / 1.20 / 1.04 / 0.91 %. Under this outcome the rate is not monotone: it is highest for 1-3 previous reports and first reports are below it, whereas the c1 rate falls steadily. The difference between the two rates is the share of reports whose addendum is planned (type A): about 0.04 / 0.24 / 0.30 / 0.26 / 0.21 percentage points (computed from the rounded rates), close to zero for first reports. The criterion proposed for F7 ("keep F7 only if the gradient holds under has_addendum") therefore needs a definition, for example a steady fall over all five groups or only from the 1-3 group on, and the outcome selected in C7 changes what the gradient looks like. The pattern is from the train split only. Decided on 2026-10-19, before any validation result was looked at: the gradient is not a gate; the models use the five fixed groups and F7 stays only if the validation ablation of the analysis specification §3.1 holds.
