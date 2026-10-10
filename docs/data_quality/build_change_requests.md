# Build change requests — `scripts/01_build_dataset.py` (after EDA)

**Status:** PROPOSED — collected during the EDA (training split only), for the build owner.
**Base version:** build v1.1.4-B-reviewed. **Source:** data-quality log (sections C–G), decision records C1 / C3 / C7.
**Rule:** each change → new build version (and, where noted, a matching change in `02_audit_and_split.py`), change-log entry in the analysis specification, re-run of the reproducibility check, PR with review. Cleaning rules (C1, C3) and feature construction (F1–F6) belong to **data preparation**, not to the build (see `data_preparation_handover.md`).

---

## Priority overview

| # | change | why | priority | depends on |
|---|---|---|---|---|
| BCR-1 | `language` "?" → `unknown` | mislabelled as `non_english` (89,268 train reports) | **high** | — |
| BCR-2 | fix or drop `inline_addendum_section` / `possible_inline_addendum` | inflated by hard line wrapping (only 34 % true headers) | **high** | — |
| BCR-3 | outcome columns for C7 | planned addenda (type A, planned markers) | **high, after team decision** | C7 decision |
| BCR-4 | rename `no_admission` / `has_hadm_id` | misleading label | low | — |
| BCR-5 | `n_prior_reports` | first-report effect largely explained by missing comparison | optional / low | — |
| BCR-6 | `approx_exam_year` at window midpoint | systematically ≈ 1 year too early | low | — |
| BCR-7 | billing modifier without leading "-" | 17 reports misclassified | optional | — |
| BCR-8 | recover exam names via `exam_code` | ≈ 5.7 % of de-identified names recoverable | optional | — |
| BCR-9 | document redundant columns | perfect collinearity in linear models | documentation | — |

---

## Details

### BCR-1 — `language` "?" (log G7, E8)
- **Now:** `load_context` maps NA → `missing`, `ENGLISH` → `english`, everything else → `non_english`; raw `language` in v2.2 only has `ENGLISH` and "?" → all 89,268 `non_english` train reports have language "?"; `missing` is empty.
- **Change:** "?" → `unknown`. Thesis wording: "language unknown / not recorded as English".
- **Check:** `non_english` category empty; `unknown` count = former `non_english` count.

### BCR-2 — inline-addendum flags (log G18, A5)
- **Now:** `ADDENDUM_HEADER_RE = ^[ \t]*ADDENDUM\b` (IGNORECASE, MULTILINE) also matches a mid-sentence "addendum" that starts a physical line after hard wrapping (~80 characters). Of 1,380 flagged train reports only 475 contain a true header; `possible_inline_addendum` = `addendum_mention` (G8).
- **Change:** drop both flags (preferred; cleaning flags come from C1 in data preparation), **or** rebuild with wrapping-safe logic (join single newlines; case-sensitive `ADDENDUM` at paragraph start or "addendum + label + colon").
- **General rule for all line-start regexes on report text:** respect hard wrapping.
- **Also update `02_audit_and_split.py`:** `inline_addendum_section`, `possible_inline_addendum` (and `addendum_mention`, `addendum_header_at_start` if dropped) are in `REQUIRED_COLUMNS` and in the check `binary_flags_are_binary` → remove them there too, otherwise the audit fails.

### BCR-3 — outcome columns (decision record C7)
- **After the team decision:** `addendum_pathology_correlation` (type A, regex on AR text, frozen), `has_unplanned_addendum` (c1); if c3 is adopted, planned-marker flags come from data preparation (F5, need `text_clean`) and the c3 outcome is derived there.
- **Checks:** type-A flagged addenda on train = 3,695; `has_unplanned_addendum` ≤ `has_addendum`; no AR text in `dataset.parquet`.
- **Also update `02_audit_and_split.py`:** add the new outcome column(s) to `REQUIRED_COLUMNS`, a binary check, and positives / prevalence per partition in `summarize_partition` (spec §7).

### BCR-4 — stay label (log G17)
- `no_admission` → `no_linked_stay` (all six admission-based variables); `has_hadm_id` → `linked_to_stay`; or document clearly in the data dictionary.
- If `has_hadm_id` is renamed, update `02_audit_and_split.py` (`REQUIRED_COLUMNS`, check `hadm_flag_matches_identifier`, `summarize_partition` → `with_hadm_id`).

### BCR-5 — `n_prior_reports` (log G16)
- Rank of `charttime` within patient (ties = simultaneous). EDA 9.2: first report adj. OR 1.03 (n.s.); only > 25 previous reports slightly protective (0.91). Optional; known at report time, no leakage across the patient split.

### BCR-6 — `approx_exam_year` (log G11, G4)
- Uses the start year of the 3-year `anchor_year_group` → ≈ 1 year too early. Use the midpoint (start + 1) or only coarse periods.
- Note: `02_audit_and_split.py` reports period shares with bins ≤ 2010 / 2011–13 / 2014–16 / 2017–19 / ≥ 2020, the EDA uses ≤ 2009 / 2010–12 / 2013–15 / ≥ 2016 → align the bins (cosmetic, no effect on the split).

### BCR-7 — billing modifier pattern (log C8)
- "79 UNRELATED PROCEDURE …" without leading "-" (17 reports) → extend modifier pattern.

### BCR-8 — exam-name recovery (log C3, G13)
- ≈ 5.7 % of de-identified exam names recoverable via `exam_code`; small effect; optional.

### BCR-9 — redundant columns (log G8)
- `possible_inline_addendum` = `addendum_mention`; `interventional` = (modality == intervention); `main_exam_unknown` = (modality == unknown) = (exam lines == 0); `combined_exam` = (exam lines ≥ 2) → document in the data dictionary; models must not use them on top of the one-hot categories.
