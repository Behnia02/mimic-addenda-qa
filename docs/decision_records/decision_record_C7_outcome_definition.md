# Decision C7: Outcome definition — planned vs unplanned addenda

> **Current state (2026-10-19).** `has_addendum` is the reference outcome; c1 and c3 are exploratory and are always reported alongside (change log `00_eda_change_log_post_handover.md`, entries C7-1 to C7-9; where it disagrees with the body of this record, the change log wins). The type-A rule is frozen (`C7-v1`, section 5.1). The audit that validates it is designed in section 8.1 (stage 1 now, stage 2 after rule v2). The scope of the outcome can change only by the rule of section 13. Sections 4 and 5 are the proposal of 2026-10-01 and are kept as the reasoning behind c1 and c3. All decisions are listed in `decision_log.md`.

> **Update (2026-10-20).** The c3 outcome is materialised (`scripts/10_c3_outcome.py`, `C7-c3-v1`; train 12,846 positives, 0.801 %); the planned-marker flags that define it are final (`F2-F5-v2`, section 6). The audit draw is version 2 (two stages per cell, exact weights; section 8.1), and the stage-1 analysis is written and committed before any label is read (section 8.1, "Analysis"). Also decided on 2026-10-20, before any draw (decision log): the recall and the type-B shares get posterior (Jeffreys) intervals instead of a bootstrap, the first reading can be shared by two readers, and "pending" pathology results get their own sensitivity analysis (section 8.1).

> **Update (2026-10-22).** Stage 1 of the audit is read and analysed: precision of the type-A rule 0.997 (95 % interval 0.983 to 0.999; target: point at least 0.95 and lower end at least 0.90), overall recall 0.913 (95 % interval 0.828 to 0.940; target: point at least 0.90, the lower end is reported, not a pass criterion), kappa for A versus not A 0.895 (95 % interval 0.757 to 1.0; not clearly poor, threshold 0.6), raw agreement 94.8 %; all targets of section 8.1 are met (`results/audit_stage1_summary.json`). The second reading was done crosswise by the two first readers (section 8.1, "Readers and protocol"). The scope of the outcome is still decided by the rule of section 13.

> **Update (2026-10-27).** Stage 2 of the audit is read and analysed: precision of the announcement rule 0.989 (95 % interval 0.941 to 0.998; target: lower end at least 0.90), recall 0.9975 (upper bound), kappa on the first question 1.0, on the second 0.669; the announcement target is met (`results/audit_stage2_summary.json`, section 8.1). The scope of the outcome was decided afterwards and is not changed (section 13).

> **Small-cell revision (2026-10-14):** where two rates on the same group would differ by fewer than 10 cases, only the overall rate is shown, so that suppressed counts cannot be recomputed.

**Status:** DECIDED (2026-10-27). `has_addendum` is the reference outcome; c1 and c3 are reported alongside it in every main table, and the scope of the outcome is not changed after the audit (section 13). Both audit stages are done (section 8.1). Also decided: the type-A regex gap (section 5.1), type B (section 12, Q2), the audit design and the readers (section 8.1; decision log), and the acceptance of BCR-3 (section 12, Q5, closed 2026-10-27).
**Prepared:** 2026-10-01 / 02, Ben (EDA, `notebooks/exploration/03_eda.ipynb`, chapters 2.2–2.4, 3.2–3.3, 5.3b–5.4, 6.5–6.6, 7.3–7.3d)
**Related:** data-quality log G14, G15, G20, G24, G25 (and G13) · decision record C1 (inline addenda) · analysis specification §2 (outcome), §8 (evaluation), §9 (sensitivity analyses) · handover protocol `data_preparation_handover.md`
**Data basis:** training split only (1,604,680 reports, 165,872 patients, 17,887 positives). Validation and test were not inspected.

---

## 1. Problem

The thesis predicts which radiology reports receive an addendum, to prioritise a **QA review queue** at fixed capacity
(top 3 / 5 / 10 %). The implicit assumption is that an addendum signals a report that needed to be corrected or
supplemented — something a reviewer could have caught.

The EDA shows that a large part of the addenda are **planned workflow steps**, not corrections:

- **Type A — pending pathology result:** after an image-guided biopsy the radiologist adds a radiology–pathology
  correlation note once the pathology result is available ("the pathology and the imaging are concordant").
- **Type B — pending comparison (likely planned):** especially in mammography, an addendum follows once prior or
  outside images are available for comparison.
- **Announced addenda (EDA 5.3b–5.4):** the original report itself states that an addendum will follow
  ("an addendum will be issued once the outside images / reconstructions / pathology are available"). Such addenda are
  planned by definition, whatever their content.

A model trained on `has_addendum` learns these workflows ("biopsy → addendum", "announced → addendum") and shows high
precision without helping QA. The outcome therefore has a **construct-validity problem**: it does not measure what the
use case needs.

## 2. Evidence (training split only)

### 2.1 Exam groups with near-deterministic addenda (EDA 2.2c, 2.2d)

| exam group (by main exam name) | reports | positives | rate | share of all positives |
|---|---|---|---|---|
| breast procedures (breast biopsies, post-procedure mammograms, specimens) | 4,467 | 2,530 | 56.6 % | 14.1 % |
| other image-guided biopsies (CT lung / abdomen / lymph node / bone …) | 8,769 | 1,143 | 13.0 % | 6.4 % |
| all other exams | 1,591,444 | 14,214 | 0.89 % | 79.5 % |

Individual breast core biopsies (US-guided, stereotactic, MR-guided) reach rates above 90 %. Not a time artefact: rare
and frequent interventional exams come from nearly the same periods (2.2c).

### 2.2 What the linked addenda say (EDA 2.2d; all 17,887 positives have an AR text)

| keyword in addendum text | breast procedure | other biopsy | all other exams |
|---|---|---|---|
| pathology | 90.7 % | 76.4 % | 3.1 % |
| concordant / discordant | 89.5 % | 68.7 % | 2.6 % |
| benign / malignant / carcinoma | 64.6 % | 41.0 % | 10.3 % |
| comparison / prior | 0.5 % | < 10 | 15.0 % |
| correction / error | 0.5 % | 1.4 % | 9.2 % |
| median length (words) | 84 | 38 | 28 |

Local reading of sample addenda (not shared) confirms the standard concordance sentence in breast-procedure and
biopsy addenda.

### 2.3 Candidate rule for type A and its effect (EDA 2.2g)

The rule (§5.1) flags **3,695 of 17,887 positives (20.7 %)**: 95.2 % of breast-procedure addenda, 76.8 % of
other-biopsy addenda and 2.9 % (408) of addenda in all other exams — the latter are biopsies the name pattern misses,
so the **addendum text separates type A better than the exam name**.

| modality | rate `has_addendum` | rate unplanned (excl. type A) | lift (unplanned) | share of unplanned positives |
|---|---|---|---|---|
| intervention | 6.86 % | 2.48 % | 2.80 | 10.1 % |
| mammography | 3.84 % | 2.25 % | 2.55 | 9.1 % |
| unknown | 2.45 % | 1.30 % | 1.47 | 1.6 % |
| MR | 1.57 % | 1.56 % | 1.76 | 12.5 % |
| CT | 1.46 % | 1.46 % | 1.65 | 34.7 % |
| fluoroscopy | 0.73 % | ≈ rate all (type A < 10) | 0.82 | 1.1 % |
| ultrasound | 0.57 % | 0.56 % | 0.64 | 8.2 % |
| X-ray | 0.40 % | 0.40 % | 0.45 | 22.5 % |
| **base rate** | **1.115 %** | **0.884 %** | | |

Only biopsy-related modalities change. The best modality lift drops from 6.2 to 2.8 — the "easy" signal disappears.

### 2.4 Content of the remaining addenda (EDA 2.2h)

Of the 14,192 unflagged addenda: comparison / prior images 15.5 %, communication of findings 15.8 %, correction /
error 9.3 %, measurement 7.2 %, additional images / reconstructions 5.4 %; **56.6 % match no keyword**.
In **mammography 69.3 %** of the remaining addenda mention comparison / prior images (≈ 900 addenda) vs 9.7–14.3 %
in CT, MR, ultrasound and X-ray → candidate type B.

### 2.5 What a simple exam-context queue would "achieve" under each outcome (EDA 2.4)

Groups ranked by their training rate, random order within a group; in-sample, therefore optimistic (reference values,
not results). Main exam rate smoothed towards the base rate (m = 100 reports).

| rule | capacity | all addenda: precision / lift / recall | unplanned: precision / lift / recall |
|---|---|---|---|
| main exam (m = 100) | 3 % | 11.74 % / 10.5 / 31.6 % | 4.67 % / 5.3 / 15.9 % |
| main exam (m = 100) | 10 % | 5.10 % / 4.6 / 45.8 % | 2.89 % / 3.3 / 32.7 % |
| modality × exam lines | 3 % | 7.06 % / 6.3 / 19.0 % | 3.13 % / 3.5 / 10.6 % |
| modality | 3 % | 6.86 % / 6.2 / 18.5 % | 2.48 % / 2.8 / 8.4 % |

**Under `has_addendum`, the exam name alone finds almost a third of all addenda in the top 3 %** — mostly the
planned biopsy addenda. Under the unplanned outcome recall at 3 % halves (31.6 → 15.9 %) and lift halves (10.5 → 5.3).
About half of the apparent "performance" of an exam-based queue comes from planned addenda.

### 2.6 Independent confirmation from time patterns (EDA 3.2, 3.3)

- **Hour of day:** the rate curves of both outcomes are identical from 17 to 6 h and only diverge during the day
  (7–16 h) → type-A addenda follow scheduled daytime biopsies; the daytime peak of `has_addendum` is a workflow effect.
- **Over time:** the type-A share of all addenda rises from 11.7 % (approx. exam period ≤ 2009) to 15.1 % (2010–12),
  21.3 % (2013–15) and 30.7 % (≥ 2016) (periods of the start-year rule of build ≤ v1.1.5; with the midpoint rule of v1.1.6 the same reports are ≤ 2010 / 2011–13 / 2014–16 / ≥ 2017, re-checked 2026-10-18 on the training split: 11.7 / 15.1 / 21.3 %, then 30.8 % for 2017–19 and 29.5 % for ≥ 2020; BCR-6) (by patient anchor period: 19.8 / 18.5 / 19.9 / 27.9 %). The rate of
  `has_addendum` rises accordingly (1.04 → 1.20 %), while the unplanned rate shows no monotone trend (0.83–0.94 %,
  modality-standardised O/E 0.92–1.06).
  → `has_addendum` **drifts** because of the growing pathology-correlation workflow; the unplanned outcome is more
  stable over time. Caveat: part of the increase could also be a change in **wording** (a standard concordance
  sentence introduced later) that the regex matches better in later years → rule recall must be checked by period (§8).

### 2.7 Addenda announced in the original report (EDA 5.3b–5.4; log G20)

2,590 original reports on train contain a future or conditional sentence about an addendum, written at signing
(after joining hard-wrapped lines; rule in decision record C1 §4.1 step 3, future / conditional pattern):

| announcement trigger | reports | rate all | rate unplanned |
|---|---|---|---|
| all announcements | 2,590 | 49.9 % | 33.1 % (type A = 33.6 % of positives) |
| pathology / biopsy | 491 | 88.6 % | suppressed (< 10 unplanned positives) |
| prior / outside images | 896 | 45.2 % | ≈ rate all (type A < 10) |
| reconstructions | 196 | 60.7 % | ≈ rate all (type A < 10) |

- **Pathology announcements are almost completely type A** (88.6 % with an addendum, fewer than 10 of them unplanned) → independent confirmation that the
  type-A rule (§5.1) captures announced pathology correlations.
- **Prior / outside and reconstruction announcements contain very few type A (< 10)**: these addenda were planned, but count as
  "unplanned" under (c1). In total ≈ **860 unplanned positives (≈ 6 % of 14,192)** come from reports with an
  announcement.
- After the C1 text rule the announcement is still in the model input (legitimate report-time information) and
  remains a very strong signal (ratio of "addendum" mentions positives / negatives ≈ 79). Under (c1) a text model will
  therefore place announced, planned addenda at the top of the QA queue.

### 2.8 Comparison not possible at signing (EDA 6.5, 6.6; log G24)

The COMPARISON section of 4,016 original reports on train states that prior / outside images are not available
("not available at this time", "requested", "pending"):

| comparison content (EDA 6.5) | reports | rate all | rate unplanned | O/E unplanned (main exam × exam lines) |
|---|---|---|---|---|
| pending / unavailable | 4,016 | 9.61 % | ≈ rate all (type A < 10) | **8.04 (7.28–8.89)** |
| none | 326,952 | 1.08 % | 1.07 % | 1.24 (1.20–1.28) |
| prior referenced | 808,654 | 1.15 % | 0.80 % | 0.86 (0.84–0.88) |

- Very few type A in this group (< 10); ≈ 385 unplanned positives (2.7 %).
- Local reading: mostly "not available at this time", a few explicit "requested / pending" → the radiologist could not
  compare at signing; the addendum follows once the images arrive → **planned comparison addendum (type B)**.
- Only 363 of these reports (9 %) contain an explicit announcement (§2.7) → the announcement rule alone misses most of
  them.

### 2.9 Further planned-comparison markers from the term analysis (EDA 7.3–7.3c)

Weighted log-odds of terms (unplanned positives vs negatives matched on exam type) surfaced two further markers of
planned comparison addenda that neither the announcement rule nor the comparison-section rule captures:

| marker (RR text, fixed pattern) | reports | already planned marker | rate all | rate unplanned | type A | O/E unplanned |
|---|---|---|---|---|---|---|
| BI-RADS 0 / incomplete ("BI-RADS" + "0" / "incomplete" within 20 chars) | 3,924 | 10.5 % | 14.45 % | ≈ rate all | < 10 | **6.06 (5.58–6.58)** |
| prior-film retrieval ("will / to (attempt to) obtain / retrieve / request … prior / outside / previous / old", "department will attempt") | 1,687 | 13.5 % | 14.29 % | ≈ rate all | < 10 | **6.48 (5.71–7.35)** |

BI-RADS 0 means "incomplete — need additional imaging evaluation and/or prior mammograms for comparison"; the
addendum follows once priors have been compared → planned. **Extended (c3)** (announced, comparison pending, BI-RADS 0,
prior-film retrieval): **9,932 reports with 1,338 unplanned positives (9.4 % of 14,188)**.

Other findings of the term analysis relevant to C7:
- **Biopsy-procedure reports** (clip placement, guided core, aseptic technique; 15,242): type A = 86.9 % of their
  positives, but the residual unplanned rate is raised (O/E 1.32; ≈ 550 unplanned positives) → possible recall gap of
  the type-A rule → priority stratum in the audit (§8).
- **Attestation addenda** (attending present / supervised) were checked on the AR texts and are rare (101 of 14,188
  unplanned addenda, 0.7 %) → no separate planned type.

## 3. Why this matters

1. **Validity:** a QA queue should surface reports that need attention; type-A and announced addenda are written
   regardless of report quality. Counting them as positives rewards the model for recognising biopsies and
   announcements.
2. **Inflated results:** ≈ 21 % of positives are near-trivially predictable from the exam name; an exam-name queue
   would report twice the lift and recall it achieves on QA-relevant addenda (§2.5). Announced addenda add a further
   near-trivial text signal (§2.7).
3. **Temporal stability:** the type-A share almost triples over the study period, so a model trained on
   `has_addendum` learns a moving target; the unplanned outcome is more stable (§2.6).
4. **Fairness side effect:** breast procedures concentrate type-A addenda in female patients; group comparisons by sex
   (spec §10) would be distorted by workflow, not by report quality.
5. **Thesis contribution:** making the outcome definition explicit and showing its effect is itself a methodological
   result (construct validity of EHR-derived labels).

## 4. Options considered

| option | description | pros | cons |
|---|---|---|---|
| **(a) keep + stratify** | keep `has_addendum`; report results separately for biopsy exams and all other exams | no data change; transparent | model still optimised for planned addenda; headline metrics remain misleading; drifting target |
| **(b) exclude exam types** | remove breast procedures and biopsies from the population (fixed name list from train) | simple; easy to explain | misses type A outside the name list (408 on train); removes reports that could still get unplanned addenda; name list fragile |
| **(c1) refine outcome — exclude type A** | positive = addendum whose text is not a pathology correlation | targets the QA construct; text rule catches type A across all exams; population unchanged; more stable over time | needs a validated rule; uses AR text (outcome side only) |
| **(c2) refine outcome — exclude types A and B** | as (c1), additionally exclude comparison addenda | closest to "unplanned" | type-B keyword ("compar…") is ambiguous (also appears in corrections); precision unknown |
| **(c3) refine outcome — exclude type A and announced / pending addenda** | as (c1), additionally label 0 if the original report announces an addendum (future / conditional sentence, C1 pattern) **or states that the comparison was not possible at signing** (§2.8) **or contains BI-RADS 0 / a prior-film retrieval statement** (§2.9) | "planned" defined by the radiologist's own statement at signing — no keyword guessing on the AR side; covers much of type B (prior / outside images) and reconstructions; removes the strongest trivial text signal | uses the RR text to define the outcome (same information is in the model input → model learns "announced → not a QA case", which is the intended behaviour); announcement pattern needs precision check (conditional wording such as "if clinically indicated, an addendum may be issued") |

## 5. Proposed decision

**Option (c1) as primary outcome**, with the original outcome and (c2) as sensitivity analyses.
**Recommended extension: (c3)** — additionally exclude addenda announced in the report — to be adopted into the
primary outcome if the manual audit (§8) confirms the announcement rule (open question 6). Until then (c3) runs as a
sensitivity analysis.

### 5.1 Exact rule

- **Type-A flag** `addendum_pathology_correlation` = 1 if the linked addendum text (AR) matches, case-insensitive:

```
  \b(?:dis)?concordan|\bpatholog\w*\W+(?:\w+\W+){0,10}?(?:benign|malignan|carcinoma|result|biops)
```

  (concordance / discordance, or "patholog…" followed within 10 words by a result term).

  **Note (2026-10-14):** the pattern `\b(?:dis)?concordan` matches "concordant", "concordance" and "disconcordant", but **not** "discordant" / "discordance" (the "con" is missing). The description above and the regex therefore disagree. The pattern is kept unchanged because the check number (3,695 on train) depends on it; The gap was measured on the training split (2026-10-14, `tools/c7_rule_counts.py`): **25 addenda** contain "discordan…" but are not matched by the rule (+0.68 % on the 3,695 type-A addenda; 0.14 % of the 17,887 training addenda). Proposal: keep the rule unchanged (frozen on train; the gap is negligible) and report the figure; the 25 addenda are classified as unplanned (c1). Decided on 2026-10-19: the rule stays frozen (`C7-v1`), the figure above is reported, the 25 addenda stay classified as unplanned (c1) and are all read in the manual audit (§8). Tests: `tests/test_outcomes.py`.
  
- **Primary outcome** `has_unplanned_addendum` = 1 if `has_addendum` = 1 **and** `addendum_pathology_correlation` = 0;
  otherwise 0. Reports whose only addendum is type A are labelled **0** and **stay in the population** (they received
  no unplanned addendum).
- **Announced flag (c3)** `addendum_announced` = 1 if the C1-cleaned report text (`text_clean`) contains a sentence
  with "addend…" that matches the future / conditional pattern of decision record C1 §4.1 step 3. Outcome (c3)
  `has_unannounced_unplanned_addendum` = `has_unplanned_addendum` = 1 **and** `addendum_announced` = 0. Announced
  reports stay in the population and are labelled 0.
- **Comparison-pending flag (c3)** `comparison_pending` = 1 if the COMPARISON(S) section of `text_clean` (header to next
  upper-case header, max. 300 characters) matches, case-insensitive,
  `not\s+available|unavailable|pending|will\s+be|to\s+follow|requested|not\s+yet` (EDA 6.5). Outcome (c3) then
  requires `addendum_announced` = 0 **and** `comparison_pending` = 0 **and** `birads0_or_prior_retrieval` = 0
  (patterns in §2.9).
- **Type B** is **not** removed from the primary outcome until a type-B rule is validated (§8); its treatment is
  decided by the team (open question 2). (c3) already covers announced comparison addenda.
- The rules are **fixed** (no data-dependent thresholds), chosen on train and applied identically to all splits.
- The AR text is used **only to define the outcome**; it is never a model input and never stored in `dataset.parquet`.

### 5.2 Applies to

All splits (train, validation, test) — always, in one build step over the whole dataset. The patient-level split is
unchanged (hash on `subject_id`, independent of the outcome).

## 6. Implementation

- **Where:** `scripts/01_build_dataset.py`, new step after link validation: read the AR text of every valid link in
  chunks (as in `validate_links`), apply the frozen regex, write `addendum_pathology_correlation` (int8) and
  `has_unplanned_addendum` (int8). The regex lives in one place (`src/addenda/` or a constant in the build) and is
  imported everywhere else.
- **(c3):** `addendum_announced` is computed in the preparation step after C1 (needs `text_clean`), using the pattern
  constants from `src/addenda/text.py`.
- **Column roles:** `outcome` = `has_unplanned_addendum` (or the (c3) outcome after approval); `outcome_sensitivity` =
  `has_addendum`, (c3) / (c1) whichever is not primary, and later `has_addendum_excl_comparison` if type B is
  validated; `addendum_pathology_correlation`, `addendum_announced` = descriptive only.
- **Audit / split script:** report prevalence of all outcomes per partition (`02_audit_and_split.py`).
- **Build summary:** add aggregate counts of flagged addenda (total, by modality and by `anchor_year_group`;
  cells < 10 suppressed).
- **Version:** new build version; change-log entry in the analysis specification (§2, §8, §9).
- **Status (2026-10-14):** type A and c1 implemented in build v1.1.6-B-reviewed (BCR-3; rule `C7-v1` frozen); acceptance counts verified locally (type A 3,695 / 771 / 815; c1 14,192 / 3,031 / 3,096). c3 flags (announcement, comparison pending, BI-RADS 0, prior-film retrieval) are not implemented yet: they need `text_clean` and the C3 sections. Manual audit (§8) pending.
- **Status (2026-10-20):** the c3 flags are computed from `text_clean` of rule R1 (and R2 for the sensitivity analysis) by `scripts/08_text_features.py` (`F2-F5-v2`, final; the attending-review header that R1 keeps is not counted as an announcement), and the c3 column `has_unannounced_unplanned_addendum` = c1 and `marker_any` = 0 is written by `scripts/10_c3_outcome.py` to `outcome_c3_<rule>.parquet` (local), with `C3_OUTCOME_VERSION = "C7-c3-v1"` in `src/addenda/outcomes.py`. Train (rule R1): 12,846 positives, 0.801 %; the acceptance check against section 9 (12,850 ± 100, fixed before the first run) holds; `results/c3_outcome_summary.json`.
- **Column roles as implemented (2026-10-14, supersede the role sentence above, see change log C7-3):** `outcome` = `has_addendum`; `outcome_sensitivity` = `has_unplanned_addendum` (c1); `addendum_pathology_correlation` (type A) has role `excluded`, not `descriptive_only`, because it is derived from the addendum text (descriptive / audit use only, never a model input).

## 7. Acceptance checks (for the build)

- Row count unchanged; one row per RR.
- `has_unplanned_addendum` ≤ `has_addendum` for every row; flag = 0 for every report without addendum.
- Every valid link has an AR text (train: 17,887 / 17,887).
- Flagged addenda on train = **3,695** (same regex, same data); full data ≈ 3,695 × (all / train reports) ≈ 5,300.
- (c3): announced reports on train = **2,590**; unplanned positives among them ≈ 860. *As implemented (2026-10-20, rule R1, `F2-F5-v2`): 2,615 announced reports and 9,952 with any planned marker (EDA 2,590 and 9,932); the rule is applied to the cleaned text without the EDA priority "header, reference, announcement" (data-quality log H4). c3 train positives 12,846 (section 9: ≈ 12,850).*
- Prevalence of each outcome similar across train / validation / test (audit script).
- No AR text in `dataset.parquet`; build summary contains aggregates only.

## 8. Validation of the rule (manual audit, train only)

> **Audit design decided on 2026-10-19: see section 8.1.** The plan below is the proposal of 2026-10-01 and is kept as history; where it differs from section 8.1, section 8.1 applies.

- **Sample (stratified):** 50 flagged addenda (25 breast procedure, 15 other biopsy, 10 all other exams), 50 unflagged
  addenda from breast-procedure / biopsy exams, 50 random unflagged addenda from all other exams (incl. ≥ 20
  mammography). **Additionally stratify by period** (early vs late `anchor_year_group`) so that rule recall can be
  compared over time (§2.6: type-A share rises from 12 % to 31 %).
- **(c3):** additionally 30 original reports with a detected announcement (incl. conditional wording) and 20 with an
  "addendum" mention not classified as announcement → precision / recall of the announcement rule ("does the report
  announce that an addendum will follow?"); 30 reports with `comparison_pending` = 1 that received an addendum →
  share whose addendum is a comparison with the then-available images; 30 BI-RADS 0 / prior-retrieval reports with an
  addendum (same question); **40 unflagged addenda to biopsy-procedure reports** → recall of the type-A rule.
- **Labels:** A (pathology correlation) / B (comparison with prior or outside images) / C (other: correction,
  communication, additional findings, measurement, other); for (c3): announced yes / no.
- **Targets:** type-A rule precision ≥ 95 % and recall ≥ 90 % within biopsy exams, **in both periods**; announcement
  rule precision ≥ 90 %. If missed: refine the regex on a *new* train sample and re-validate. Report precision /
  recall with CIs in the thesis.
- The same sample provides a first estimate for a type-B rule.
- **Regex gap (decided 2026-10-19):** the 25 training addenda that contain "discordan…" and are not matched by the frozen rule (§5.1, note of 2026-10-14) are all read and labelled A / B / C in addition to the strata; the number that is type A is reported separately.
- Two reviewers for a subset (e.g. 30 addenda) → agreement (Cohen's κ).

### 8.1 Audit design (decided on 2026-10-19)

The plan above is the proposal of 2026-10-01 and is kept as history; where it differs, this section applies. Reasons for the change: 50 flagged items give a precision lower bound of at most 92.9 % even without an error (86.7 % per period, with 25 items each), so that plan could not demonstrate its own targets; and "recall within biopsy exams at least 90 %" is almost guaranteed by construction, because most addenda of biopsy exams are flagged by the rule even if every unflagged one were type A. The informative figure is the overall recall.

**Frame and scope.** Training split only, fixed seed; sample ids and labels stay local and are never committed. Validation and test texts are never read. The frame is the 17,887 training addenda: 3,695 flagged by the type-A rule (`C7-v1`) and 14,192 unflagged (c1). The 25 "discordan" addenda that the rule does not match (section 5.1) are taken out of the unflagged frames and all read as a separate census stratum; the number of them that are type A is reported separately and enters the recall estimate as a known count. The split of the unflagged addenda into biopsy exams and other exams, and the counts per stratum and period, are confirmed by a local frame count (aggregates only, cells below 10 pooled) before the draw. If a cell has fewer items than its allocation, all its items are read and the difference is moved to the other period of the same stratum; this is decided from the frame counts alone and written down before the draw.

**Stage 1: type A and type B (can start now).** It needs only the addendum text, the original report as written and the exam name, so the choice between the text rules R1 and R2 does not matter.

| Stratum | Items |
|---|---|
| flagged by the type-A rule | 150 |
| unflagged, from biopsy exams | 100 |
| unflagged, from other exams | 200 |
| "discordan" gap (census) | 25 |

Each of the first three strata is split into an early and a late period with equal allocation. The periods are the coarse set of `addenda.periods` (decision log, period bins): early is up to 2013 (the first two bins), late is 2014 onwards, fixed before the draw and moved by one bin edge only for the reason given above. At most one item per patient in each cell (two-stage draw, see "Tools, draw and seal"), so a cell is not clustered. The sample is drawn once and read in a fixed random order, so that any initial part is itself a valid stratified random sample: stopping early costs precision, not validity. Overall estimates are weighted by the inverse inclusion probabilities.

**Readers and protocol.** One reader labels all items; a second reader independently labels a random 60 of the main sample. This is how the "two independent annotators" of the change log (K1) are read here: the agreement is estimated on a random subset, and the labels outside it rest on one reader, which the thesis says. Readers are blind to the rule's flag, the stratum and the period, and read in shuffled order. Labels: A (pathology correlation), B (comparison with prior or outside images), C (other), unclear, plus a tick "also contains A". A guideline with made-up examples is written and frozen before the first label; the frozen file is committed as `docs/audit_reading_guideline_v1.0.md` (it holds no report text) and its hash is the one in the seal. The primary agreement measure is Cohen's kappa for A versus not A with a bootstrap 95 % interval; the three-class kappa is secondary. The kappa is reported whatever its value; if the agreement is clearly poor, the guideline is revised and the thesis says so. *Decided 2026-10-20 (before the draw): "clearly poor" means a kappa for A versus not A below 0.6. Because the hash of the guideline is part of the seal, a revision is handled like this: the revised guideline gets its own hash, recorded next to the seal before any item is read again; all items are relabelled with it; both results are reported. Kappa uses the labels of the two readers as given (before consensus); items that either reader labelled "unclear" without the tick are left out of the kappa. The raw percentage of items on which the two readers agree is reported next to the kappa, because a kappa can be low when one class is rare although the readers agree on most items.* Disagreements in the 60 are discussed and the consensus label is used; if there is none, a third reader (the supervisor) decides. Readers are credentialed PhysioNet users on the data use agreement, working locally. *Decided 2026-10-20 (before the draw): the first reading is shared by two readers. Reader A labels the odd item numbers and reader B the even ones; the reading order is a stratified random order in every initial part, so each half is a random sample of every cell. Of the random 60, each reader reads a second time the items that the other one labelled first, without seeing the label. Each reader draws the sample on his own computer from his own copy of the data (the draw is deterministic and the seal must be the committed one); sheets and report text are never passed on, only labels (item number, label, ticks) without comments, by `tools/audit_split_readers.py`. The agreement is then that of the two readers, and the thesis says that two readers share the first reading, so that a difference between them is part of the noise of the estimates.* *Changed 2026-10-21, before any label was read: the first reading stays shared (reader A: Ben, odd item numbers; reader B: Afonso, even ones), but the random 60 are read a second time by a third reader, João, instead of crosswise by A and B. João reads the second-reader sheet written by the draw (`audit_reading_sheet_reader2.csv`, the 60 items in their own order), on his own computer after reproducing the sealed draw, without seeing the labels of A and B; the second-reading rows of the sheets of A and B stay empty. The kappa is then the agreement between João and the first reading (A or B, whichever labelled the item), which is closer to the "two independent annotators" of the change log (K1) than the crosswise design. João passes on only item numbers and labels (no text, no comment). In the analysis, the primary labels come from `tools/audit_split_readers.py merge` and the second labels from João's export.* *Changed back 2026-10-22, before the analysis was run: João was not available, so the crosswise design of 2026-10-20 was used. Of the sealed random 60, Afonso read a second time the 35 items that Ben labelled first and Ben the 25 that Afonso labelled first, each without seeing the other's label. The items are those of the seal; only the readers changed. Both label files come from `tools/audit_split_readers.py merge`; the kappa is the agreement between the two first readers, and the thesis says so.*

**Pilot (decided 2026-10-20, before the guideline is frozen).** The two readers first read the same 20 training addenda with the candidate guideline: 8 flagged by the rule, 6 unflagged from biopsy exams and 6 unflagged from other exams, at most one per patient, drawn with their own fixed seed (`addenda.audit_pilot`, `audit-pilot-v1`) from the training frame without any item or patient of the audit sample (the audit draw does not depend on the guideline, so the sample is known before the freeze; the census items are all in the sample, so none is a pilot item). The aim is to find rules that are ambiguous in real text and to correct the guideline before it is frozen; with 20 items the agreement is only indicative and nothing from the pilot enters the audit estimates. Report text stays local; only item numbers and labels are exchanged (`tools/audit_pilot.py`). *Result (2026-10-20):* the two readers agreed on 17 of the 20 items (label and tick) and on 18 of 20 for A versus not A (kappa 0.79, indicative only). The three differences were settled in a discussion as reading slips of one kind: a recommendation or an added comment read as a pathology result. No rule was found to be ambiguous, and no second pilot is done. The guideline was clarified before it was frozen: a new test (label A needs a stated result; a recommendation, a plan, a guideline citation or a remark is not a result, rule 9), the statement that the trigger of the addendum and not the length of the text decides the label, rule 6 made explicit, and rule 3 limited to concordance between a pathology or procedure result and the imaging. The thesis says that a pilot was done and that the guideline was clarified after it.

**Definitions used in the analysis (decided 2026-10-20, with the reading guideline).** An addendum counts as type A when the reader labels it A or ticks "also contains A": the rule flags the presence of a pathology correlation, not its being the main purpose. Items labelled "unclear" are left out of the primary estimates and their number is reported; as a sensitivity analysis they are counted once as type A and once as not type A, which gives the two extreme values of the precision and of the recall. The consensus label is used for the 60 items read twice; the other items rest on the first reader. *Added 2026-10-20 with the stage-1 analysis:* the consensus labels of the double-read items that disagree are written to `audit_consensus.csv` in the local audit folder (item number of reader 1, label, tick); type B is the label B; *decided 2026-10-20 (guideline rule 2):* an addendum that announces a pathology result still to come, without a result and without a concordance statement, is labelled C with the comment `pending`; a sensitivity analysis counts these items once as type A (precision and recall), so that the choice of the label does not decide the result unseen; the recall within biopsy exams compares the flagged addenda of biopsy exams (exam-name pattern of section 2.1) with all type-A addenda of biopsy exams (flagged, the unflagged-biopsy stratum and the census items of biopsy exams).

**Tools, draw and seal.** The frame count (`tools/audit_frame_counts.py`) and the draw (`tools/audit_draw_sample.py`, functions in `src/addenda/audit_frame.py`) run locally on the training split. The exam groups are those of the EDA (section 2.1: breast procedures and other biopsies are the biopsy exams); the periods are `early` (up to 2013) and `late` (2014 onwards) from the exam period of `addenda.periods`. The seed is a constant of the module (`AUDIT_SEED`), not the per-person seed of `config.yaml`. *Draw version 2 (2026-10-20, `audit-frame-v2`, decided before any draw):* in every cell a simple random sample of the cell's patients is drawn, then one of the patient's addenda in that cell at random; the cells are drawn independently, so a patient can appear in two cells (the census does not use up patients either). The weight of an item is the inverse of its exact inclusion probability: the number of patients of the cell divided by the number drawn, times the number of the patient's addenda in the cell; estimates are Hajek ratios. The first version (cells from the smallest to the largest, at most one item per patient in the whole sample, weight = frame size of the cell divided by the number drawn) was replaced because its weights were biased: a simulation on the training frame with 1,000 draws (`tools/audit_weight_check.py`, aggregates only) showed a bias of up to 1.69 percentage points, against at most 0.43 for version 2 (the rest is the small-sample bias of the ratio estimator). The reading order interleaves the cells in proportion to their size, so that every initial part is a stratified random sample. The draw writes a seal (SHA-256 of the sample, the seed, the version and the hash of the frozen reading guideline, computed with line endings normalised so that the same file gives the same hash on every computer) to `results/audit_seal.json`, which is committed before any item is read; ids, texts, sheets and labels stay in the local folder and are never committed. A sample that has been sealed is not drawn again. The draw stops if a sampled report has more than one addendum. *Done: the stage-1 sample (475 items, seed 20261019) was drawn and sealed with the hash of `docs/audit_reading_guideline_v1.0.md` before any item was read (`results/audit_seal.json`, commit `12ec609`).*

**Analysis (written 2026-10-20, before any label is read).** `tools/audit_stage1_analysis.py` with the functions in `src/addenda/audit_analysis.py` (`audit-stage1-analysis-v2`) and synthetic tests. Before it computes anything it checks that the guideline file matches the sealed hash, that the key matches the sealed sample, and that the weights of the key match the frame rebuilt from the data. It merges reader 1, reader 2 and the consensus file and computes the estimates and targets of this section, the census counts and the "unclear" sensitivity analysis. With `--allow-partial` it analyses the longest labelled initial part of the reading order (see "Stage 1"). It writes the exact result to the local audit folder and `results/audit_stage1_summary.json` (no ids; counts of 1 to 9 hidden) for the repository. *Interval methods, decided 2026-10-20 (before the draw):* precision (overall and per period): 95 % Wilson interval with the effective sample size of the weighted estimate (linearised variance with finite-population correction); Wilson reproduces every number of the targets below (97.5 % with no error, 95.1 % per period, up to 7 errors keep 90 %). Overall recall, recall within biopsy exams and the type-B shares: posterior draws within the six cells (census fixed): the rate of a cell has a Jeffreys posterior, the unread addenda of the cell are drawn from it (so the finite-population correction is built in and a cell read in full has no uncertainty), 2,000 draws, fixed seed, 95 % percentile intervals, extended if necessary to contain the point estimate. Version v1 used a percentile bootstrap here. It was replaced on 2026-10-20, before any label existed, because the bootstrap gives an interval of width zero when no type-A addendum is found among the unflagged ones, which is the case in which the rule is best: on synthetic data with the sizes of the real frame, no miss in 300 unflagged items gave a recall of 100 % with the interval 100 % to 100 %, whereas the posterior interval starts at about 94 %. Kappa: bootstrap over the double-read items, with the raw percentage agreement. With two readers sharing the work, `tools/audit_split_readers.py merge` writes the two label files that the analysis reads through `--primary-labels` and `--second-labels`; the summary states which design was used.

**Targets.**

1. Precision of the type-A rule: point estimate at least 95 % and lower end of the 95 % interval at least 90 %; the early and the late period are reported separately, and a gap of more than 10 points goes to discussion.
2. Overall recall of the type-A rule (all unflagged strata and the census, weighted by the frame counts): point estimate at least 90 %, reported with its 95 % interval. The lower end of the interval is not a pass criterion (see below).
3. Recall within biopsy exams is reported, not a pass criterion.

With 150 flagged items and no error the lower bound of the precision is 97.5 % (95.1 % per period of 75 items), and up to 7 errors keep it at 90 % or more. The recall is harder to bound: with 200 unflagged items from other exams, 100 from biopsy exams and no missed type-A addendum, the lower end of the 95 % interval is at best about 93 %; one missed addendum brings it to about 90 % and two to about 88 % (assuming that none of the 25 "discordan" addenda is type A and that every flagged addendum is type A, so the real bound can only be lower). The sample therefore cannot show a lower end of 90 % unless the rule misses almost nothing; for a true missed rate of 0.5 % in the other exams, the chance of finding at most one in 200 is about 74 %. This is why the lower end of the recall is reported and is not a pass criterion. If a target is missed, the rule is refined on a new training sample, re-audited and frozen before the test set is used (ground rule 6); `has_addendum` is unaffected either way. If the time runs out, c1 stays a candidate classification and the thesis reports its estimated precision and recall with intervals, with no change of scope.

**Result of stage 1 (2026-10-22).** All 475 items read. Fewer than 10 of the 60 double-read items disagreed (label or tick); the two readers agreed on their consensus labels before the analysis was run. Precision of the type-A rule 0.997 (95 % interval 0.983 to 0.999; target: point at least 0.95 and lower end at least 0.90), overall recall 0.913 (95 % interval 0.828 to 0.940; target: point at least 0.90, the lower end is reported, not a pass criterion), kappa for A versus not A 0.895 (95 % interval 0.757 to 1.0; not clearly poor, threshold 0.6), raw agreement 94.8 %. All targets are met. The recall depends on how the addenda labelled "unclear" (fewer than 10 items) are counted: 0.913 in the main analysis, 0.862 if they are counted as type A and 0.914 if they are counted as not type A. The recall target (point estimate at least 0.90) is met in the main analysis and in the second case, but not in the first; the precision is 0.997 in all three. Because the unflagged strata are sampled, a few items weigh much in the recall. The kappa and the raw agreement rest on the double-read items for which neither reader answered "unclear" without the tick "also contains A" (58 of the 60); the other double-read items are left out of the agreement, as set before the draw (section 8.1, "Readers and protocol"). The per-period precision, the recall within biopsy exams, the type-B share, the census and the "unclear" and "pending" sensitivity analyses are in `results/audit_stage1_summary.json`; exact small counts stay in the local result file.

**What the audit cannot show.** Whether a pathology correlation is irrelevant for quality review (change log K3); that needs a clinician. The wording stays "pathology-correlation addenda" and "consistent with planned", never "irrelevant". Optional: a clinician reads 20 to 30 type-A addenda and the 25 "discordan" ones.

**Stage 2: the c3 flags (after rule v2).** It starts when the flags are final (rule v2). *The flags are final since 2026-10-20 (`F2-F5-v2`), so stage 2 can be prepared.* Sizes: 80 reports with a detected announcement (target: lower end of the 95 % interval of the precision at least 90 %; 35 items is the minimum with no error, 60 tolerate one error, 80 tolerate two); 40 reports with an addendum mention that the rule did not flag (recall of the announcement rule); 30 reports with `comparison_pending` and an addendum, and 30 reports with BI-RADS 0 or prior-film retrieval and an addendum (each estimates a share, no target). The 40 unflagged addenda to biopsy-procedure reports of the original plan are part of the stage-1 biopsy stratum.

*Stage-2 design, decided 2026-10-21 (before any stage-2 draw):*

- **Frame and strata.** Training reports, addendum-only reports excluded, flags of `text_features_R1.parquet` (`F2-F5-v2`). Four exclusive strata in this priority: `announced` (announcement flag = 1; 80); `mention_not_announced` (the cleaned text mentions an addendum outside an attending-review header, flag = 0; 40); `pending_unplanned` (comparison pending and c1 = 1, not in the first two; 30); `birads_retrieval_unplanned` (BI-RADS 0 or prior-film retrieval and c1 = 1, not in the first three; 30). The last two are restricted to c1 positives because c3 removes only c1 positives; reports already in the first two strata are left out of them, so their shares describe the marker reports without an addendum mention.
- **Draw.** As in stage 1 (version 2): in every stratum a simple random sample of patients, then one report each; weights = inverse exact inclusion probabilities; Hajek estimates; a reading order that is a stratified random sample in every initial part; own seed (`STAGE2_SEED` = 20261021), own seal (`results/audit_stage2_seal.json`, `audit-stage2-v1`) with the hash of the frozen stage-2 guideline. Every reader draws on his own computer and must reproduce the committed seal.
- **What a reader sees.** The report text as the rule saw it (`text_clean`, rule R1) and the addendum, or `(no linked addendum)`; no stratum, no flag. Two questions for every item: `q1_announced` (does the report say that an addendum will follow? answered from the report alone, before the addendum is read) and `q2_planned` (only with an addendum: does it deliver what the report said was still outstanding at signing?); answers yes / no / unclear. *Changed 2026-10-23, before any draw and before the pilot:* the reading is in two parts so that q1 cannot be influenced by the addendum. Part 1 (`sheets --part q1`) holds the report only; part 2 (`sheets --part q2`) is written only when every q1 answer is saved and holds the addendum and the q1 answers; the part-1 file becomes read-only and the export refuses a sheet whose q1 answers differ from it. The pilot uses the same two parts.
- **Readers.** One primary reader on all 180 items (João). Second readings: a random 60, 30 for each of two second readers (A: Ben, B: Afonso), done as time allows; any part of them is usable. Kappa on `q1_announced` is primary, on `q2_planned` secondary, each with the raw agreement; "clearly poor" means kappa below 0.6 and is handled as in stage 1. Disagreements go to `audit_stage2_consensus.csv`; the supervisor decides if there is no agreement. *Change (2026-10-25, after the draw and before any stage-2 item was read):* the second readings are done by one second reader in both roles A and B (60 items) instead of two readers with 30 items each. The second reader is not the primary reader, and the two do not see each other's answers before both have exported theirs. The sample, the seal and the guideline are unchanged; the agreement is still estimated on the same 60 pairs. Limitation to state in the thesis: the second reader took part in drafting the guideline decisions and in the pilot reading, so agreement may be higher than with a reader who had no part in them. *Change (2026-10-26, after the draw and before any stage-2 item was read):* the primary reading of all 180 items was done by Ben instead of João; the sample, the seal and the guideline are unchanged.
- **Pilot.** Before the stage-2 guideline is frozen, the primary reader and one second reader answer the same 20 training reports that are not in the stage-2 sample (8 announced, 4 mention not announced, 4 pending, 4 BI-RADS 0 / retrieval; at most one per patient; no report and no patient of the sample; own seed 20261022, `audit-stage2-pilot-v1`) with the draft guideline, and compare (`tools/audit_stage2_pilot.py`, functions in `src/addenda/audit_markers.py`). The stage-2 sample does not depend on the guideline, so it is known before the freeze. The aim is to find ambiguous rules; with 20 reports the agreement is indicative only and nothing from the pilot enters the estimates. Report text stays local; only item numbers and answers are exchanged. The guideline may be clarified after the pilot, then it is frozen and committed as `docs/audit_stage2_guideline_v1.0.md`. *Result (2026-10-25):* the primary reader and a second reader answered the same 20 reports, each in the two parts. They gave the same answer to the first question for all 20 reports and to the second question for 11 of the 12 reports with an addendum (kappa indicative only). The one difference was settled in a discussion as a reading slip of one reader; no rule was found ambiguous and the guideline was frozen unchanged after the pilot. Nothing from the pilot enters the estimates. The thesis says that a pilot was done.
- **Analysis** (`tools/audit_stage2.py analyse`, functions in `src/addenda/audit_markers.py`, written before any answer exists). Precision of the announcement rule = share of `q1_announced` = yes in `announced` (Wilson with effective sample size and finite-population correction; target: lower end at least 90 %; with 80 items up to two errors keep it). Recall of the announcement rule = true announcements in `announced` divided by those in `announced` and `mention_not_announced` (Jeffreys posterior draws with a finite-population draw, 2,000 draws); announcements that do not use the word "addendum" are outside this frame, so this recall is an upper bound and the thesis says so. Share of planned addenda (`q2_planned` = yes) in each stratum, reports with an addendum only. "Unclear" answers are left out and counted both ways as a sensitivity analysis. `--allow-partial` analyses the longest answered initial part. Repository summary: `results/audit_stage2_summary.json` (no ids, counts of 1 to 9 hidden).
- **Use of the result.** c3 can become the headline outcome only if stage 1 meets its targets, the announcement precision meets its target, and the four conditions of section 13 hold. Otherwise c3 stays exploratory and the thesis reports the stage-2 estimates with their intervals.

**Result of stage 2 (2026-10-27).** All 180 items were read by the primary reader and 60 of them by a second reader; the differences between the two readers on the second question were settled by consensus before the analysis was run (the guideline was not changed). Precision of the announcement rule 0.989 (95 % interval 0.941 to 0.998; target: lower end at least 0.90, met). Recall of the announcement rule 0.9975 (95 % interval 0.9935 to 0.9992); this is an upper bound, because announcements that do not use the word "addendum" are outside the frame. Kappa on the first question 1.0 (the two readers gave the same answer in all 60 double-read items, so the interval has no width); kappa on the second question 0.669 (95 % interval 0.197 to 1.0; raw agreement 90.3 % on 31 double-read items with an addendum); not clearly poor (threshold 0.6). Share of planned addenda (second question = yes) among the reports with an addendum: `announced` 0.930 (95 % interval 0.769 to 0.982; 35 reports), `pending_unplanned` 0.781 (0.622 to 0.886; 30), `birads_retrieval_unplanned` 0.594 (0.420 to 0.747; 29); `mention_not_announced` has fewer than 10 reports with an addendum, so no estimate is shown. No answer to the first question was "unclear"; fewer than 10 answers to the second question were. The second question has no pre-set target, so these shares are descriptive. The planned share is a lower bound, because an addendum that delivers the outstanding item and also corrects the report counts as not planned (`mixed`). After the first analysis run and before the summary was committed, the tool was changed so that a share resting on fewer than 10 reports with an addendum is not shown (small-cell rule; test in `tests/test_audit_stage2_tool.py`). The announcement target of this section is met; the decision on the scope was taken afterwards (section 13). Aggregates: `results/audit_stage2_summary.json`.

## 9. Expected effect (train)

- (c1): positives 17,887 → **14,192**; base rate 1.115 % → **0.884 %**.
- (c3, extended) in addition: **1,338** unplanned positives in 9,932 planned-marker reports become 0 (EDA 7.3c) →
  ≈ **12,850** positives, base rate ≈ **0.80 %** (train, addendum-only reports excluded).
- Intervention, mammography and unknown lose most of their excess rate; CT becomes the largest source of positives
  (34.7 %), followed by X-ray (22.5 %).
- Exam-context queues become much weaker (main exam at 3 %: lift 10.5 → 5.3, recall 31.6 → 15.9 %; modality: lift
  6.2 → 2.8) → more of the signal must come from text and exam details; lower headline metrics, but closer to the QA
  question.
- The outcome becomes more stable over time (no monotone drift of the unplanned rate).
- Heuristic baseline, base rate in §8 of the spec and all EDA rate tables are recomputed for the new outcome
  (EDA continues with both outcomes in parallel).

## 10. Sensitivity analyses

1. **Original outcome** `has_addendum` (size of the definition effect — reported side by side).
2. **(c3) vs (c1):** with / without announced addenda (whichever is not primary).
3. **Excluding type B** (once a type-B rule is validated): addenda about comparison with prior / outside images not
   counted as positives.
4. **Stratified results:** biopsy / breast-procedure exams vs all other exams.
5. **Performance by period** (`anchor_year_group`) on the test set, for both outcomes.
6. Existing sensitivity analyses of spec §9 (text cleaning C1 R2, admission variables, report volume) run on the
   primary outcome.

## 11. Interactions with other decisions

- **C1 (inline addenda in the RR text):** main rule R1 (decision record C1, section 11; R2, which also truncates attending-review blocks, is the sensitivity analysis): plain inline headers are truncated
  (post-signing content), announcements are **kept** in the text because they are written at signing. C1 therefore
  does not remove the announcement signal; (c3) is the outcome-side answer to it. (c3) uses `text_clean` and the C1
  pattern constants.
- **G13 (`unknown` exam type):** about half of its excess rate was type A; EDA 2.3 shows the remainder is tied to
  de-identified exam names (94 % of `unknown`) → limitation, no further action.
- **Fairness (spec §10):** report subgroup results for the primary outcome; note the effect of type A on sex
  differences.

## 12. Open questions for the team

- [x] 1. Approve (c1) as primary outcome, with the original outcome as sensitivity analysis?
      **Decided on 2026-10-19: no.** `has_addendum` stays the reference outcome; c1 and c3 are exploratory and always reported alongside; the scope can change only by the rule in section 13.
- [x] 2. Type B (comparison with prior / outside images): QA-relevant (keep as positive) or planned (exclude after
      validation)? Proposal: keep in primary for now; exclusion as sensitivity analysis.
      **Decided on 2026-10-19:** type B stays a positive in the reference outcome `has_addendum` and in c1 (c3 removes only the marker-based cases defined in §5.1); it is labelled B in the manual audit (§8); a validated type-B rule, if one is built, is used only for an exclusion sensitivity analysis (§10, point 3).
- [x] 3. Who runs the manual-audit validation (§8), and can it be combined with the planned audit pilot?
      **Answered:** stage 1: first reading shared by Ben (odd items) and Afonso (even items), second reading of the random 60 crosswise by the two first readers (João was planned on 2026-10-21 but was not available; changed back on 2026-10-22); stage 2: primary reading of all 180 items by Ben (João was planned on 2026-10-21; changed on 2026-10-26, before any stage-2 item was read), second readings of the random 60 by one other reader in both roles (section 8.1; decision log of 2026-10-21, 2026-10-25 and 2026-10-26). Each stage has its own pilot.
- [x] 4. Who implements the build change, who reviews (PR)?
      **Answered:** implemented by the data-preparation team in build v1.1.6 (BCR-3) and accepted on 2026-10-19 (section 13).
- [x] 5. Re-run of the reproducibility check after the new build.
      Defined on 2026-10-19: an independent re-run of 01, 02 and `verify_bcr3.py` on a clean checkout that must match the closing-check table of BCR-3. Run by Ben on 2026-10-20 (build 1.1.7, all checks passed). **Accepted by the team on 2026-10-27 as the clean checkout; closed.**
- [x] 6. Adopt (c3) — addenda announced in the report, whose comparison was not possible at signing, or after BI-RADS 0 / prior-film retrieval, count as planned — into the primary outcome if the announcement
      rule reaches ≥ 90 % precision in the audit?
      **Decided on 2026-10-19: not now.** c3 stays an exploratory variant; stage 2 of the audit (section 8.1) measures the announcement rule (target: lower end of the 95 % interval of the precision at least 90 %). Adopting c1 or c3 as the headline outcome follows the rule of section 13.

## 13. Decided on / by

_Filled on 2026-10-19 (date, chosen option, deviations from this proposal). The scope of the outcome was decided on 2026-10-27 (last entry of this list)._

- **2026-10-19, type-A rule gap:** the type-A rule stays frozen (`C7-v1`); the 25 "discordan" addenda stay unplanned (c1) and are all read in the manual audit (sections 5.1 and 8).
- **2026-10-19, type B:** type B stays a positive in `has_addendum` and c1; it is labelled B in the audit; a validated type-B rule is used only for an exclusion sensitivity analysis (section 12, Q2).
- **2026-10-19, reference outcome:** `has_addendum` stays the reference outcome (change log of 2026-10-11, entries C7-1 to C7-9; the change log wins over the body of this record); c1 and c3 are exploratory and always reported alongside. The scope can change only if all four hold: (1) the audit meets the targets of section 8.1; (2) the team records the change in the decision log (`docs/decision_records/decision_log.md`); (3) it happens before any evaluation on the test set; (4) the results for `has_addendum` stay in every table. Deviation from this proposal: c1 is not the primary outcome (section 12, Q1) and c3 is not adopted (Q6).
- **2026-10-19, audit design:** audit in two stages with the sample, targets and protocol of section 8.1. Deviations from section 8: sizes (150 / 100 / 200 instead of 50 / 50 / 50), the precision target as a lower bound, the overall recall as an estimate with its interval, the biopsy recall reported and not a pass criterion, the periods reported separately instead of required in both, a second reader on 60 items instead of 30, and the 25 "discordan" addenda read as a census stratum.
- **2026-10-19, acceptance of BCR-3:** the implementation of BCR-3 is accepted (the two columns are implemented as specified and verified), not the claim that type A is planned or irrelevant for quality; open condition: the independent re-run of section 12, Q5 (met; accepted on 2026-10-27).
- **2026-10-19, data handling:** the use of the addendum text, the local audit files, the pooling of small cells and the training-only scope are fixed in the specification (sections 1 and 11); ground rule 2 is amended in the handover (section 1).
- **2026-10-20:** c3 materialised (`C7-c3-v1`, section 6); audit draw version 2 with exact weights, guideline hash independent of line endings, stop on a report with two addenda (section 8.1); stage-1 analysis with its interval methods and the kappa threshold 0.6 (section 8.1). Entered in the decision log.
- **2026-10-20:** pilot reading of the guideline done (20 items, 17 of 20 equal); guideline clarified (test for label A, rules 3, 6 and 9), frozen guideline committed as `docs/audit_reading_guideline_v1.0.md`; reading of the label sheets made robust to empty rows, workbooks saved as CSV and UTF-16 (section 8.1).
- **2026-10-21:** stage-1 sample drawn and sealed (commit `12ec609`); second reading of stage 1 by a third reader instead of crosswise, decided before any label was read; stage-2 design, pilot and tools decided before any stage-2 draw (section 8.1). Entered in the decision log.
- **2026-10-22:** stage 1 read, consensus of the disagreeing double-read items, analysis run: all targets met (section 8.1, "Result of stage 1"). Second reading crosswise by the two first readers instead of João (section 8.1, "Readers and protocol"). Entered in the decision log.
- **2026-10-25:** stage-2 guideline frozen (version 1.0, after the pilot, unchanged); stage-2 sample drawn and sealed (commit `e88becc`; 180 items: 80 / 40 / 30 / 30, 60 second readings; `audit-stage2-v1`, seed 20261021) before any item was read; second readings by one reader in both roles A and B instead of two readers, decided after the draw and before any item was read (section 8.1, "Readers"). Entered in the decision log.
- **2026-10-27:** stage 2 read (180 items, 60 double-read), consensus of the differences on the second question, analysis run: the announcement target is met (section 8.1, "Result of stage 2"). Entered in the decision log.
- **2026-10-27, scope of the outcome:** `has_addendum` stays the reference outcome, as in the research question; c1 and c3 stay in every main table alongside it, and no outcome is promoted to the headline: the scope of the outcome is not changed. Reasons: the announcement part of c3 is validated by stage 2 (precision 0.989, lower end of the 95 % interval 0.941), but a planned addendum follows the BI-RADS 0 and prior-retrieval markers in only about 59 % of the cases (pending comparison about 78 %), and the second question had no pre-set target; c3 is defined by markers in the report text that the text models also read, so part of a model's gain under c3 can be the model recovering the marker rule; keeping the reference outcome leaves a later change open before any test-set evaluation (C7 section 13), whereas lowering a headline after seeing results would not. To add to the modelling plan: a sensitivity analysis with c3 without the BI-RADS 0 and prior-retrieval markers, and a baseline that uses the marker flags only, next to B0 to B3. The c3 variant without these two markers was defined after the stage-2 result was known and is reported as a post-hoc, exploratory sensitivity analysis. Entered in the decision log.
- **2026-10-28:** primary reader of stage 2 recorded (Ben instead of João, decided 2026-10-26 before any stage-2 item was read); the re-run of BCR-3 (section 12, Q5) was accepted as the clean checkout on 2026-10-27, so the acceptance of BCR-3 is closed. Entered in the decision log.
