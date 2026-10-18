# EDA findings — MIMIC-IV radiology addenda

**Status:** EDA complete (Chapters 0–10), 2026-10-01. Notebook `notebooks/exploration/03_eda.ipynb` (branch `02_EDA`).
**Data basis:** training split only — 1,604,680 original reports (RR), 165,872 patients, 17,887 positives (1.1147 %); patient-level hash split 70 / 15 / 15. Validation and test were not inspected. Text analyses (Chapters 5–9) on the provisional cleaned text (C1), 14 addendum-only reports excluded.
**Privacy:** aggregates only; cells < 10 suppressed (positives and negatives); no report text, note IDs or placeholders.
**Framing:** predictive (associations, not causal effects).

**Outcome definitions used throughout**

| name | definition | base rate (train) |
|---|---|---|
| `has_addendum` (original) | RR has a valid linked addendum | 1.115 % |
| **c1** (`addendum_unplanned`) | linked addendum that is not a radiology–pathology correlation (type A, regex on the AR text) | 0.884 % |
| **c3** (`addendum_c3`, proposal) | c1 and no planned marker in the RR (announcement, comparison not possible at signing, BI-RADS 0, prior-film retrieval) | ≈ 0.80 % |

**Method for "effect beyond exam type":** indirect standardisation (O/E) by main exam (× exam lines / care setting), marginal and exploratory (Chapters 2–8); joint check in a multivariable logistic regression with main-exam offset and patient-clustered SEs (Chapter 9).

---

## 1. Data checks (Chapter 1)

- Reports per patient strongly skewed (median 4, IQR 2–11, p99 76); positives spread over 13,919 patients, 80 % with exactly one positive → patient-level split and patient-clustered uncertainty (G1).
- Admission-based / fairness variables: one structural gap of 810,993 reports (50.5 %) without a linked stay, not six separate missing patterns (G2, G17).
- Build consistency confirmed (exam lines vs `main_exam_unknown`, `short_report`, age cap) (G3); no default-midnight times (G5); `approx_exam_year` partly outside 2008–2019 and ≈ 1 year too early (G4, G11).
- `language_group` mislabels "?" as `non_english` (G7); several build columns are redundant by construction (G8).

## 2. Outcome and exam context (Chapter 2)

- Rates differ strongly by modality (spread factor 17 under `has_addendum`, 6 under c1).
- **Type A — planned pathology correlations:** breast procedures (rate 56.6 %) and other image-guided biopsies (13.0 %); the AR-text rule flags 3,695 of 17,887 positives (20.7 %). Under c1 only intervention (6.86 → 2.48 %), mammography (3.84 → 2.25 %) and unknown (2.45 → 1.30 %) change; best modality lift 6.2 → 2.8.
- Remaining addenda: comparison / prior images 15.5 %, communication 15.8 %, correction 9.3 %, measurement 7.2 %; 56.6 % match no keyword; 69 % of remaining mammography addenda mention comparison (candidate type B).
- `unknown` exam type (1.1 %) is informative but almost entirely a de-identification artefact (G13).
- Exam lines: clear dose–response (unplanned 0.74 / 1.47 / 3.08 % for 1 / 2 / ≥ 3 lines) (G6).
- Exam-name queue at 3 % capacity (in-sample): lift 10.5 / recall 31.6 % under `has_addendum` vs 5.3 / 15.9 % under c1 → about half of the apparent performance is planned addenda.
- → decision record **C7**.

## 3. Time and patient factors (Chapter 3)

- Hour of day: both outcome curves identical 17–6 h, diverge 7–16 h (type A follows daytime biopsies); late-night excess persists after standardisation.
- Type-A share of addenda rises over time (11.7 % ≤ 2009 → 30.7 % ≥ 2016; periods of the start-year rule, the same reports as ≤ 2010 → ≥ 2017 with the midpoint rule, re-checked); unplanned rate stable (O/E 0.92–1.06) (G15).
- First report of a patient and young age show excess risk beyond exam type; number of previous reports as candidate feature (G16).
- Mild clustering of positives within patients beyond volume and exam mix (O/E 1.16 / 1.07) (G1).

## 4. Care setting and admission variables (Chapter 4)

- Care setting is explained by the main exam (O/E ≈ 1.00 / 1.07 / 0.98); missing `hadm_id` ≈ MAR given exam type → admission variables add little and stay sensitivity-only.
- Label `no_admission` means "not linked to a stay" (G17).

## 5. Inline addenda and text cleaning (Chapter 5)

- MIMIC text is **hard-wrapped (~80 characters)**: the build flag `inline_addendum_section` is inflated (only 34 % true headers) (G18).
- Mention types (3,264 reports with "addendum"): plain ADDENDUM header followed by a colon (395; ~95 % without linked AR → leakage + label noise), "ADDENDUM AT ATTENDING REVIEW" (149), references to an existing addendum (12), **announcements** written at signing (2,590; rate 49.9 % / 33.1 %), other (118) (G19, G20).
- Announced pathology addenda are almost all type A (88.6 % vs 1.4 %) → independent confirmation of the type-A rule.
- Truncating at headers barely reduces the "addendum" signal (positive/negative ratio 65 → 79): it comes from announcements → outcome-side answer (C7 c3).
- 14 addendum-only "original" reports (G22); Unicode whitespace (G21).
- → decision record **C1** (R1 in the EDA; **revised to R2** after Chapter 7).

## 6. Text structure (Chapter 6)

- Length: positives about twice as long (median 237 vs 113 words, d = 0.67; c1 0.54), mostly exam type; **relative length within the exam** informative (longest quintile ≈ 1.5× the middle).
- Short reports (4,320): fewer type-A, more unplanned addenda (O/E 1.36); breast-US short reports refer to a combined mammography report; no fragments → **C2** keep + flag.
- Sections: 99.4 % of reports have upper-case headers (wrapping-robust); most sections mark exam type; missing IMPRESSION not a quality signal (O/E 1.01) → **C3**.
- **Weak structure** (0–1 core sections, older template): unplanned O/E 1.47 after standardising for exam type and period (G23).
- **Comparison not possible at signing** (4,016): unplanned O/E 8.04, no type A → planned comparison addendum; "none" 1.24 vs "prior referenced" 0.86; "none" overlaps with the first-report effect (G24).

## 7. Language indicators (Chapter 7)

- Six language families associated with unplanned addenda beyond exam type (O/E 1.22–1.45): clinical correlation, recommendation, preliminary read, hedging, communication, technical limitation; they accumulate (≥ 3 families: O/E 1.61), but 64 % of reports contain none.
- Night effect not explained by language; ≈ 2/3 of the first-report effect is the missing comparison.
- Term analysis (weighted log-odds, informative Dirichlet prior, negatives matched on exam type) exposed further planned markers: **BI-RADS 0** (O/E 6.06) and **prior-film retrieval** (6.48) → c3 = 9.4 % of unplanned positives (G25).
- **Attending-review blocks**: O/E ≈ 19, not explained by attestations → C1 revised to **R2** (G26).
- After excluding planned markers, top terms are templates (older X-ray template; interventional procedure template with genuine content addenda); remaining QA language is diffuse. Leakage check: no addendum vocabulary left except attending-review blocks.
- **Heuristic queue (out-of-sample within train):** exam name lift 5.0 (c1) / 4.6 (c3) at 3 %; text-only rules 4.9 (c1) → 2.4 (c3) → under c1 text rules mainly detect planned markers.

## 8. Governance (Chapter 8)

- Single academic centre (BIDMC), ≈ 2008–2019, de-identified; adult, older population (median 62, 15 % ≥ 80); periods balanced; 49.5 % of reports linked to a stay.
- No subgroup differs beyond exam mix by sex, race, insurance or marital status; **age** gradient (O/E 1.28 for 17–29 → 0.91 for ≥ 80) robust under all outcomes.
- Outcome definition creates apparent disparities: raw F/M ratio 1.64 → 1.23 → 1.09 (has_addendum → c1 → c3).
- Fairness plan: sex, age, race (white / black / merged Asian–Hispanic–other / unknown), insurance, language; marital status descriptive only.

## 9. Multivariable check (Chapter 9)

Logistic regression (c3, planned-marker reports excluded, offset = smoothed main-exam rate, patient-clustered SEs, case-control sample with all 12,850 events + 25 % of non-events); stable across a second sample and after period adjustment.

| signal | adj. OR (95 % CI) | Holm-significant |
|---|---|---|
| weak structure | 2.00 (1.82–2.19) | yes |
| relative length much longer / much shorter | 1.48 / 1.19 | yes |
| exam lines ≥ 3 / 2 | 1.43 / 1.11 | yes |
| preliminary read | 1.33 | yes |
| comparison none | 1.28 | yes |
| age 17–29 / ≥ 80 | 1.24 / 0.91 | yes / borderline |
| recommendation / hedging | 1.23 / 1.23 | yes |
| late night | 1.14 | yes |
| technical limitation | 1.09 | yes |
| first report | 1.03 | no (explained by comparison) |
| notification / recommendation sections, communication family, care setting | ≈ 1.04–1.05 | no |

→ Final feature set and feature-construction tasks F1–F6: EDA 9.4 / `data_preparation_handover.md` §2b.

---

## Hand-over

- **To data preparation:** decision records C1 (R2), C2, C3, C7; feature tasks F1–F6; build change requests; ground rules (decide on train, apply to all splits, freeze before test).
- **Team decisions:** C7 (c1 vs c3, type B), C1 R2, manual audit (strata: biopsy-procedure reports, BI-RADS 0, comparison pending, two periods), ownership.
- **Preview for modelling:** baselines B0 random, B1 exam-name queue (c3 lift ≈ 4.6 at 3 %), B2 logistic regression on core features, B3 TF-IDF + logistic regression; queue metrics at 3 / 5 / 10 %, AUPRC, calibration; results under the primary outcome, c1 and has_addendum; performance by period; fairness per group; sensitivity analyses C1 R1 vs R2, outcome definitions, admission variables, label noise.

**Main limitations:** single centre and period; random patient split (no temporal / external validation); rule-based outcome and marker definitions pending audit; timing of inline content inferred from wording; label noise from inline supplements; de-identification artefacts.
