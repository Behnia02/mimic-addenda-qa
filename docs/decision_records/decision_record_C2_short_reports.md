# Decision C2: Very short reports

> ⚠ **Partly superseded (2026-10-11)** — see `00_eda_change_log_post_handover.md`, entry C2-1 (wording only; decision unchanged). Where they disagree, the change log wins.

> **Small-cell revision (2026-10-14):** where two rates on the same group would differ by fewer than 10 cases, only the overall rate is shown, so that suppressed counts cannot be recomputed.

**Status:** DECIDED 2026-10-21 — option (b) keep + flag; `short_report` descriptive only (section 6)
**Prepared:** 2026-10-01, Ben (EDA, `notebooks/exploration/03_eda.ipynb`, chapter 6.1–6.3b)
**Related:** data-quality log B1, G3 · decision record C1 · handover protocol `data_preparation_handover.md` · data-prep review M7
**Data basis:** training split only, provisional cleaned text (C1 rule R1 as used in the EDA; the alternative rule R2 additionally removes attending-review blocks and does not change the number of short reports), 14 addendum-only reports excluded (1,604,666 reports). Validation and test were not inspected.

---

## 1. Problem

Reports with fewer than 20 words (DU 7.1: 6,217 on full data) could be fragments, templates or placeholders that are not real diagnostic reports, or genuine short reports. Question: keep, flag or exclude?

## 2. Evidence (train)

- **Size:** 4,320 reports (0.27 %); identical to the raw-text flag `short_report` (G3); C1 creates no additional short reports. < 5 words: 11 (suppressed).
- **Outcome relation** (O/E indirectly standardised by main exam × exam lines):

  | words | reports | rate all | O/E all | rate unplanned | O/E unplanned |
  |---|---|---|---|---|---|
  | 5–9 | 830 | 1.69 % | 0.12 (0.07–0.21) | ≈ rate all (type A < 10) | 1.36 (0.79–2.34) |
  | 10–19 | 3,479 | 2.64 % | 0.56 (0.46–0.69) | ≈ rate all (type A < 10) | 1.36 (1.10–1.67) |
  | 20–49 | 112,951 | 0.60 % | 0.82 (0.76–0.88) | ≈ rate all | 0.90 (0.84–0.97) |
  | ≥ 50 | 1,487,395 | 1.15 % | 1.02 (1.00–1.03) | 0.90 % | 1.00 (0.99–1.02) |

  Short reports rarely receive planned type-A addenda although they sit in exam groups where these are frequent, but receive **more unplanned addenda than expected**.
- **Concentration:** ultrasound 49.5 % of short reports (vs 12.8 % of all reports), almost entirely breast ultrasound (≈ 2,040); mammography 12.7 % (post-procedure mammograms ≈ 400); X-ray 23.6 %; fluoroscopy 6.0 %; CT / MR < 1 %. Short reports = 0.7 % of unplanned positives.
- **Local reading (6.3b):** breast ultrasound → all refer to another report (combined breast imaging, findings in the mammography report); X-ray → genuine short reports ("HISTORY and FINDINGS section headers"); unplanned positives → mostly genuine one-sentence reports. **No templates, placeholders or fragments found.**

## 3. Options considered

| option | pros | cons |
|---|---|---|
| (a) exclude short reports | removes potential noise | no noise found; removes reports with above-expected unplanned rate that also occur in deployment (an extra queue rule would be needed for them; results would only hold for reports of 20 words or more); shifts the sex composition, since half of them are breast ultrasounds |
| **(b) keep + flag (decided)** | cohort matches deployment; flag lets analyses treat them separately | referral reports carry little text signal |
| (c) keep, no flag | simplest | the same as (b) without the flag, so it only loses documentation |

## 4. Decision

**Option (b):** keep all short reports; keep the existing build flag `short_report` = (`text_n_words` < 20, raw text). No change to the cohort. Addendum-only reports are handled separately by C1 (`addendum_only_report`, excluded).

- **Applies to:** all splits — no data change needed (flag already exists in the build).
- **Implementation:** none beyond the existing build flag; the data dictionary notes that short breast-ultrasound reports usually refer to a combined mammography report.
- **Raw vs cleaned text:** the flag is computed on the raw text. On the cleaned text (C1-v2.3) the count is the same except for the 14 addendum-only reports, which are excluded (4,334 = 4,320 + 14 on train, checked by `04_clean_qa.py`), so no separate cleaned-text flag is needed.
- **Acceptance checks:** row count unchanged; `short_report` = (`text_n_words` < 20) for every report (already verified on train, G3).
- **Role of `short_report`:** descriptive only (subgroup reporting, data dictionary, sensitivity analysis). It is not a model input: it overlaps with the relative length F1 (collinearity in linear models), the 20-word threshold is arbitrary, and it adds nothing for text models. A model without a length variable may use it only after a recorded decision (role change in `COLUMN_ROLES` of `01_build_dataset.py` and in the data dictionary) and through the feature entry rule (analysis specification, section 3.1).
- **Reporting:** results for the short-report group on validation and test may have few positives; they are reported pooled or suppressed under the small-cell rule and the minimum group sizes of the evaluation plan.
- **Sensitivity analysis:** optional — performance excluding short reports (modelling outline, S6).

## 5. Questions for the team (answered 2026-10-21)

- [x] 1. Approve keep + flag? — **Yes**, option (b).
- [x] 2. Use `short_report` as a model feature or descriptive only? — **Descriptive only** (section 4, "Role of `short_report`").

## 6. Decided on / by

2026-10-21, by the team on João's M7 proposal (data-prep review, item M7). No data change; the data dictionary entry of `short_report` was updated the same day.
