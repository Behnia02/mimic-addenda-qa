# Decision C2: Very short reports

> ⚠ **Partly superseded (2026-10-11)** — see `00_eda_change_log_post_handover.md`, entry C2-1 (wording only; decision unchanged). Where they disagree, the change log wins.

> **Small-cell revision (2026-10-14):** where two rates on the same group would differ by fewer than 10 cases, only the overall rate is shown, so that suppressed counts cannot be recomputed.

**Status:** PROPOSED by the EDA team — for team approval
**Prepared:** 2026-10-01, Ben (EDA, `notebooks/exploration/03_eda.ipynb`, chapter 6.1–6.3b)
**Related:** data-quality log B1, G3 · decision record C1 · handover protocol `data_preparation_handover.md`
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
| (a) exclude short reports | removes potential noise | no noise found; removes reports with above-expected unplanned rate that also occur in deployment; biased cohort |
| **(b) keep + flag (recommended)** | cohort matches deployment; flag lets models / analyses treat them separately | referral reports carry little text signal |
| (c) keep, no flag | simplest | loses the information that the text is short by design |

## 4. Proposed decision

**Option (b):** keep all short reports; keep the existing build flag `short_report` = (`text_n_words` < 20, raw text). No change to the cohort. Addendum-only reports are handled separately by C1 (`addendum_only_report`, excluded).

- **Applies to:** all splits — no data change needed (flag already exists in the build).
- **Implementation:** none beyond the existing build flag; document in the data dictionary that short breast-ultrasound reports usually refer to a combined mammography report.
- **Acceptance checks:** row count unchanged; `short_report` = (`text_n_words` < 20) for every report (already verified on train, G3).
- **Modelling note:** text models receive little signal from referral reports → report text-model performance for short reports separately if feasible (small n); `short_report` may be used as a metadata feature (decision in Chapter 9).
- **Sensitivity analysis:** none required; optional — performance excluding short reports.

## 5. Open questions for the team

- [ ] 1. Approve keep + flag?
- [ ] 2. Use `short_report` as a model feature (Chapter 9) or descriptive only?

## 6. Decided on / by

_pending._