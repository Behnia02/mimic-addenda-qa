# Decision C3: Section extraction and header normalisation

**Status:** PROPOSED by the EDA team — for team approval
**Prepared:** 2026-10-01, Ben (EDA, `notebooks/exploration/03_eda.ipynb`, chapters 6.4–6.6, 9.2)
**Related:** data-quality log B2, B3, G18, G23 · decision record C1 (applied first) · feature task F2 / F3 in `data_preparation_handover.md`
**Data basis:** training split only, provisional cleaned text (C1), 14 addendum-only reports excluded (1,604,666 reports). Validation and test were not inspected.

---

## 1. Problem

Section-based inputs (IMPRESSION only, FINDINGS + IMPRESSION) and structure features (number of sections, comparison content) need a reliable header detection. MIMIC text is hard-wrapped at about 80 characters, so case-insensitive line-start rules fire on mid-sentence words (G18). Header labels also vary (B2), and IMPRESSION is missing in part of the reports (B3).

## 2. Evidence (train)

- **Header definition:** upper-case label (letters, spaces, `/ & ( ) -`, up to 40 characters) at the start of a line, followed by a colon. 99.4 % of reports contain at least one such header; 13,564 distinct labels, 1,973 in ≥ 10 reports (long tail of organ sub-headings and templates).
- **Wrapping-robust:** all frequent labels occur in a clean context (start of text, after a blank line or a finished line) → unlike the build's `^ADDENDUM` rule, upper-case label + colon is not affected by line wrapping.
- **Main sections:** IMPRESSION 88.2 % (89.1 % after variant mapping), FINDINGS 72.1 %, INDICATION 70.7 % (indication / history after mapping 97.5 %), COMPARISON 69.3 % (72.2 % after mapping), TECHNIQUE 56.0 %, EXAMINATION 40.8 %.
- **Variants (B2):** COMPARISON / COMPARISONS; INDICATION / CLINICAL INDICATION / HISTORY / CLINICAL HISTORY / CLINICAL INFORMATION / REASON FOR EXAM(INATION); EXAMINATION / EXAM / STUDY; RECOMMENDATION(S); IMPRESSION(S) / CONCLUSION.
- **Outcome relation:** section presence mostly marks exam type (O/E 0.94–1.04); missing IMPRESSION is **not** a quality signal (O/E 1.01). Weakly structured reports (0–1 of 5 core sections; older "REASON FOR EXAMINATION + free text" template) have unplanned O/E 1.47 after standardising for exam type and period, adjusted OR 2.00 (1.82–2.19) in the multivariable model.

## 3. Options considered

| option | pros | cons |
|---|---|---|
| (a) case-insensitive line-start labels | catches lower-case headers | fires on wrapped sentences (G18) |
| **(b) upper-case label + colon at line start, fixed variant list (recommended)** | wrapping-robust; validated on train; simple | misses rare lower-case / no-colon headers (local reading 6.6: none relevant found) |
| (c) ML-based section segmentation | flexible | unnecessary complexity for this data |

## 4. Proposed decision

**Option (b).** Applied to `text_clean` (after C1).

1. **Header pattern** (multiline): `^[ \t]*([A-Z][A-Z /&()\-]{1,40}?)[ \t]*:`; a section runs from its header to the next header (or end of text).
2. **Canonical sections** (fixed mapping):

   | section | labels |
   |---|---|
   | impression | IMPRESSION, IMPRESSIONS, CONCLUSION |
   | findings | FINDING, FINDINGS |
   | indication / history | INDICATION, CLINICAL INDICATION, HISTORY, CLINICAL HISTORY, CLINICAL INFORMATION, REASON FOR EXAM, REASON FOR EXAMINATION |
   | comparison | COMPARISON, COMPARISONS |
   | technique | TECHNIQUE |
   | examination | EXAMINATION, EXAM, STUDY |
   | notification | NOTIFICATION |
   | recommendation | RECOMMENDATION, RECOMMENDATIONS, RECOMMENDATION(S) |

3. **Section-based text input** (advanced text model): IMPRESSION; fallback FINDINGS; fallback full `text_clean`. Flag `impression_missing`.
4. **Structure features:** `n_core_sections` (impression, findings, indication / history, comparison, technique) and `weak_struct` = `n_core_sections` ≤ 1 (task F2); comparison category from the COMPARISON section (task F3).

- **Applies to:** all splits, one step after C1.
- **Implementation:** `src/addenda/sections.py` (patterns and mapping as module constants), imported by preparation script and models.

## 5. Acceptance checks (training split, same rule)

- ≥ 1 header in 99.4 % of reports; IMPRESSION (after mapping) in ≈ 89 %; `weak_struct` ≈ 65,455 reports (4.1 %).
- Section texts are non-overlapping and cover the text from the first header onwards.
- Row count unchanged.

## 6. Sensitivity analyses

- Text model on full `text_clean` vs section-based input (IMPRESSION with fallback).
- Performance by period (template change around 2012–13, G23).

## 7. Open questions for the team

- [ ] 1. Approve option (b) and the variant list?
- [ ] 2. Use section-based input for the advanced text model, or full text only?

## 8. Decided on / by

_pending._
