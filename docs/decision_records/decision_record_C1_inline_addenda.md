# Decision C1: Inline addenda in the original report text

> **Update (2026-10-19): main text rule answered. R1 is the main rule and R2 the sensitivity analysis** (section 11; the second review was closed on 2026-10-21 as an informal cross-check without an agreement statistic). For the question which rule is the main one, this update replaces the notice below and the wording "R2 is now the primary rule" in the status line, section 2.6, section 3 (option e), section 4 and open question 1 of section 10. Those parts, and the expected values of sections 6 and 7, stay unchanged as the earlier proposal and as the record of the reasoning.

> ⚠ **Partly superseded (2026-10-11)** — see `00_eda_change_log_post_handover.md`, entries C1-1 … C1-11 (R1 provisional, R2 to test). Where they disagree, the change log wins.

> **Small-cell revision (2026-10-14):** where two rates on the same group would differ by fewer than 10 cases, only the overall rate is shown, so that suppressed counts cannot be recomputed.

**Status:** **DECIDED** — R1 is the main rule, R2 the sensitivity analysis, rules version C1-v2.3 (section 11; second review closed on 2026-10-21 as an informal cross-check without an agreement statistic; open questions 2 to 4 answered on 2026-10-21). Proposed by the EDA team on 2026-10-01 and revised after EDA 7.3b–7.3d (R2 as the primary rule); that proposal is kept below as the record of the reasoning.
**Prepared:** 2026-10-01, Ben (EDA, `notebooks/exploration/03_eda.ipynb`, chapter 5.1–5.6)
**Related:** data-quality log A5, A6, G18–G22 · decision record C7 (outcome definition) · handover protocol `data_preparation_handover.md` (ground rules §1) · analysis specification §9 (sensitivity analyses)
**Data basis:** training split only (1,604,680 reports, 17,887 positives). Validation and test were not inspected.

---

## 1. Problem

The word "addendum" appears in the text of 3,264 original reports on train: 7.69 % of positives vs 0.119 % of negatives (ratio 65). If this text reflects content written **after** the report was signed, it is leakage: at deployment (QA queue at signing) the content does not exist yet. The build flags (`inline_addendum_section`, `possible_inline_addendum`) were meant to identify such cases.

## 2. Evidence (train split only)

### 2.1 The build flag is inflated by hard line wrapping (EDA 5.3, 5.3b; log G18)

MIMIC report text is hard-wrapped at about 80 characters. The build regex `^[ \t]*ADDENDUM\b` (IGNORECASE, MULTILINE) also matches a mid-sentence "addendum" that starts a physical line after wrapping. Of 1,380 reports flagged with an ADDENDUM line, only 475 (34 %) contain a true header; 746 (54 %) are wrapped announcements. **All rules below join or respect wrapped lines.**

### 2.2 Four kinds of mention with different meaning (EDA 5.3b, 5.3d, local reading 5.3c)

| mention type | reports | rate all | rate unplanned | type-A share of positives | timing (inferred from content) | meaning |
|---|---|---|---|---|---|---|
| **plain header** plain ADDENDUM header followed by a colon / upper-case ADDENDUM at paragraph start | 395 | 5.3 % | ≈ rate all | < 10 | after signing | supplement written into the report instead of a separate AR → **leakage + label noise** |
| **attending-review header** "ADDENDUM AT ATTENDING REVIEW:" | 149 | 30.2 % | ≈ rate all | < 10 | at countersigning of the resident's draft, i.e. before final signing (assumption) | originally treated as report-time information; **revised: treated as possible leakage (R2), §2.6** |
| **reference to an existing addendum** ("see addendum", "addendum was issued") | 12 | suppressed | suppressed | – | after the addendum exists | **leakage** |
| **announcement** (future / conditional sentence: "an addendum will be issued once …", "when images arrive an addendum can be issued") | 2,590 | 49.9 % | 33.1 % | 33.6 % | at signing | legitimate report-time information; marks **planned** addenda (→ C7) |
| other | 118 | 8.5 % | suppressed | < 10 | unclear | left unchanged |

Local reading of 19 true-header excerpts: 8 attending review, 4 descriptions of a finding, 4 communication of findings, 3 new results / comparison, 0 corrections.
Announcements by trigger (rate all; unplanned): pathology (491; 88.6 %; fewer than 10 unplanned positives → nearly all type A), prior / outside images (896; 45.2 %; type A < 10), reconstructions (196; 60.7 %; type A < 10).

### 2.3 Rule comparison (EDA 5.4)

| rule | reports changed | median words removed | changed and now < 20 words | mention: % of positives | % of unplanned positives | % of negatives | ratio pos/neg |
|---|---|---|---|---|---|---|---|
| R0 raw | 0 | 0 | 0 | 7.69 | 6.61 | 0.119 | 65 |
| **R1** cut at plain headers + drop reference sentences | 407 | 28 | 14 | 7.55 | 6.43 | 0.096 | 79 |
| R2 = R1 + cut at attending-review headers | 556 | 31 | 14 | 7.30 | 6.12 | 0.089 | 82 |

- Truncation **increases** the ratio because plain headers sit mostly in negatives. Header leakage is small in volume (≈ 25 positives).
- The remaining mention signal comes from announcements (legitimate; handled by C7, not by text cleaning).

### 2.4 Spot checks (EDA 5.5, 5.5b)

- 395 of 407 changed reports are cut exactly at "addendum" (= all plain-header reports); the other 12 are changed only by removing a reference sentence. In all inspected excerpts the cut lies directly after the last complete sentence of the original findings.
- **14 reports start with "ADDENDUM"** and contain no original report text (empty addendum template or a normal addendum stored as an original report) → no report-time text exists (log G22).

### 2.5 Provisional implementation reproduces the comparison (EDA 5.6)

Implemented on the original wrapped text: 407 reports changed, 14 addendum-only, 99.97 % identical word counts to R1 in 5.4, mention rates 7.553 % / 0.096 % (identical), 0 reports with Unicode whitespace left.

### 2.6 Revision after the term analysis (EDA 7.3b–7.3d)

- Reports with an "ADDENDUM AT ATTENDING REVIEW" block (141 on train, kept by R1) receive a linked addendum far more
  often than expected for their exam type: rate 29.8 %, unplanned **O/E 18.99 (14.04–25.70)** (main exam × exam
  lines). The term "attending review" is also among the strongest terms of unplanned positives after excluding all
  planned markers (7.3c), including forms outside the "addendum at attending review" header.
- Attestation addenda do not explain this (7.3d: < 10 of 175 addenda to RRs with attending terms match an
  attestation pattern).
- An effect of this size is implausible for content written at countersigning; the block may be related to, or
  written after, the linked addendum. Timing is not observable. Given the asymmetric risk (small cost: 141 reports,
  0.3 % of unplanned positives; potentially large leakage), **R2 becomes the primary rule** and R1 the sensitivity
  analysis.

## 3. Options considered

| option | description | pros | cons |
|---|---|---|---|
| (a) remove every "addendum" mention (earlier example in the handover protocol) | delete the word / sentences everywhere | simple | removes legitimate report-time information (announcements, 2,590 reports); does not remove the appended content after a header (the actual leakage) |
| (b) build-flag truncation | cut at `^[ \t]*ADDENDUM\b` (build regex) | already implemented | cuts 746 reports mid-sentence because of line wrapping; also cuts attending-review blocks |
| (c) exclude affected reports | drop all 3,264 reports with a mention | no leakage at all | removes 7.7 % of positives, almost all of them with legitimate text; biased population |
| (d) R1 (original recommendation, now sensitivity analysis) | cut at plain headers, drop references, keep announcements and attending-review blocks, flag addendum-only reports | targets only post-signing content; validated cut points; keeps report-time information | keeps attending-review blocks, which are associated with a linked addendum far beyond plausibility (O/E ≈ 19, §2.6) |
| **(e) R2 (recommended)** | as R1, also cut at attending-review blocks | most conservative w.r.t. leakage; small cost (141–149 reports, 0.3 % of unplanned positives) | may remove some content written at countersigning (timing not observable) |

## 4. Proposed decision

> Earlier proposal. The main-rule question was answered the other way round (decision summary of 2026-10-17): R1 is the main rule and R2 the sensitivity analysis (section 11).

**Rule R2 (option e)** — revised; originally option (d) / R1. R1 becomes the sensitivity analysis (§2.6).

### 4.1 Exact rule (applied in this order to the original report text)

1. **Unicode whitespace:** replace `[\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]` with a space and `[\u0085\u2028\u2029]` with `\n` (in Python write these as normal, not raw, strings so that the actual characters are passed — Arrow / RE2 does not accept `\uXXXX` escapes).
2. **Plain header cut:** find all matches of (case-insensitive)
```
   \baddendum\b((?:[A-Za-z \t]|\r?\n(?![ \t]*\r?\n)){0,40}):
```
   (the word, an optional label of up to 40 letters/spaces that may span one line wrap, then a colon). **Under R2 all such headers count, including "ADDENDUM AT ATTENDING REVIEW"** (under the R1 sensitivity analysis, matches whose label contains "ATTENDING" are ignored). Additionally match an upper-case header without colon at the start of a paragraph (case-sensitive)
```
   (?:\A|\n[ \t]*\n)[ \t]*(ADDENDUM\b)
```
   only if no colon header (pattern above) starts at the same position. Truncate the text at the earliest remaining match.
3. **Reference sentences:** in the remaining text, for every match of (case-insensitive)
```
   \b(?:see|per|refer\s+to)\s+(?:the\s+)?(?:above\s+|below\s+|attached\s+|separate\s+|prior\s+)?addend
   |\baddend\w*\s+(?:has\s+been|was|is)\s+(?:added|issued|dictated|appended|made)
```
   remove the enclosing sentence (from the previous "." to the next "."), **unless** the sentence matches the future / conditional pattern (case-insensitive)
```
   \b(?:will|would|shall|can|could|may|might|to\s+follow|forthcoming|once|upon|pending|when|if|until|await\w*)\b
```
4. **Announcements stay in the text.** ("ADDENDUM AT ATTENDING REVIEW" blocks stay only under R1.) Reports that mention "attending review" in other forms are flagged (`attending_review_mention`) for a sensitivity analysis; the exact forms are to be inspected before implementation.
5. Strip trailing whitespace. Line structure is otherwise preserved (needed for section extraction, C3).
6. **Flag** `addendum_only_report` = 1 if the rule shortened the text **and** fewer than 20 words remain. These reports are **excluded from the modelling cohort** (no report-time text); counts reported in the cohort flow.

Fixed rule, no data-dependent thresholds (the 20-word threshold matches the existing `short_report` definition, B1).

### 4.2 Applies to

All splits (train, validation, test) — always, in one step over the whole dataset (output column `text_clean`). The raw `text` column is kept unchanged for audit purposes.

## 5. Implementation

- **Where:** one function `clean_report_text(text) -> (text_clean, addendum_only_report)` in `src/addenda/text.py`, imported by the preparation script and all notebooks. Patterns are module constants (single source).
- The preparation script runs it over `dataset.parquet` (all splits) and writes `text_clean` and `addendum_only_report`.
- The build flags `inline_addendum_section` / `possible_inline_addendum` are not used for cleaning (log G18); they can be dropped or replaced by the flags from this rule.

## 6. Acceptance checks

- Row count unchanged; `text` unchanged.
- 0 reports with Unicode whitespace (pattern step 1) in `text_clean`.
- 0 remaining headers matching the step 2 patterns in `text_clean` (under R2 including "ATTENDING" labels).
- On the training split (same data, same rule): R2 **556** reports changed (R1: 407), **14** `addendum_only_report`; mention of "addend" in 7.30 % of positives / 0.089 % of negatives (R1: 7.553 / 0.096 %).
- Full data: changed ≈ 556 / 0.70 ≈ **790** (R1 ≈ 580), `addendum_only_report` ≈ **20** (train ≈ 70 % of reports).
- `text_clean` empty only where `addendum_only_report` = 1.
- **Note:** the word "addendum" **will still appear** in `text_clean` (announcements; under R1 also attending-review blocks). A check "0 reports contain the word" is wrong for this rule.
- Aggregate summary (JSON, cells < 10 suppressed) in `results/`.
- **As implemented (C1-v2.3; `results/cleaning_summary.json`, `cleaning_summary_R2.json`, `cleaning_qa.json`, added 2026-10-21):** train R1 407 reports with words removed (379 negatives, 28 positives), R2 556; 14 `addendum_only_report`; 4,334 reports below 20 words after cleaning (the 4,320 short reports and the 14 addendum-only reports); full data R1 599 and R2 813 reports with words removed (expected ≈ 580 and ≈ 790); 0 reports with Unicode whitespace and 0 removable headers left.

## 7. Expected effect (train)

- R2: 556 reports shortened (median 31 words removed; R1: 407 / 28); 14 reports flagged addendum-only and excluded.
- Removes the post-signing content of plain headers (≈ 25 positives, ≈ 380 negatives) and the 149 attending-review blocks; overall predictive signal of the word "addendum" almost unchanged (positive/negative ratio 65 → 82; R1 79), because it comes from announcements (handled by C7, not by text cleaning).

## 8. Sensitivity analyses

1. **R1:** keep "ADDENDUM AT ATTENDING REVIEW" blocks (149 reports on train) — shows how much model performance depends on these blocks; a large difference indicates leakage.
2. **Label sensitivity (with C7):** reports with a plain header and no linked addendum (≈ 375 on train) relabelled as positive — tests the effect of label noise (A6).
3. Raw text (R0) only as a reference to show the size of the cleaning effect (never as a reported model).
4. **Residual inline blocks (added 2026-10-27).** The stage-2 audit reading found inline addendum blocks that C1-v2.3 does not cut, because the header is "Addendum" in mixed case without a colon ("Addendum -", or "Addendum" alone at a line start). Counted on train with `tools/leak_check_c1.py`: "Addendum" + dash 29 reports, 0 positives; "Addendum" at a line start without colon or future word 203 reports, 60 / 60 / 45 positives (reference / c1 / c3; at most 0.42 % of the positives). Removing these reports changes the B3 − B1 lead in recall at 3 % by at most 0.21 points, and masking the word family "addend…" (S8) costs 0.21 points. Decision (decision log of 2026-10-27; modelling protocol, section 6g): documented limitation, no new rules version. The 29 reports with "Addendum" + dash were supplemented inline but count as negatives; they are added to the label-noise sensitivity analysis (S7, item 2 above).

## 9. Interactions with other decisions

- **C7 (outcome):** announcements are kept in the text (legitimate) but mark planned addenda. The decision record C7 includes option (c3): addenda announced in the report (and other planned markers) count as planned (§2.7–2.9 there). If C7 does not adopt it, text models will rank announced addenda highly — this is then a known limitation, not a leakage problem.
- **C3 (section extraction):** apply C1 first; section detection must also respect line wrapping (G18).
- **B1 / C2 (short reports):** `addendum_only_report` is a separate, stricter flag; `short_report` stays as defined on the raw text.

## 10. Open questions for the team

- [x] 1. Approve R2 as the primary text rule (R1 as sensitivity analysis) — revised after EDA 7.3b?
  Answered in section 11: R1 is the main rule and R2 the sensitivity analysis; the second review was closed on 2026-10-21 as an informal cross-check without an agreement statistic (section 11).
- [x] 2. Exclude the 14 (≈ 20 full data) addendum-only reports from the modelling cohort?
  **Yes** (2026-10-21, as applied since the first feature run): they are excluded from the modelling cohort, and every training-split figure of the features, the outcomes and the audit excludes them (specification, section 1).
- [x] 3. Label sensitivity for plain-header negatives: run it, or only document as limitation?
  **Run it:** sensitivity analysis 4 of the specification, section 9.
- [x] 4. Who implements `src/addenda/text.py`, who reviews (PR)?
  Implemented by the data-preparation team (`src/addenda/text.py`, C1-v2.3) and reviewed in the data-preparation review (Part A, 2026-10-13 to 2026-10-17).

## 11. Decided on / by

**Open question 1 (main text rule): R1 is the main rule, R2 is the sensitivity analysis.** Rules version in use: C1-v2.3. This section was filled on 2026-10-19 from the decision summary of 2026-10-17. It records the result documented there and adds no decision of its own.

**Decided on / by.** The decision rule was fixed before the labelling, at the team meeting of 2026-10-15. The result and the decision are recorded in the decision summary of 2026-10-17: R1 is the main rule and R2 the sensitivity analysis, final after the agreement of a second reviewer (30 random rows of the review sample, read blind, with Cohen's kappa). That condition was closed on 2026-10-21 without an agreement statistic (row "Second review" below). Open questions 2 to 4 of section 10 were answered on 2026-10-21 from the decisions already in force.

| item | what is documented |
|---|---|
| Decision rule (fixed in advance) | S3 with at least 3 reports of later content (ATT_NEW): R2. S3 with none of them and at most 15 unclear: R1. Anything else: R2 as the main rule and R1 as the sensitivity analysis, because leakage is the worse error. |
| Reading | One reviewer read all 149 training reports where R1 and R2 differ (the recognised attending-review blocks). The sheets were blind: the passage around the cut only, no outcome, no identifier. |
| Result | 149 read as written at the attending review (ATT_ORIG), none as later content (ATT_NEW), none unclear. No block showed a sign of later timing. Under the rule fixed in advance this gives R1. |
| Other attending-review mentions | A sample of 30 other attending-review mentions (those without the keyword) showed no later content either (ATT_NEW 0), so the rule is not extended to them. |
| Second review (closed 2026-10-21; wording corrected 2026-11-13) | Planned: a second reviewer labels 30 random rows of the review sample blind, and Cohen's kappa is computed. Done: a second team member cross-checked part of the sample informally; the second-review sheet was not completed and no agreement statistic was computed, so the condition was not met as specified. The decision rests on the rule fixed before the labelling, applied to the reading of all 149 reports by one reviewer. The consequence of the choice is bounded by the R2 sensitivity analysis (S1): with R2 instead of R1, the recall of B3 at 3 % capacity changes by −0.16 / −0.13 / −0.23 percentage points (reference / c1 / c3; `results/models/sensitivity_S1_b3.json`). The earlier wording of this row ("blind and independent", "the rule is confirmed") overstated the check; the thesis says that the labels come from one reviewer, with informal cross-checks by a second team member and no formal agreement statistic. |

**Limits stated in the decision summary.** The timing of the blocks is not observed in the data; the decision rests on the content read by one reviewer, cross-checked informally by a second team member without a formal agreement statistic, and the S4 sample is small (30). The strong association of the blocks with the outcome in the EDA (O/E about 19) is read as more likely a workflow association (cases with attending revisions also receive addenda more often); this is a reading of the labels, not a tested claim. Under R1 the word "addendum" stays in the attending-review headers, a possible shortcut for a model, which the R2 sensitivity analysis addresses.

**Not changed by this entry.** Sections 2.6, 3, 4, 6 and 7 still describe the earlier proposal. The values of rules version C1-v2.3 as implemented were added to section 6 on 2026-10-21.
