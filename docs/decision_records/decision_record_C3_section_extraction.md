# Decision C3: Section extraction and header normalisation

**Status:** ACCEPTED on 2026-10-19 — proposed by the EDA team, kept as implemented in C3-v1 (section 8)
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

- [x] 1. Approve option (b) and the variant list? **Yes (2026-10-19):** as implemented in C3-v1 (section 9).
- [x] 2. Use section-based input for the advanced text model, or full text only? **Section-based input** (IMPRESSION, then FINDINGS, then the full text, as in section 9); the comparison with the full text stays as the sensitivity analysis of section 6.

## 8. Decided on / by

Confirmed on 2026-10-19. Sections 10.2 to 10.4 were written while this section was pending; their statements that nothing is decided describe that state.

**Decision.** The proposal of section 4 is kept as it is implemented in C3-v1 (section 9). The parser is not changed.

1. Option (b) and the variant list are accepted as implemented in `src/addenda/sections.py` (`SECTIONS_VERSION = "C3-v1"`). There is no new version of the rule.
2. The limits found in the manual validation are described in the thesis with the numbers of sections 10.2 to 10.4: (a) the headers statement is true under the final reading guide and false under the stricter reading of an exam title that introduces the findings (10.2, 10.3); (b) by the indicators, the extraction of the findings is incomplete in about 12 % of the train reports (8.5 % a findings header without text, 3.5 % cut at a sub-heading), and the model input would change for at most 0.17 % of the reports if the parser were changed (10.4); (c) the validation is the reading of one reader without clinical training, on structural questions, and the analyses of 10.3 and 10.4 were run after the result was known and are descriptive.
3. The comparison of the section-based input with the full text (section 6) stays as the sensitivity analysis.
4. Not adopted: (a) a change of the parser so that a sub-heading does not end the findings; it would be a new version of the rule, checked on a new random sample drawn after the change (section 10); (b) the full text instead of the findings as the fallback input. A new random sample to repeat the check of the headers statement is not part of this decision; it can be added later if there is time (it needs a small change of the sample tool, 10.3).

The text-feature files stay `provisional`: the final cleaning rule (decision record C1, section 11) is not final yet (data-quality log H5). This decision does not change that flag.

*Update 2026-10-20:* the cleaning rule C1-v2.3 is taken as final for the features (decision log, decision A), so the flag is removed: `provisional` = 0 in every text-feature file (`F2-F5-v2`). The parser and its version `C3-v1` are unchanged.

## 9. Implementation (added 2026-10-18, data cleaning team; the decision in section 8 was taken on 2026-10-19)

Code: `src/addenda/sections.py`, `SECTIONS_VERSION = "C3-v1"`; features F1 to F5 are computed by `scripts/08_text_features.py` (see `data_preparation_handover.md` section 2b). The module follows section 4 and fixes the points that the text leaves open:

1. **Header pattern and labels.** The pattern of section 4.1 is used as written (multiline, case-sensitive). Runs of white space inside a label are collapsed to one space before the label is looked up in the fixed mapping of section 4.2.
2. **Other headers end a section.** Any upper-case label followed by a colon is a header, also when it is not in the mapping (organ sub-headings, template labels). It ends the section before it, and its own text belongs to no canonical section. This is how the EDA cut the sections. Consequence: text after a sub-heading is not part of an IMPRESSION or FINDINGS section; the number of reports where the impression text ends at such a header is measured (`impression_text_ends_at_unmapped_header` in `results/text_features_summary.json`) and checked in the manual validation (section 10).
3. **Several headers of the same section.** The non-empty texts are joined with a line break, in reading order.
4. **Empty section.** A header without text counts as present (`n_core_sections`, `impression_missing`) but is not usable as model input: the input falls back from IMPRESSION to FINDINGS to the full text. The source used is stored per report (`section_input_source`).
5. **Comparison category (F3).** Only the first COMPARISON header is used; its text is cut at 300 characters; priority pending, then outside, then none, then prior referenced; an empty section and a missing section are separate categories.
6. **Pattern engine.** The EDA ran the language-family and marker patterns (F4, F5) with the Arrow (RE2) engine, where `\b`, `\w`, `\d` and `\s` are ASCII only, and the comparison patterns (F3) with Python `re`. The module uses `re.ASCII | re.IGNORECASE` for F4 and F5 and plain `re.IGNORECASE` for F3, so each pattern has the meaning it had in the EDA (differences could only occur next to non-ASCII letters). Patterns are copied verbatim from the EDA.
7. **Provisional.** All text-derived features carry `provisional = 1`, the text rule (R1 main, R2 sensitivity) and the rules version. They stay provisional until the team accepts the final cleaning rule and this decision. *Since 2026-10-20 (decision log, decision A): `provisional = 0`, features `F2-F5-v2`.*
8. **Known limits, not corrected on purpose** (the values stay identical to the EDA; the size of each limit is measured in the run): a phrase split by a hard line break, "follow up" written as two words, and truncation at sub-headings. See data-quality log H1 to H3.
9. **Effect of item 1, measured.** The EDA patterns accept a single space inside a label only. In the first full run (R1, train) the pipeline finds 148 core sections (a section of a report) that the EDA patterns miss, all because of repeated spaces inside the label; the EDA patterns find none that the pipeline misses. This moves 11 reports from at most one core section to two or more, which is the whole difference in `weak_struct` (65,444 against 65,455; data-quality log H6; `tools/c3_weak_struct_check.py`). The rule of item 1 is kept: a label with a doubled space is still that label. The team can reverse it with the decision in section 8.

## 10. Manual validation of the extraction

`tools/c3_validation_sample.py` draws a reproducible sample of train reports, writes local review pages, and analyses the ratings (`results/c3_validation.json`, aggregates only, cells below 10 hidden).

**Sample.** 150 train reports drawn uniformly at random (addendum-only reports excluded, cleaned text of rule R1, seed 20261018), and 5 reports from each of five targeted strata where an error is more likely (impression text ends at an unmapped header; impression header without text; one section with several headers; weakly structured; no header at all). The targeted reports show failure modes; they are enriched on purpose, estimate nothing about all reports and do not enter the rule.

**Reader and questions.** One reader (reader 1) rates every report on four questions: headers, impression, findings and comparison category. The answers are yes or no; for impression and findings also not applicable when the report has no such section.

**Acceptance rule, fixed on 2026-10-18, before the sample was drawn and before any rating was read.** On the random sample, for the headers question and for the impression question, the lower end of the 95 % Wilson interval of the share rated yes is at least 0.90. Not-applicable answers are left out of the denominator (n = yes + no). With 150 rated reports this means at least 143 yes (95.3 %). The tool reports each of the two statements as true or false in `results/c3_validation.json`; the findings and comparison questions and all targeted strata are reported but do not enter the rule. The rule is demanding: with 150 ratings, a parser whose true accuracy is 95 % passes about half of the time and one at 97 % about nine times in ten.

**What follows from the result.**

- Both statements true: C3-v1 is kept for F2, F3 and the section-based model input, as described in section 4.
- One statement false: the rated errors are read to find the cause. If the parser is changed, the changed parser is checked on a new random sample (other seed, drawn after the change); the first sample is not used again to accept it. If the extraction cannot be repaired simply, F2 and F3 are dropped and the model input is the full text only (section 7, question 2).

The result is an input to the decision in section 8, not the decision. Agreement between two readers is reported only if a second reader rates the same sample (cells below 10 hidden; kappa only when all four cells are 0 or at least 10); it is not part of the rule.

### 10.1 Reading guide (final version, with its history)

The page shows the report text with marks and, below it, what the parser extracted. **Blue**: a header the parser found and mapped to a section. **Orange**: a header the parser found whose label is not in the fixed list. **No mark**: the parser did not see a header there (for example a label of more than 41 characters, a label in lower case, or a label without a colon). The reader answers four questions per report.

1. **Headers (yes / no).** Yes when every real header of the report is marked and nothing marked is a non-header (for example a piece of a sentence in capitals). A marked label counts as a miss only when its own words name one of the five core sections (impression, findings, indication / history, comparison, technique) and the label is not in the fixed list (for example REASON, TECHNIQUES, PRIOR STUDIES, a label that names two sections). A real header that is not marked at all (too long, lower case, no colon) is also a no. An exam title, a keyword line, a sub-heading inside the findings or any other label that names no core section is never a miss when it is marked. One label is decided by its content because it can mean two sections: PROCEDURE (how the examination was done: variant of technique, no; only the name of the examination: fine). Reports without any header: yes.
2. **Impression and findings (yes / no / not applicable).** The reader compares the extracted text with the report text from the header to the next header (blue or orange) or the end of the report. Yes: complete and only that section. No: cut short, with material from other sections, or empty although the section exists. A section cut by a later label (blue or orange) when the text after it still belongs to the same section is a no. Several headers of one section are joined by the parser: yes when all non-empty parts are in the box. Not applicable: the report has no label that names the section, even if text elsewhere reads like it (an exam title, an unlabelled paragraph, labels such as the words interpretation or comment).
3. **Comparison (yes / no).** The category shown (pending, outside, none, prior referenced, empty section, no section) is right for the COMPARISON section of the report. Pending: not available, pending, will be, to follow, requested, not yet. Outside: the word outside. None: none, no prior / previous / comparison / relevant, N/A. Prior referenced: any other text. A comparison sentence inside another block is not a comparison section (no section is right); a comparison label that the parser did not recognise is a no.
4. **Doubt.** A real doubt between yes and no is answered no, with the reason in the notes. No answer is left blank. Notes use a fixed vocabulary so that cases can be counted: sub header, variant name, title as findings, long label, lower case, no colon, combined label, synonym label, inline comparison, assumed.

**History of the guide.** Every change was made while the reading was in progress and before the analysis was run.

| when | change |
|---|---|
| 2026-10-18 22:56 | First guide: the four questions as above, a mark of either colour counts as marked, doubt is answered no with a note, no blanks. |
| 2026-10-18 23:00 | Orange marks that are something else are fine; a cut of impression or findings by a later header follows the rule in point 2; completeness is checked from the header to the next header. |
| 2026-10-18 23:11 | RECOMMENDATION, NOTIFICATION and EXAMINATION are mapped (blue) but not core; the cut rule applies to blue headers too. |
| 2026-10-18 23:25 | An orange label that is another name of a core section is not recognised (headers no; comparison no when it was shown as no section). The first guide had counted both colours as marked. |
| 2026-10-18 23:44 | PROCEDURE decided by its content. |
| 2026-10-19 01:20 | Label-based rule. The instruction that an exam title introducing the findings counts as the findings header (headers no, findings no) rested on an assumption: nothing in the report says that text is findings. It is replaced by point 1 and point 2 as written above (headers yes, findings not applicable, note title as findings). The reader was asked to revise earlier ratings of this kind. Effect: headers are easier to pass than under the first wording; the cases keep the note so that the stricter reading can be reported as an additional analysis, not as the rule. |
| 2026-10-19 01:37 | Observation, not a change of the guide: the header pattern accepts labels of 2 to 41 characters, so longer labels are not seen (headers no, note long label). |

**Limits of the reading.** One reader, without clinical training; the questions are mostly structural (where a section starts and ends). Where the clinical meaning of a block mattered, the note says assumed or synonym label.

### 10.2 Result of the analysis

The analysis was run once on 2026-10-19 (`python tools/c3_validation_sample.py analyse --reader1 <csv>`, tool version 0.1.1, draw `b0f36641fe`), after the acceptance rule (section 10, pushed on 2026-10-18) and the reading guide (10.1) were written. The CSV that was analysed has the SHA-256 `2f58bac82ab1fe0d3c99db303533d18429071b04ec13069e889ecf807ea9d34a`; the file stays on the reader's computer. An earlier download of the CSV was incomplete (an answer was missing); the tool refused it, and nothing was computed or written from it. The missing answers were filled in before the CSV above was downloaded; no result had been seen at that point.

**Acceptance rule (random sample, 150 reports, reader 1).** Both statements are true: for the headers question and for the impression question the lower end of the 95 % Wilson interval of the share rated yes is at least 0.90. By the rule fixed in section 10, C3-v1 is kept for F2, F3 and the section-based model input as described in section 4. The exact counts are in the local file written by the tool (a cell between 1 and 9 is not published, as elsewhere in the project); the thesis text reports them from there.

**Not part of the rule** (`results/c3_validation.json`).

- Findings, random sample: 98 yes, 22 no, 30 not applicable; 81.7 % of the 120 rated reports (95 % interval 73.8 to 87.6 %). In 22 of the 120 reports that have a findings section, the extracted findings text is cut short, mixed with other sections, or empty. This does not enter the rule. It matters where the findings text is used: as the fallback model input when the impression is missing (6.50 % of train reports in the first full run) and in any analysis of the findings text. The causes are read from the reader's notes before any change is proposed.
- Comparison category, random sample: counts hidden (a cell between 1 and 9). In the 25 targeted reports: 25 yes.
- The five targeted strata (5 reports each) show failure modes and estimate nothing about all reports; their counts are hidden except for the comparison question.

**What the result does not show.**

- It is the reading of one reader without clinical training, on structural questions. The final guide (10.1) counts a labelled section as that section and an exam title as no section; under a stricter reading some ratings would change. This was not run; if it is, it is reported as an additional analysis and not as the rule.
- The sample comes from the cleaned text of rule R1 (train split, addendum-only reports excluded). Rule R2 was not read separately.
- It concerns what the parser extracts. It does not say that the sections carry any signal for the outcome; that is tested in the modelling phase.
- The result is an input to the decision in section 8, not the decision; section 8 was still pending when this section was written. The text-feature files stay `provisional` until the cleaning rule is final (decision record C1, section 11) and C3 is accepted (data-quality log H5).

### 10.3 Additional analysis of the reader's notes (exploratory)

Run on 2026-10-19, after the result in 10.2 was known, with `tools/c3_validation_notes.py` (version 0.1.0) on the same CSV (SHA-256 in 10.2). The tool counts the words of the fixed note vocabulary (10.1) in the random sample; no note text is printed or stored. It is not part of the acceptance rule and does not change the rule or its result. A count between 1 and 9 is hidden in its output; the thesis text takes exact numbers from the local file. Section 10.2 says that the stricter reading was not run; it was run afterwards, as announced there. The reader confirms that she revised the earlier ratings affected by the correction of 2026-10-19 01:20 (10.1) before the final CSV was downloaded.

**Why the findings are wrong.** The note word `sub header` appears in 19 of the 22 random-sample reports rated no on findings, and all 19 reports with that word were rated no. In these reports a sub-heading inside the findings is read as a header and ends the extracted findings there. This follows from the rule of section 4: a section runs from its header to the next header, whatever the label. 19 of the 120 reports with a findings section is 15.8 %. Each of the other words of the vocabulary occurs in fewer than 10 reports, and for at least one of the remaining findings errors the note has no word of the vocabulary. The rate among the reports where the findings are the model input (the fallback when the impression is missing) is not measured. The impression statement of the rule is not changed by this.

**Stricter reading.** The first wording of the reading guide counted an exam title that introduces the findings as the findings header (10.1, history, 2026-10-19 01:20). The final guide does not, because nothing in the report says that the text is findings; those reports are rated headers yes and findings not applicable, with the note `title as findings`. Counting every random-sample report with that note (fewer than 10) as no on the headers question, the headers statement is false: the lower end of the 95 % interval is below 0.90. Under the final guide, which is the one used for the rule, it is true (10.2). The result for the headers question therefore depends on how an exam title that introduces the findings is read. This is a limit of the validation and not a new rule; the rule and its result stay as fixed, and the thesis reports both readings. Under the first wording the same reports would also have been no on the findings question; that was not recomputed.

**Options for the team** (section 7). Nothing is decided here.

- Keep C3-v1 and describe both limits in the thesis: the headers statement holds under the final guide and not under the stricter reading, and the findings are cut at a sub-heading in 19 of 120 reports of the random sample. The impression is the main section-based input.
- Use the full text instead of the findings as the fallback input, and compare it with the findings fallback in the sensitivity analysis of section 6.
- Change the parser so that an unmapped header inside the findings does not end them. This is a new version of the rule: it is checked on a new random sample, drawn after the change with another seed; the first sample is not used again to accept it (section 10). The effect on the impression and on the structure features is checked first.
- Repeat the check of the headers statement on a new random sample (other seed), with the final guide and the rule written down before the draw. This settles the question whichever way the exam-title reports are read. The sample tool keeps one draw at a time, so it needs a small change first so that a second draw does not replace the first.
- How often a sub-heading ends the findings in all train reports is not measured; it can be counted with the parser (aggregates only).

### 10.4 Count of the findings cut in all train reports (descriptive)

Run on 2026-10-19, after 10.2 and 10.3, with `tools/c3_findings_cut_count.py` (version 0.2.0) on all train reports except the addendum-only ones (1,604,666 of 2,295,635 reports), text rule R1, parser C3-v1. It answers the last point listed in 10.3. The tool does not change the parser and uses no outcome and no addendum text. Every number below is an indicator and not an error rate: a header that ends the findings does not always make them wrong (a procedure section, for example, may be a real boundary), and the error measure is the reader's rating in 10.2. An earlier run with version 0.1.0 counted a findings header without text among the reports without a findings header; this was seen when its output was crossed with the reader's ratings, version 0.2.0 replaces it, and the output of 0.1.0 is not used. The output of the tool is aggregates only; a count of 1 to 9 is hidden.

**Three groups** (train, addendum-only excluded).

| Group | Reports | Share |
|---|---|---|
| no findings header | 447,281 | 27.9 % |
| findings header, no findings text | 136,058 | 8.5 % |
| findings header and findings text | 1,021,327 | 63.6 % |

**Findings header without text.** 99.9 % of these reports have a header that is not a canonical section directly after the findings header (a sub-heading, which ends the findings at once); the rest have a canonical header or the end of the text there (the tool pools this breakdown because one of its cells is below 10). The labels of the sub-headings are mostly names of body regions or organs, and some are exam names; the largest are LOWER CHEST (39,659 reports), LIVER (20,053), CHEST (9,235), HEART AND VASCULATURE (5,498) and CT HEAD WITHOUT CONTRAST (5,179); labels are shown only when seen in at least 100 reports. The model input of these reports is the impression in 134,770 and the full text in 1,288; it is never the findings, because the findings are empty.

**Findings with text: how they end.** Not cut (at a canonical header or at the end of the text): 964,355 (94.4 %). Cut inside (at a header that is not a canonical section, with a canonical header later): 55,788 (5.5 %). Cut trailing (at such a header, with no canonical header later): 1,184 (0.1 %). For the cut inside, the part of the text between the findings header and the next canonical header that lies after the cut has a median of 0.74 (quartiles 0.33 and 0.88). The largest labels that end the findings inside are PROCEDURE (8,421 reports), UPPER ABDOMEN (4,773), OSSEOUS STRUCTURES (3,365), BREAST ULTRASOUND (2,874) and ABDOMEN (2,630).

**Reports whose model input is the findings** (impression missing or without text): 104,293, which is 6.5 % of the reports in scope. Not cut: 102,856 (98.6 %); cut inside: 256 (0.2 %); cut trailing: 1,181 (1.1 %). Cut together: 1,437, which is 1.4 % of this group and 0.09 % of the reports in scope. A report with a findings header and no text is never in this group.

**Crossed with the reader's findings answer** (random sample of 150, reader 1; the totals of the columns are those of 10.2, so the tool hides a second cell whenever it hides a small one).

- All 30 reports rated not applicable are in the group without a findings header.
- Every report of the sample with a findings header and no text is rated no (none yes, none not applicable). They are the largest group of the 22 reports rated no; the exact number is in the local file. The two other groups that hold a no, cut inside and no findings header, have fewer than 10 reports each.
- No report of the group not cut is rated no.
- Reports cut inside are rated yes and no (fewer than 10 each): a cut is an indicator and not an error.
- Fewer than 10 reports are rated yes and fewer than 10 rated no although the tool finds no findings header. This count does not explain them (the notes of 10.3 name a variant name, a missing colon, a combined label or a long label, each in fewer than 10 reports); the review ids are in the local file.

**What the count shows.**

- By the indicators, the extraction of the findings is incomplete in about 12 % of the train reports (8.5 % without text, 3.5 % cut inside; 191,846 reports). The main mechanism is a sub-heading directly after the findings header, which follows from the rule of section 4 (any header ends a section).
- The effect on the section-based model input is small. The impression is the input wherever it has text; the findings are the input in 6.5 % of the reports, and in that group 1.4 % are cut. The structure features of F2 count the presence of a header, not its text, so an empty or cut findings section does not change them.
- A change of the parser that keeps the findings across a sub-heading would change the findings of up to 191,846 reports, but the model input of at most 2,725 (the 1,437 cut reports of the group above and the 1,288 reports with empty findings and no impression text, which use the full text now), which is 0.17 % of the reports in scope. The impression and the structure features would have to be checked first (section 10.3).
- The same mechanism for the impression (an impression header without text, impression text that ends at an unmapped header) is measured by the section diagnostics of the text-feature script (section 9, item 2) and was part of the manual validation (10.2).
- Not measured: in how many cases the text after a sub-heading belongs to the findings. The reader's rating of the random sample is the only error measure.

**Options for the team** (section 7). The options of 10.3 stand and nothing is decided here. This count adds the sizes above to them, and it removes the last point of 10.3, which asked how often a sub-heading ends the findings.
