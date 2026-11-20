# Text cleaning rules (decision C1)

Status: decided. R1 is the main rule and R2 the sensitivity analysis (decided on a rule fixed before the review; labels from one reviewer, with informal cross-checks by a second team member and no formal agreement statistic). Rules version: C1-v2.3. Decision records: C1 decided, C2 decided (2026-10-21), C3 accepted (2026-10-19), C7 decided except the scope of the outcome, which waits for the audit (`docs/decision_records/decision_log.md`). C2 and C3 are not covered here.
All examples are invented. No real MIMIC text appears in this document, only aggregate numbers.
In the examples, `<KEYWORD>` stands for the word that marks an addendum.

## 1. The problem

The outcome of the project is whether an original radiology report has a linked addendum. Some original reports
already contain addendum-related content inside their own text. Part of that content was added after the report
was signed, so a model that sees it can predict the outcome from the label itself. This is leakage.

Not every mention is leakage. Some are legitimate statements written at signing time, for example that an
addendum will be issued when prior images arrive. The cleaning must remove the first kind and keep the second.

## 2. Why the old rule (cut any line that starts with the keyword) was wrong

MIMIC text is hard-wrapped at about 80 characters. A word in the middle of a sentence can land at the physical
start of a line, and a rule based on line starts mistakes it for a header and cuts real content. The old rule
also masked every mention, which hid the difference between content added after signing and statements
written at signing. Both behaviours are replaced by C1.

Synthetic example of the hard-wrapping false positive (the line break falls inside a sentence):

```
Synthetic findings are stable. Further review is pending, and an
<keyword> will be issued when prior images arrive.
Synthetic final line.
```

This text must stay unchanged. The line that starts with the word is not a header.

## 3. Four kinds of mention

| Kind | Example (synthetic) | R1 (main) | R2 (sensitivity) |
|---|---|---|---|
| Plain addendum header | `<KEYWORD>: invented sentence.` | Cut from the header onwards | Cut from the header onwards |
| Attending-review block | `<KEYWORD> AT ATTENDING REVIEW: invented text.` | Kept | Cut |
| Reference to an existing addendum | `See <keyword>.` / `An <keyword> was issued.` | Whole sentence removed | Whole sentence removed |
| Future or conditional announcement | `An <keyword> will be issued when prior images arrive.` | Kept | Kept |

A header can have a short label before the colon, and an uppercase header at the start of a paragraph counts
even without a colon. If several valid headers appear, the text is cut at the first one.

Two refinements came with version C1-v2.3: when a short upper-case prefix comes before the keyword, the cut starts at the beginning of that line; and when a reference to an existing addendum sits inside brackets, only the bracket is removed.

## 4. The rule and the order of operations

`clean_report_text(text, rule) -> (text_clean, addendum_only_report)` with `rule` = "R1" (default) or "R2", implemented only in
`src/addenda/text.py`. Notebooks and models must not reimplement it.

Order of operations:

1. Normalize special Unicode whitespace to a normal space or newline. The line structure is preserved,
   because section extraction (C3) needs it later.
2. Cut at the first valid addendum header. R1 keeps attending-review blocks, R2 cuts them as well.
3. Remove, at sentence level, references to an addendum that already exists.
4. Keep future and conditional announcements. This is not a separate operation: step 3 only removes references to an addendum that already exists, so announcements stay in the text.
5. Strip trailing whitespace. Only the end of the text is stripped; spaces at the end of inner lines are kept.
6. Set `addendum_only_report = 1` if the cleaning removed addendum-related content and fewer than 20 words are left.

Because announcements stay in the text, the number of remaining mentions is not expected to be zero. A check
that requires zero mentions would be wrong.

## 5. Why R1 is the main rule

The two rules differ only in "addendum at attending review" blocks (149 training reports in the recognised forms). R1 keeps them, R2 cuts them.

The timing of these blocks is not observed in the data, so the question was decided on content. All 149 training reports where the rules differ were read locally by one reviewer, with a decision rule fixed before the labelling. Every block had been written at the attending review, which happens before the final signature, and none showed a sign of later timing. A sample of the other mentions of "attending review" (those without the keyword) also showed no post-signing content, so the rule is not extended to them. Under the pre-agreed rule this makes R1 the main rule. A second team member cross-checked part of the sample informally; no formal agreement statistic was computed. The choice matters little for the models: with R2 instead of R1, the recall of B3 at 3 % capacity changes by −0.16 / −0.13 / −0.23 percentage points (reference / c1 / c3; `results/models/sensitivity_S1_b3.json`).

Trade-off: under R1 the keyword stays in the attending-review headers. This is not leakage, because the header exists at signing, but it could be a shortcut for a model. These headers explain only a small part of the remaining mentions: the word still appears in about 7.6% of the positive reports under R1, and cutting the attending-review blocks as well (R2) lowers this share by only about a quarter of a percentage point (decision record C1, section 2.3); most remaining mentions are announcements of a later addendum, kept on purpose because they are written at signing. R2 is kept as a sensitivity analysis to test whether these blocks drive model performance. The strong association of these blocks with the outcome in the EDA is more likely a workflow association (cases with attending revisions also receive addenda more often). This is a reading of the labels, not a tested claim.

Files: `text_clean.parquet` = R1, `text_clean_R2.parquet` = R2. The rule description is in `docs/decision_records/decision_record_C1_inline_addenda.md`.

## 6. addendum_only_report

If the cleaning removes addendum-related content from a report and fewer than 20 words are left, the report has no useful text from the time
of signing, and `addendum_only_report = 1`. These reports are excluded from the modelling
cohort (decided with C1). A normal short report that the rule did not change is not flagged.

## 7. How the rule was chosen and applied

- All decisions were selected using training-split evidence only.
- Validation and test were not used to choose regexes, adjust rules or set thresholds.
- The rule is fixed. It is not learned from the distribution of any split.
- The cleaning runs once on the full dataset, and the same rule is applied to train, validation and test.
- The transformation never uses the outcome or the split assignment.
- Candidate changes to the rule (version 2) were tested on the labelled review sample, and only those that survived a re-check of every changed report were kept.

## 8. QA results (train split, aggregates only)

All integrity checks pass: row count equal to the dataset, no null cleaned text, no prohibited Unicode
whitespace, no removable header left, and the cleaned text is never longer than the raw text.

| Measure (train) | R1 (main) | R2 |
|---|---|---|
| Reports with words removed | 407 (379 negatives, 28 positives) | 556 (483 negatives, 73 positives) |
| Median words removed among changed | 28 | 31 |
| addendum_only_report (total) | 14 | 14 |

These match the values expected in the C1 decision record. The split of the addendum-only reports by outcome is not shown, because one of the two cells is below 10. On the full dataset the summaries report the number of reports with words removed (`reports_words_removed`) and the addendum-only count rounded to 10; the training count and the full-data count are not shown side by side, because their difference would reveal a small count.

Mentions that remain after R1: 7.58% of positives and 0.097% of negatives (under the first version of R2 they were 7.30% and 0.089%).

The cleaning changes 0.16% of the positive reports and 0.024% of the negative ones, as expected: inline addendum text occurs almost only where an addendum exists.

Almost every report changes in characters (1,603,504 of 1,604,680), because whitespace is normalized and trailing
whitespace is stripped. For this reason, "changed" in this document means that words were removed.

### Does the cleaning create new leakage?

Median length before and after cleaning (R1), by outcome:

| | Words raw | Words clean | Chars raw | Chars clean |
|---|---|---|---|---|
| Negatives | 113 | 113 | 784 | 783 |
| Positives | 237 | 237 | 1635 | 1632 |

The cleaning barely changes the length distribution of either group (the quartiles of the word counts do not move, and the character quartiles move by at most three characters), so it does not create a length pattern that favours the outcome. Positive reports are about twice as
long as negative ones before cleaning. That difference already exists in the raw data and is not caused by the
cleaning. A model may use length as a signal, and this should be kept in mind when results are interpreted.

## 9. Limitations

- The timing of some blocks is inferred from their content. It is not observed directly in the data.
- The rule only covers the keyword and its variants that were identified in the training split.
- A few reports may still hold information added after signing that the rule does not recognise. The conclusion on the other "attending review" mentions rests on a sample, so some residual risk remains.
- Results come from one center and one text format.
- Header-form announcements are still cut. Protecting them was implemented and then rejected, because it let a real later addendum into the text. A local review of 20 ordinary cuts found fewer than 10 wrong cuts; the sample is too small for a reliable rate.
- Edge cases of the rule remain: mid-sentence colons, labels longer than 40 characters or with punctuation, attending-review blocks without a colon, and sentence boundaries affected by decimals, abbreviations and headers without a full stop. Their frequency is measured in the local review sample.

## 10. Version and approval

| Item | Value |
|---|---|
| Rules version in the sidecar | `C1-v2.3` |
| Decided on / by | R1 as main rule: decided on the pre-agreed rule; labels from one reviewer, with informal cross-checks by a second team member and no formal agreement statistic (second review closed on 2026-10-21; wording corrected on 2026-11-13). Decision record C1: DECIDED. |

## 11. Privacy and de-identification

MIMIC-IV-Note is de-identified by its authors before release. The free text was processed with a rule-based method combined with a neural network, and each piece of protected health information is replaced by a placeholder made of three underscores (see the dataset documentation on PhysioNet). Automated de-identification is not guaranteed to be perfect, so the project does not rely on it alone.

### Check on the cleaned text

We scanned the cleaned text (R1, version C1-v2.3) of the 1,604,680 training reports for residual patterns that look like identifiers. This is a pattern check: a match is not proof of a real identifier, and the absence of matches is not a certification of anonymisation.

| Pattern | Reports matching |
|---|---|
| Email-like | 0 |
| URL-like | 0 |
| Phone-like | 0 |
| SSN-like | 0 |
| Number with 7 or more digits | 0 |
| Numeric date-like | fewer than 10 |

Placeholders: 1,456,719 reports (90.8%) contain at least one de-identification placeholder, with a median of 2 per report. No other placeholder format was found. The cleaning did not change placeholders in any report where it removed no words (0 differences).

Open point: 9,463 reports (0.6%) contain a run of underscores whose length is not a multiple of three. The count is the same with R1 and R2, so it comes from the original text and not from the cleaning. We have not explained it yet. It may be formatting rather than placeholders, and it will be reviewed locally, without copying any text. Closed on 2026-10-22 as a documented limitation (decision log): the runs are in the original text, identical under R1 and R2, and the cleaning leaves all placeholders unchanged, so they do not affect the cleaning or the features.

Conclusion: apart from the open point, these patterns give no sign that additional cleaning is needed.

### What this cleaning does and does not do

- It adds no further anonymisation layer and does not replace identifiers with codes.
- It leaves the de-identification placeholders unchanged in the main version.
- It never tries to recover or infer identifiers.
- Splitting text into words for the model (NLP tokenisation) belongs to the modelling stage, not to this cleaning.

### Controls used in the project

- Report text is processed only on approved local machines, under the PhysioNet data use agreement. It is never sent to external services, including language models.
- Only aggregate results leave the local environment. Counts below 10 are suppressed, and no published number may allow a hidden count to be worked out by subtraction.
- A pre-commit leak guard blocks data files, notebook outputs and report text from being committed.
- The project makes no attempt to re-identify any person or institution.

The team considered whether an extra privacy step is needed and kept the controls above. This section documents that reasoning.

## 12. Bias considerations

The cleaning rule is fixed and applied in the same way to every report. It never uses the outcome, the split or any patient characteristic. Overall it changes 0.025% of the training reports (R1). The share by group is in `results/privacy_fairness_checks.json`.

### What we checked

On the training split (1,604,680 reports, 17,887 with a linked addendum, 1.11%) we looked at gender, age at report, race, language, insurance and marital status, their interactions, and which columns could act as proxies for gender, race or age.    Gender, race, language, insurance and marital status are used only in the evaluation. Age at report is a candidate feature in the build (role `feature`), so whether it enters a model is a decision for the team; it is also an evaluation group. Age at report comes from the build (`age_at_report`) and is grouped as in the EDA (17-29, 30-44, 45-59, 60-69, 70-79, 80+). Small cells are hidden and complemented, and rates are shown only when their counts are visible. The script is `scripts/06_privacy_fairness_checks.py`; it stops if the cleaned text is not R1 with the expected rules version. The group definitions are implemented once in `src/addenda/fairness_groups.py` (`M4-v1`); the script writes the groups of every report of all splits to the local file `fairness_groups.parquet` (`--groups-only` does only this and reads no text), which the fairness evaluation reads.

**How race and language are assigned.** Insurance, marital status, race and language are recorded per hospital stay. A report only has the value of its own stay, and about half of the reports (50.5%) have no linked stay. Three definitions were compared: patient level (the patient's most frequent value), report level (the value of the report's own stay) and hybrid (the report's own value if informative, otherwise the patient's most frequent informative value). The hybrid definition and the patient-level one give almost the same group rates and cover 87.1% of the reports for race and 81.2% for language, against 46.3% and 43.9% at report level. Between the patient-level and the hybrid definitions, 20,702 reports (1.3%) get a different race group: 12,162 (0.8%) move from one recorded group to another, and 8,540 (0.5%) have no recorded race at patient level but get one from the fallback. Decision (M4, 21 October 2026): race uses the hybrid definition; language is descriptive only and is not a fairness group; age uses the EDA groups from `age_at_report`, which stays a candidate feature; gender is as recorded; insurance and marital status are the value of the report's own stay, and reports without a stay form their own group. Results are always shown for all reports and for reports with a linked stay only. The hybrid fallback also uses admissions after the report, which is acceptable because the groups are used for evaluation only. The numbers below use this definition.

### Findings

**1. The outcome rate differs between groups.**

| Group | Level | Reports with a linked addendum |
|---|---|---|
| Gender | Female | 1.36% |
| | Male | 0.83% |
| Age at report | 17-29 | 1.17% |
| | 30-44 | 1.27% |
| | 45-59 | 1.25% |
| | 60-69 | 1.14% |
| | 70-79 | 0.99% |
| | 80 or older | 0.83% |
| Race group | White | 1.06% |
| | Black | 1.18% |
| | Hispanic/Latino | 1.12% |
| | Asian | 1.30% |
| | Other | 1.13% |
| | not_recorded | 1.24% |
| Language | English | 1.09% |
| | not_recorded | 1.24% |

Women have a higher rate than men. The EDA explains a large part of this gap: breast procedures concentrate planned pathology-correlation addenda (type A) in female patients (decision record C7, §3 point 4). Exam type is not controlled here, so the difference is a workflow effect rather than a sign of report quality; it will be checked again under the outcome variants without type A (c1 / c3).

**2. Care setting moves the rate more than any demographic group.** Reports without a linked stay (50.5% of the reports) have an addendum rate of 1.43%, against 0.73% to 0.86% inside stays, in every race and language group. Within each insurance type the race differences are small. Medicare has the lowest rate in every race group (0.60% to 0.73%), probably partly because of age, which has not been tested. Part of the race differences at patient level may therefore come from the mix of care settings. This is a reading of the numbers, not a tested claim, so fairness results are always shown with and without a linked stay.

**3. Language cannot be used as a fairness group.** After the recoding of the unknown value, language only has English and not_recorded, so patients who do not speak English cannot be evaluated.

**4. Proxies.** We measured the association (Cramér's V, 0 = none, 1 = perfect) between candidate columns and gender, race and age. No column that could be a model input is a strong proxy for gender or age. The highest are moderate: marital status (0.23), exam name (0.20) and modality (0.20) with gender, and insurance (0.23) and marital status (0.19) with age; insurance and marital status are not model inputs. The only strong association is language with race (0.46), and language is not a model input either. Exam type is linked to gender as expected, because of breast imaging. Text length is a weak proxy for all three (0.05 or less). This finds single columns only: a combination of columns, or the report text itself, can still predict a group, and a text-based test is still to be done.

### Evaluation plan (decided with M4, 2026-10-21)

- **Selection:** one global ranking by predicted risk, and the top 3%, 5% and 10% of the evaluation split are selected for review. No group-specific thresholds.
- **Metrics per group:** selection rate, recall and precision, each compared with random selection at the same budget. The main fairness gap is recall, because an addendum should have the same chance of being flagged in every group. Selection-rate gaps are reported but are not treated as unfair on their own, since base rates differ.
- **Reference group:** the largest group among those with an informative value (for example white for race), never the care-setting group. Each group is also compared with the overall rate, and the largest gap between groups is reported.
- **Minimum group size:** it is the number of positives in the evaluation split that counts, because recall is computed over them. Below 100 positives a group is not reported on its own; from 100 to 299 it is reported as indicative only; from 300 it is interpreted.
- **Uncertainty:** 95% intervals by bootstrap over patients, not reports. The test split is used once, at the end.
- **Validation guard (added 2026-11-20):** on the validation split, the fairness guard that can remove a candidate (groups sex, age group and race; at least 100 positives per group; recall below 0.8 × the overall recall with the interval of the gap below 0; 10 % capacity) is defined in `docs/modelling_protocol.md`, §5 and §6t. The rules of this section apply to the analysis on the test split.

### Risks that remain

- **Outcome proxy.** A linked addendum is a workflow event, not a confirmed error. It may reflect reporting habits, exam type or urgency rather than report quality, and a model may learn those habits.
- **Length shortcut.** Positive reports are about twice as long as negative ones in the raw text (median 237 words against 113), and the cleaning does not change this.
- **The report text.** Text can encode gender and age. The proxy check covered columns only.
- **Small groups.** Some groups and most intersections will have few positives in validation and test, so their results will be noisy.
- **Missing group information.** About half of the reports have no linked stay, and race is not recorded for 12.9% of the reports even with the hybrid definition. Race is recorded administratively.
- **Single centre.** All data come from one hospital and one reporting style, so results may not generalise.

The team wants to address these points in the modelling and evaluation stage.