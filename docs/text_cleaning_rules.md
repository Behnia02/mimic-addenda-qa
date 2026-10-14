# Text cleaning rules (decision C1)

Status: ready for review. The choice between R1 and R2 is open (see `eda-change-log-post-handover.md`, K2): R1 is the provisional rule used in the EDA, R2 the alternative to test. Both are implemented and produced; the decision follows the evidence listed in §9. C2 and C3 are not covered here and are treated as final only when formally approved.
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

| Kind | Example (synthetic) | R1 (provisional) | R2 (alternative) |
|---|---|---|---|
| Plain addendum header | `<KEYWORD>: invented sentence.` | Cut from the header onwards | Cut from the header onwards |
| Attending-review block | `<KEYWORD> AT ATTENDING REVIEW: invented text.` | Kept | Cut |
| Reference to an existing addendum | `See <keyword>.` / `An <keyword> was issued.` | Whole sentence removed | Whole sentence removed |
| Future or conditional announcement | `An <keyword> will be issued when prior images arrive.` | Kept | Kept |

A header can have a short label before the colon, and an uppercase header at the start of a paragraph counts
even without a colon. If several valid headers appear, the text is cut at the first one.

## 4. The rule and the order of operations

`clean_report_text(text, rule) -> (text_clean, addendum_only_report)` with `rule` = "R1" or "R2", implemented only in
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

## 5. R1 and R2: an open comparison

The two rules differ only in "ADDENDUM AT ATTENDING REVIEW" blocks (about 149 training reports in the recognised forms). R1 keeps them, assuming they were written at countersigning, before final signing. R2 cuts them, assuming they may have been written after signing. The timing of these blocks is not observed in the data, and a strong association with the outcome does not reveal it, so the earlier argument for R2 based on the observed / expected ratio no longer counts as a reason for the choice (change log, entries C1-1 to C1-11).

Both rules are produced (`text_clean.parquet` = R2, `text_clean_R1.parquet` = R1). The choice is made after the evidence in §9 is available; affected analyses are then recomputed. The rule description is in `docs/decision_record_C1_inline_addenda.md`.

## 6. addendum_only_report

If the cleaning removes addendum-related content from a report and fewer than 20 words are left, the report has no useful text from the time
of signing, and `addendum_only_report = 1`. The current proposal is to exclude these reports from the modelling
cohort. A normal short report that the rule did not change is not flagged.

## 7. How the rule was chosen and applied

- All decisions were selected using training-split evidence only.
- Validation and test were not used to choose regexes, adjust rules or set thresholds.
- The rule is fixed. It is not learned from the distribution of any split.
- The cleaning runs once on the full dataset, and the same rule is applied to train, validation and test.
- The transformation never uses the outcome or the split assignment.

## 8. QA results (train split, aggregates only)

All integrity checks pass: row count equal to the dataset, no null cleaned text, no prohibited Unicode
whitespace, no removable header left, and the cleaned text is never longer than the raw text.

| Measure (train) | R1 | R2 |
|---|---|---|
| Reports with words removed | 407 | 556 (483 negatives, 73 positives) |
| Median words removed among changed | 28 | 31 |
| addendum_only_report (total) | 14 | 14 |

These match the values expected in the C1 decision record. The split of the addendum-only reports by outcome is not shown, because one of the two cells is below 10. On the full dataset the summaries report the number of reports with words removed (`reports_words_removed`) and the addendum-only count rounded to 10; the training count and the full-data count are not shown side by side, because their difference would reveal a small count.

Mentions that remain after R2: 7.33% of positives and 0.09% of negatives.

Almost every report changes in characters (1,603,504 of 1,604,680), because whitespace is normalized and trailing
whitespace is stripped. For this reason, "changed" in this document means that words were removed.

### Does the cleaning create new leakage?

Median length before and after cleaning, by outcome:

| | Words raw | Words clean | Chars raw | Chars clean |
|---|---|---|---|---|
| Negatives | 113 | 113 | 784 | 783 |
| Positives | 237 | 236 | 1635 | 1631 |

The cleaning barely changes the length distribution of either group (quartiles also move by one word or a few
characters), so it does not create a length pattern that favours the outcome. Positive reports are about twice as
long as negative ones before cleaning. That difference already exists in the raw data and is not caused by the
cleaning. A model may use length as a signal, and this should be kept in mind when results are interpreted. The
model-based leakage probe is a separate analysis.

## 9. Limitations

- The timing of some blocks is inferred from their content. It is not observed directly in the data.
- The rule only covers the keyword and its variants that were identified in the training split.
- A few reports may still hold information added after signing that the rule does not recognise.
- Results come from one center and one text format.
- A review with synthetic examples found edge cases of the rule as specified in the decision record, shared by R1 and R2: header-form announcements and mid-sentence colons are cut, labels longer than 40 characters or with punctuation are not recognised, attending-review blocks without a colon are cut under R1 as well, and the sentence boundary ("." to ".") is affected by decimals, abbreviations and section headers without a full stop. How often these occur on the training split is being measured (count of affected cuts, local sample check of the cuts); a revised rule version is planned afterwards.

## 10. Version and approval

| Item | Value |
|---|---|
| Rules version in the sidecar | `C1-v1` |
| Decided on / by | Pending. Section 11 of the decision record is not filled in yet. |

## 11. Privacy and de-identification

MIMIC-IV-Note is de-identified by its authors before release. The free text was processed with a rule-based method combined with a neural network, and each piece of protected health information is replaced by a placeholder made of three underscores (see the dataset documentation on PhysioNet). Automated de-identification is not guaranteed to be perfect, so the project does not rely on it alone.

### Check on the cleaned text

We scanned the cleaned text of the 1,604,680 training reports for residual patterns that look like identifiers. This is a pattern check: a match is not proof of a real identifier, and the absence of matches is not a certification of anonymisation.

| Pattern | Reports matching |
|---|---|
| Email-like | 0 |
| URL-like | 0 |
| Phone-like | 0 |
| SSN-like | 0 |
| Number with 7 or more digits | 0 |
| Numeric date-like | fewer than 10 |

Placeholders: 1,456,719 reports (90.8%) contain at least one de-identification placeholder, with a median of 2 per report. No other placeholder format was found. The cleaning did not change placeholders in any report where it removed no words (0 differences).

Open point: 9,463 reports (0.6%) contain a run of underscores whose length is not a multiple of three. We have not explained these yet. They may be formatting rather than placeholders, and they will be reviewed locally, without copying any text. Owner and date: to be assigned in the next team meeting.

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

The cleaning rule is fixed and applied in the same way to every report. It never uses the outcome, the split or any patient characteristic.

### What we checked

On the training split (1,604,680 reports, 17,887 with a linked addendum, 1.11%) we compared four groups: gender, age at report, race group and language group. Age at report is the anchor age plus the report year minus the anchor year. Race and language come from admissions (most frequent value per patient), and reports of patients with no admission record are labelled Unknown. This patient-level definition differs from the build and the EDA, which use the value of the report's own stay; the team will fix one definition before the evaluation stage. These variables are used for evaluation only, never as model inputs. Small cells are suppressed as elsewhere in the project, and none was needed here.

### Findings

**1. The cleaning treats the groups alike.** It changes between 0.025% and 0.043% of the reports in every group, against 0.035% overall. The largest differences involve groups with few changed reports (15 to 25). This is a descriptive comparison, not a statistical test.

**2. The outcome rate differs between groups.**

| Group | Level | Reports with a linked addendum |
|---|---|---|
| Gender | Female | 1.36% |
| | Male | 0.83% |
| Age at report | Under 40 | 1.19% |
| | 40 to 64 | 1.24% |
| | 65 or older | 0.96% |
| Race group | White | 1.06% |
| | Black | 1.18% |
| | Hispanic/Latino | 1.13% |
| | Asian | 1.30% |
| | Other | 1.17% |
| | Unknown (no admission record) | 1.38% |
| | Unknown/Declined | 0.84% |
| Language | English | 1.09% |
| | Unknown | 1.21% |

Women have a higher rate than men. The EDA explains a large part of this gap: breast procedures concentrate planned pathology-correlation addenda (type A) in female patients (decision record C7, §3 point 4). Exam type is not controlled here, so the difference is a workflow effect rather than a sign of report quality; it will be checked again under the outcome variants without type A (c1 / c3).

**3. The text length after cleaning is similar across groups** (median between 100 and 130 words).

**4. Some variables are weak.** The language variable only separates English from unknown. In the race group, 9.6% of the reports belong to patients with no admission record, so their context is missing.

### Risks that remain

- **Outcome proxy.** A linked addendum is a workflow event, not a confirmed error. It may reflect reporting habits, exam type or urgency rather than report quality, and a model may learn those habits.
- **Length shortcut.** Positive reports are about twice as long as negative ones in the raw text (median 237 words against 113), and the cleaning does not change this.
- **Patient subgroups.** A model may capture addenda more often in some groups than in others. Subgroup performance is proposed for the evaluation stage only, never as model input.
- **Single centre.** All data come from one hospital and one reporting style, so results may not generalise.

The team wants to address these points in the modelling and evaluation stage.