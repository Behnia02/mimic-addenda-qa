# Reading guideline: types of addenda (WP0 rule check)

Version: 1.0. Fixed on 2026-11-04, before the first item is read. It is committed before reading starts and not changed afterwards; the commit is its freeze. The reading sheet, the answers and the comments stay local.

## Purpose

WP0 sorts every linked addendum into a type with fixed keyword rules (`addenda.addendum_types`, draft scheme WP0-types-v0.1) and counts which types the review queue finds and misses. This reading checks the rules on real addenda: for each addendum you decide **why it was written**. The rule's answer is compared with yours afterwards (`tools/wp0_addendum_types.py check`). You do not judge whether the addendum was necessary, correct or clinically important, and you do not judge the original report.

## What you see and what you do

The sheet `processed/wp0/wp0_read_sheet.csv` has one row per item: `item_no`, `addendum_text` (several addenda of one report are separated by a line `---- next addendum ----`), and three empty columns: `reader_type`, `reader_second_type`, `comment`. You see neither the rule's type nor the report; do not open `wp0_read_key.parquet` or any other file to find them out. Read the rows in the order of the sheet.

- **`reader_type`** (required): exactly one type from the list below, lower case, spelled as given.
- **`reader_second_type`** (optional): a second type only if the addendum clearly has a second, separate reason. Leave it empty otherwise.
- **`comment`**: required for `other` (a short label of what the addendum is, see below) and for every item you were unsure about (start with `unsure:` and the reason). Never copy text from the addendum into the comment; describe it in your own words.

## The main question

*What made this addendum necessary?* Choose the type of the main reason. Ask: what does the addendum change or add compared with the signed report?

## Types

| Type | Choose it when the addendum mainly … | Invented example |
|---|---|---|
| `pathology` | reports a biopsy or pathology result, or states whether it agrees with the imaging (concordant / discordant) | "Pathology shows benign fibroadenoma, concordant." |
| `laterality` | corrects the side (left / right) of a finding, an organ or the examination | "The nodule is in the right lobe, not the left." |
| `dictation` | corrects a typing, dictation or transcription error in the wording, where the intended finding was clear and its medical meaning does not change | "'Hypodense' was transcribed as 'hyperdense'." when the rest of the report makes the meaning clear; a wrong word, a misspelling, a garbled sentence |
| `correction` | corrects or withdraws medical content of the signed report other than the side: a finding, a measurement, a level, an organ, the impression, the exam or the date | "The lesion measures 12 mm, not 21 mm." "No fracture is present; the earlier statement is withdrawn." |
| `prior_study` | adds a comparison with a prior or outside study that was not available when the report was signed | "Outside CT now received; the nodule is unchanged." |
| `clinical_info` | takes into account clinical or laboratory information that arrived after signing (other than pathology): new history, a lab value, information from the clinical team | "Given the history provided afterwards, the finding most likely represents …" |
| `added_finding` | adds a finding or an interpretation that the signed report did not mention, without saying that the report was wrong (also after review by a second radiologist) | "Also noted is a small pleural effusion." |
| `recommendation` | only adds or changes a recommendation or follow-up, without new findings | "Follow-up CT in 3 months is recommended." |
| `communication` | only documents that results were communicated: who was told, when, how; the content of the report does not change | "Findings discussed with the ordering physician at 14:30." |
| `other` | none of the above. Write a short label in `comment` | see below |

**Labels for `other`** (use these if they fit, otherwise your own short label): `attending agreement` (the attending only states agreement or review), `technique or protocol` (contrast, sequences, technical quality), `exam or patient data` (wrong exam, patient, accession or order details), `administrative` (billing, scheduling, addendum to fix a system error), `images reprocessed` (reconstructions, additional images added without new findings), `empty or unreadable` (no usable text). This is the most important column for the next version of the scheme: the labels show which types are missing.

## Decision rules for edge cases

1. **Content before communication.** If the addendum changes or adds content **and** documents a call, the content type is `reader_type` and `communication` is `reader_second_type`.
2. **Content before recommendation.** A recommendation that follows from a new finding, a correction or new information belongs to that type; `recommendation` alone only when nothing else changes.
3. **Side errors.** A correction of the side is always `laterality`, even when other words are also corrected.
4. **Dictation or correction.** `dictation` when the error is in the wording and the meaning was already clear; `correction` when the medical content changes (a finding, a number, a level). If the addendum itself calls it a typing or dictation error but a measurement or finding changes, choose `correction` and add `dictation` as second type.
5. **Correction or added finding.** The addendum says that something in the report was wrong → `correction`. It adds something the report did not mention, without saying the report was wrong → `added_finding`.
6. **New information after signing.** A prior study that arrived later → `prior_study`; a pathology result → `pathology`; other clinical or lab information → `clinical_info`. This holds even when the impression changes because of it.
7. **Prior study that was available.** A comparison with images that were already available at signing (the addendum says so, or there is no hint that they arrived later) is `added_finding` (the comparison was missing), not `prior_study`.
8. **Several addenda of one report.** Type the addenda together: the main reason across all of them is `reader_type`, a clearly separate second reason is `reader_second_type`.
9. **Cannot decide.** Choose the most likely type and write `unsure:` with the reason in `comment`. Do not leave `reader_type` empty for an item you have read.

## Rules for the reading

- Do not change an earlier answer after reading later items, except to fix a typing error (note it in `comment`).
- Save the sheet as **CSV UTF-8** with the same name in the same folder. Do not save it as an Excel workbook and do not rename a workbook to `.csv`.
- Optional second reading: the tool printed 30 item numbers when it wrote the sheet. If a second reader is used, they read only those items on their own copy, without seeing the first reader's answers, and nobody talks about items until both readings are finished.
- The sheet contains addendum text: keep it on your own computer in the `processed/wp0` folder. Do not copy it to cloud storage, email, chat tools or any AI tool, and do not print it. Outside the laptop only the output of `tools/wp0_addendum_types.py check` is shared (type, number of items, percentages: no text, no comment).
- No time limit. Take breaks; about 150 items are 1.5 to 2 hours.
