# Reading guideline: audit of the review queue's "false positives" (WP6)

Version: 1.0. This file is frozen before the sample is drawn and is not changed afterwards: its SHA-256 is part of the WP6 seal (`results/audit_wp6_seal.json`). All examples below are made up; no text comes from MIMIC.

## Purpose

The review queue ranks radiology reports by how likely they are to need a second look. Some reports near the top of the queue never received an addendum. This audit asks whether such reports nevertheless show a problem that a quality reviewer would want corrected or clarified. You judge each report as written; you do not judge whether the patient's diagnosis is right, and you do not guess what happened afterwards.

## What you see and what you do

Your sheet has one row per report: `item_no`, `exam_name`, `report_text`, and three columns to fill: `label`, `type` and `comment`. Some reports come from the top of the queue and some from far below it, mixed in a random order; you are not told which is which and must not try to find out. Read the rows in the order of the sheet. Read the whole report before you answer. Answer every row.

## The label

**A: clear problem.** A reviewer would ask the radiologist to correct or clarify the report, because something in it is wrong, contradictory or missing in a way that matters for its use. Typical cases:

- the side, organ, level or number contradicts itself, the exam name or another section (made-up: exam "knee left"; the impression describes "the right knee");
- the impression contradicts the findings (made-up: the findings say "no fracture", the impression says "fracture of the distal radius");
- a word or phrase is garbled so that the meaning changes or cannot be read (made-up: "there is now evidence of pneumothorax" where "no" is clearly meant from the rest of the report);
- the question in the indication is not answered at all (made-up: indication "rule out appendicitis"; nothing about the appendix anywhere);
- a measurement or comparison is self-contradictory (made-up: "stable at 12 mm, previously 6 mm").

**B: possible problem.** Something is unclear or incomplete, but not wrong: ambiguous wording, a hedge where a clearer statement or a recommendation would be expected, a minor omission that a reviewer might query. When you hesitate between A and B, choose B.

**N: no visible problem.** The report is internally consistent and answers what it was asked. Brief, templated or normal reports are N.

**U: cannot judge.** Only when the text does not allow any judgement (for example, it is cut off or nearly empty). Always write the reason in `comment`.

## The type (only for A and B)

One of: `laterality` (left / right or side mismatch), `inconsistency` (any other contradiction inside the report or with the exam name), `dictation` (garbled or wrong word, typing or speech-recognition error), `omission` (something required is missing, including an unanswered clinical question), `other` (write a word in `comment`). If several apply, choose the one that matters most.

## Decision rules

1. **Judge the text, not the medicine.** You are not asked whether a finding is clinically right, only whether the report is consistent, readable and complete.
2. **Opposite side is not always a conflict.** A report may legitimately mention the other side (a comparison with the contralateral side, a finding that crosses the midline, "the right side is normal"). It is A only when the side of the examined part is contradicted.
3. **Hedging alone is B at most.** "Cannot exclude", "possibly" or "clinical correlation recommended" is not a problem by itself; it is B only when a reviewer would reasonably ask for a clearer statement.
4. **Template text is not a problem.** Standard phrases, empty optional sections and de-identification marks (underscores replacing names or dates) are N, unless they make the report contradict itself.
5. **One clear problem is enough for A.** You do not need to find all of them.
6. **No hindsight.** Do not let the position of a row, the exam type or anything outside the text change your answer.

## Rules for the reading

- Work only from the sheet written by `tools/audit_wp6.py sheets` (or the pilot sheet), never from any other file.
- Save the sheet as **CSV UTF-8** with the extension `.csv`, in the same folder. Do not save it as an Excel workbook.
- Do not change an earlier answer after reading later items, except to fix a typing error (note it in `comment`).
- The second reader reads the second-reader sheet without seeing the first reader's answers; do not discuss items until both have finished.
- Report text never leaves the laptop and is never pasted into any AI tool.
