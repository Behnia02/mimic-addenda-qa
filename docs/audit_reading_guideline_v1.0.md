# Reading guideline: manual audit of the type-A rule (stage 1)

Version: 1.0 (2026-10-20). Frozen on 2026-10-20. This file is not changed after it is frozen: its SHA-256 is part of the audit seal. A copy is kept in the repository (`docs/audit_reading_guideline_v1.0.md`); the reading sheets, the labels and the comments stay local.

## What you see and what you do

Two readers share the reading. Reader A has the items with an odd item number, reader B those with an even one (task `primary`). Each reader also reads a second time some items that the other reader labelled first (task `second`); you never see the other reader's labels. Each row of your sheet is one addendum: task, item number, exam name, the original report as written, and the addendum. You do not see the rule's flag, the stratum or the period, and you must not try to find them out. Read the rows in the order of the sheet. For each row fill in `label` (A, B, C or unclear), tick `also_A` with `x` when it applies, and use `comment` for anything you were unsure about. Read the whole addendum before you decide.

## How to decide the label

Ask what **new thing triggered the addendum**: why was it written? The label follows the trigger, not the length of the text. A short pathology result followed by a long recommendation is still about the result; a long discussion that ends with a one-line "pathology concordant" is still mainly about the discussion, and that line is what the tick `also_A` is for.

**A needs a stated result.** An addendum is A only when it says what a pathology report or a procedure showed, or says whether such a result fits the imaging. These are **not** results, whatever their length: a recommendation (follow-up imaging, biopsy, excision), a plan, a statement of what will be done, the text of a guideline or a citation, a comment on the clinical context, or an extra remark. If the only thing that could make it A is one of these, it is **C**.

## Labels: what is the addendum mainly about?

| label | meaning | typical content (made-up wording) |
|---|---|---|
| **A** pathology correlation | The addendum reports the pathology result of a biopsy or procedure and/or states whether it fits the imaging. | "Pathology: invasive ductal carcinoma. This is concordant with the imaging findings." · "Benign fibroadenoma, concordant; return to routine screening." · "Pathology shows benign tissue, which is discordant; surgical excision is recommended." |
| **B** comparison with prior or outside images | The addendum compares the exam with images that were not available at signing (prior studies, outside films, older mammograms). | "Outside images are now available. Compared with them, the nodule is stable." · "Prior mammograms received; the asymmetry is unchanged since then." |
| **C** other | Anything else: correction (side, level, measurement, wording), communication of findings, additional findings, recommendations, reconstructions or extra views, administrative notes. | "Correction: the lesion is in the LEFT kidney." · "Findings were discussed with the ordering physician by phone." · "Additional reformatted images show no fracture." · "Additional nodule seen in the right lobe; ultrasound follow-up is recommended." |
| **unclear** | Only when you cannot decide after reading the whole addendum and the report. Not for "the text is long" or "medically complex". Always write a short reason in `comment`. | |

## The tick `also_A`

Tick `x` when the addendum **also** contains a pathology correlation (a pathology result of a procedure, or a concordance statement between such a result and the imaging), even if its main purpose is B or C. Example: an addendum that mainly corrects a measurement and also says "pathology concordant" gets label C and `also_A` = x. For label A the tick is not needed.

## Decision rules for edge cases

1. **Pathology mentioned only as history** ("known biopsy-proven lymphoma", "history of breast cancer") is **not** a pathology correlation → not A, no tick.
2. **Pathology still pending** ("pathology results to follow", "will be addended when available") without a result and without a concordance statement → **C**. Write exactly `pending` in `comment` (nothing else in that cell) when the pending statement is the reason for the label C. The analysis also counts these items once as A, so the label you choose here does not by itself decide the result.
3. **Concordance statement without a named diagnosis** ("results concordant") → **A**, when the concordance is between a pathology or procedure result and the imaging. Concordance between two imaging studies is not a pathology correlation: see rule 7 and the label B.
4. **Discordant results** with a recommendation (repeat biopsy, excision) → **A**.
5. **Pathology of a different, earlier procedure** used to interpret this exam → **A** if the addendum states whether it fits the imaging, otherwise C.
6. **Two purposes of equal weight** (neither is clearly what triggered the addendum): choose the label for the first purpose in the text and tick `also_A` if one of them is A. If one purpose clearly triggered the addendum, that one decides, whatever the order or the length.
7. **Comparison with images taken the same day or with a different exam that was already available at signing** → **C** (no new information arrived), unless the addendum says the images were not available before.
8. **Attending or supervision statements only** ("I have reviewed the images and agree") → **C**.
9. **Recommendation, plan or added comment without a result** (for example "follow-up ultrasound recommended", a guideline citation, a remark on the clinical context) → **C**, even when it appears next to, or after, a finding. If a pathology result is also stated, rule 6 applies.

## Rules for the reading

- Do not change an earlier label after you have read later items, except to fix a typing error (note it in `comment`).
- Work only from the sheet written by `tools/audit_split_readers.py sheets` for your reader letter, never from the sheets written by the draw.
- Save the sheet as **CSV UTF-8** with the extension `.csv`, in the same folder and with the same name. Do not save it as an Excel workbook (`.xlsx`) and do not rename a workbook to `.csv`.
- Second readings are done without seeing the other reader's label. Do not talk about items until both of you have finished all second readings.
- Disagreements in the second readings are discussed afterwards; the agreed label goes into `audit_consensus.csv` (item number, label, also_A, and `pending` in `comment` when rule 2 applies). If you cannot agree, the supervisor decides.
- The sheets contain report text: keep them on your own computer in the audit folder. Do not copy them to cloud storage, email, chat tools or any AI tool, and do not print them. The only file that leaves your computer is the labels file written by `tools/audit_split_readers.py export` (task, item number, label, ticks: no text and no comment).
- No time limit. Take breaks; long sessions make labels less reliable.
