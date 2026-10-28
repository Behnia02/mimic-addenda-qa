# Reading guideline: manual audit of the planned-marker flags (stage 2)

Version: 1.0. Frozen on 2026-10-25. This file is not changed after it is frozen: its SHA-256 is part of the stage-2 seal. A copy is kept in the repository (`docs/audit_stage2_guideline_v1.0.md`); the reading sheets, the answers and the comments stay local.

## Purpose

The outcome c3 treats an addendum as planned when the original report carries a planned marker: an announcement that an addendum will follow, a pending comparison, BI-RADS 0, or a statement that prior films will be retrieved. This audit checks the markers on real reports. You answer two questions per report; you do not judge whether the addendum is good, correct or clinically important.

## What you see and what you do

You read in two parts. Part 1 of your sheet has one row per report: task, item number, exam name, the report text, `q1_announced` and `comment`. Part 2 adds the addendum text (or `(no linked addendum)`) and `q2_planned`; it is written only after every q1 answer of part 1 is saved. The report is the cleaned text exactly as the rule saw it: sentences that refer to an addendum that already exists were removed, so what you read about an addendum is what the report said at signing. You do not see the stratum, the flags or the other reader's answers, and you must not try to find them out. Read the rows in the order of the sheet. Answers are `yes`, `no` or `unclear` (lower case); use `comment` for anything you were unsure about.

## Reading procedure: two parts

The first question must be answered from the report alone, so the addendum is not in the first file at all.

1. **Part 1 (q1).** `tools/audit_stage2.py sheets --part q1` writes a sheet with the reports only. Fill in `q1_announced` for **all** rows and save as CSV UTF-8 (same name, same folder). Correct any typing error now: after part 2 nothing can be changed.
2. **Part 2 (q2).** `tools/audit_stage2.py sheets --part q2` refuses to run while a q1 answer is missing or invalid. Then it writes the second sheet with your q1 answers and the addendum texts, and locks your part-1 file (read-only). Fill in `q2_planned` for every row that has an addendum; leave it empty when the row says `(no linked addendum)`.
3. The export checks that the q1 answers in the part-2 sheet are exactly those saved in part 1 and refuses otherwise. A q1 answer is therefore never changed after the addendum was shown.

## Question 1: `q1_announced`

*Does the report, as written at signing, say that an addendum will follow?*

**yes** when the report says that an addendum will be (or is expected to be) added later, for something that was still outstanding when it was signed: a pathology or other result, prior or outside images to be obtained and compared, additional views or imaging still to be done, a discussion with the clinician to be documented, a final read after a preliminary one. The wording can be future ("an addendum will be issued"), "to follow", "once the priors are received an addendum will be placed" or conditional on a concrete outstanding item ("if the outside images arrive, an addendum will be issued"). A statement that the report will be amended, updated or supplemented later for such an item counts the same way.

**no** when the word addendum appears without announcing one: a label or header of a block; a general remark about how addenda are made; a mention of an addendum that already exists; a possibility without any concrete outstanding item ("an addendum may be issued if needed"; write `generic` in `comment`); or the report announces only something else (a follow-up examination, a recommendation).

**unclear** only when you cannot decide after reading the whole report. Not because the text is long or difficult. Always write the reason in `comment`.

## Question 2: `q2_planned`

*Does the addendum deliver what the report said was still outstanding at signing?* Only for rows with an addendum.

First decide from the report alone (you have read it in part 1) what was outstanding: the thing the report announced; or, when nothing was announced, what the report left open: a comparison that was unavailable or pending at signing, an incomplete assessment (BI-RADS 0) that waits for additional imaging or prior films, a statement that prior or outside films will be requested. Then read the addendum.

**yes** when the addendum supplies that item: the comparison with the awaited priors, the pending result, the additional views or images, the final assessment after additional imaging, the documented discussion. What follows directly from it also belongs to it: an updated impression, a BI-RADS category, a recommendation that results from the new information.

**no** when the addendum is about something else (a correction of side, level, measurement or wording; a new unrelated finding; an attending or supervision statement; a communication that was not announced), when it says that the outstanding item is still not available, or when the report left nothing outstanding. Also **no** when the addendum delivers the outstanding item **and** contains an unrelated correction, an admitted error or a new unrelated finding: write `mixed` in `comment`. The reason: c3 removes planned addenda from the positives, so an addendum that also corrects the report must not be counted as planned; the planned share is then a lower bound.

**unclear** only when, after reading the report and the addendum, you cannot tell what was outstanding or whether the addendum delivers it. Always write the reason in `comment`.

## Decision rules for edge cases

1. **Header only.** "ADDENDUM", "Attending addendum" or a similar label without future wording is not an announcement: q1 = no.
2. **Concrete trigger.** An announcement needs a concrete outstanding item (a result, images, views, a discussion, a final read). Without one, q1 = no (`generic`).
3. **Announced something else.** The report announces one thing and the addendum delivers another: q2 = no.
4. **Several outstanding items.** If the addendum delivers at least one of them and nothing unrelated, q2 = yes, even if another is still outstanding.
5. **Pathology announced.** An addendum that delivers the awaited pathology result is q2 = yes, whatever its length.
6. **Comparison pending.** The comparison section says the prior or outside images are not available, pending or to follow, and the addendum compares with them: q2 = yes. An addendum that compares with images that were available at signing, or with other images than those awaited: q2 = no.
7. **BI-RADS 0 or retrieval.** An addendum that gives the final assessment after additional imaging, or compares with the retrieved prior films: q2 = yes. An addendum that only repeats the recommendation for additional imaging, or says nothing about it: q2 = no.
8. **Documented communication.** If the report announced that the findings would be discussed and documented in an addendum, an addendum that documents the discussion is q2 = yes. A documented discussion that was not announced: q2 = no.
9. **Hindsight.** Never let the addendum change your answer to q1.

## Rules for the reading

- Do not change an earlier answer after you have read later items, except to fix a typing error in q2 (note it in `comment`). A q1 answer is never changed once part 2 exists.
- Work only from the sheets written by `tools/audit_stage2.py sheets` for your role (P, A or B), never from any other file.
- Save the sheet as **CSV UTF-8** with the extension `.csv`, in the same folder and with the same name. Do not save it as an Excel workbook (`.xlsx`) and do not rename a workbook to `.csv`.
- Second readings are done without seeing the primary reader's answers. Do not talk about items until all second readings are finished.
- Disagreements are discussed afterwards; the agreed answers go into `audit_stage2_consensus.csv` (item number, `q1_announced`, `q2_planned`). If you cannot agree, the supervisor decides.
- The sheets contain report text: keep them on your own computer in the audit folder. Do not copy them to cloud storage, email, chat tools or any AI tool, and do not print them. The only file that leaves your computer is the answers file written by `tools/audit_stage2.py export` (task, item number, q1, q2: no text and no comment).
- No time limit. Take breaks; long sessions make answers less reliable.
