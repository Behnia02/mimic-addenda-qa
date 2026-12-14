# Documents: what says what, and which one wins

All documents contain aggregates only: no report text, no identifiers.

## Which one wins

1. `00_eda_change_log_post_handover.md` is binding until the documents it affects are revised. Where it disagrees with another document, it wins.
2. `analysis_specification.md` holds the frozen analysis decisions. Its change log (last section) dates every change to it.
3. `decision_records/decision_log.md` is the one list of the decisions taken, with status and the document in which each takes effect. The decision records hold the reasoning.
4. Everything else describes how something is done or what was found.

## The documents

| Document | What it is |
|---|---|
| `00_eda_change_log_post_handover.md` | Changes of interpretation and status after the EDA hand-over (2026-10-01 to 2026-10-11). Binding. |
| `analysis_specification.md` | Frozen analysis decisions: data, outcomes, features, split, evaluation, sensitivity analyses, open items, change log. |
| `data_preparation_handover.md` | Ground rules for every cleaning step (decide on train, apply to all) and the feature tasks F1 to F7. |
| `data_dictionary.md` | Every column of the dataset and of the feature files: type, role, meaning. Checked by `tests/test_column_roles.py`. |
| `decision_records/decision_log.md` | All decisions taken, with status. Open points at the end. |
| `decision_records/decision_record_C1_inline_addenda.md` | Cleaning of addendum content inside the original report (R1 main rule, R2 sensitivity). |
| `decision_records/decision_record_C2_short_reports.md` | Short reports: keep and flag. |
| `decision_records/decision_record_C3_section_extraction.md` | Section extraction and its manual validation. |
| `decision_records/decision_record_C7_outcome_definition.md` | Outcome definition, the type-A rule, and the design of the manual audit, both stages (section 8.1). |
| `modelling_protocol.md` | Modelling rules fixed before each run (folds, metrics, model settings, sensitivity analyses, leak check), with a dated change log. |
| `audit_reading_guideline_v1.0.md` | Frozen reading guideline of audit stage 1 (made-up examples only); its hash is in `results/audit_seal.json`. Never edited. |
| `text_cleaning_rules.md` | The cleaning rules as implemented, with invented examples. |
| `modality_mapping_rules.md` | How exam names are mapped to modality groups. |
| `data_quality/data_quality_log.md` | Findings on data quality, section by section. |
| `data_quality/data_quality_outline.md` | One-page overview of the findings and what to do about each (state at the end of the EDA). |
| `data_quality/build_change_requests.md` | Changes to the build script (BCR-1 to BCR-10) and their closing checks. |
| `eda/eda_findings.md` | The EDA, chapter by chapter. |
| `eda/00_README_how_to_review.md` | Reading order for the EDA documents (historical: hand-over meeting of 2026-10-01). |

## Names that appear in older documents

- The change log and the first versions of the records use hyphens (`analysis-specification.md`, `eda-change-log-post-handover.md`, `decision-record-C7-outcome-definition.md`, ...). They are the files with underscores listed above. `eda-sync-2026-10-10.md` was absorbed into the change log.
- `03_eda.ipynb` is the EDA notebook. The reviewed version is `notebooks/exploration/03_eda_Combination.ipynb` (change log, header).
- `data_understanding_findings.md` is `data_quality/data_quality_log.md`.

## Is my local data current?

Run `python tools/check_local_data.py` from the repository root. It reads only version columns, row counts and file dates of your local files, compares them with the code and the committed summaries, and prints the scripts to re-run, in order. Details: `README.md`, section "Rebuild and check your local data".

## The manual audit, stage 1: the type-A rule

Design and targets: decision record C7, section 8.1. Before the guideline is frozen, a pilot reading of 20 items outside the sample: `tools/audit_pilot.py` (sheet, export, compare). Tools, in this order: `tools/audit_frame_counts.py` (frame count and checks; finds the census), `tools/audit_draw_sample.py --dry-run`, then the draw (draw version 2, seal), and after the reading `tools/audit_stage1_analysis.py` (checks guideline, seal and weights; estimates, intervals and targets). If two readers share the first reading, `tools/audit_split_readers.py` writes the sheet of each reader, takes the labels out of a filled sheet (no text) and merges the labels of both for the analysis. `tools/audit_weight_check.py` checks the weights of the draw by simulation (aggregates only). The reading sheets, the consensus file and the labels stay in the local audit folder and are never committed. Committed are the frozen reading guideline (made-up examples only) as `docs/audit_reading_guideline_v1.0.md`, `results/audit_seal.json` (hashes, seed, sizes; the guideline hash in it is the hash of that file) and `results/audit_stage1_summary.json` (aggregates, counts of 1 to 9 hidden). Sheets are read from CSV UTF-8 files: empty rows are ignored, and a workbook saved under the name of a CSV is refused with a message.

## The manual audit, stage 2: the planned markers (c3)

Design and use of the result: decision record C7, section 8.1 ("Stage 2"). Four strata of training reports (80 announced, 40 mentioning an addendum without the announcement flag, 30 with comparison pending and c1, 30 with BI-RADS 0 or prior-film retrieval and c1), two questions per report (`q1_announced` from the report alone, `q2_planned` with the addendum). Tools, in this order: `tools/audit_stage2.py counts` (frame and checks), `tools/audit_stage2_pilot.py` (pilot of 20 reports outside the sample: sheet in two parts, export, compare), freeze and commit the guideline as `docs/audit_stage2_guideline_v1.0.md`, `tools/audit_stage2.py draw` (seal `results/audit_stage2_seal.json`, committed before any report is read), `sheets --part q1` and `sheets --part q2` (primary reader P, second readers A and B; q1 is answered without the addendum, part 2 only when every q1 answer is saved), `export` (answers only, no text), `analyse` (`results/audit_stage2_summary.json`, counts of 1 to 9 hidden). Functions in `src/addenda/audit_markers.py`. Sheets, answers and the consensus file `audit_stage2_consensus.csv` stay in the local folder `<processed>/audit_stage2/`.
