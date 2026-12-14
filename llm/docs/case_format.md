# D2 — Case format (data contract)

Version `0.2` (base format: synthetic seed, MIMIC case builder) and `0.3` (base format plus the fields of the local LLM step, written by `scripts/23_llm_enrich.py`). Both are valid. Screens 1, 2 and 4 do not use the 0.3 fields.

One **case** = one report under review. Every screen reads and writes cases in this format, and every change of status goes through `core/workflow.py` (states and transitions as in C1, sections C and D). Screens never set `status` themselves.

## Files

| File | What it is | In git |
|---|---|---|
| `llm/examples/demo_cases.json` | Seed: synthetic cases (a list of cases) | Yes. Never written by the app |
| `llm/.demo_state/cases.json` | Working copy the app reads and writes. Created from the seed on first use; `reset_from_seed()` starts again, with all seed dates moved by whole days so the latest exam or recorded event was yesterday (the seed file keeps its dates) | **No.** Add `llm/.demo_state/` to `.gitignore` |
| `core/cases.py` | `load_cases`, `get_case`, `save_case`, `reset_from_seed`, `blind_view`, `reveal_view`, `validate_case` | Yes |
| `core/workflow.py` | Transitions + dashboard counts | Yes |

The state folder can be moved with the environment variable `DEMO_STATE_DIR` (for MIMIC mode: a folder under `<processed>/demo/`, outside the repo).

## Fields of a case

| Field | Type | Values / meaning | Written by |
|---|---|---|---|
| `schema_version` | str | `"0.2"` (0.2: checklist `item` and `flag`, `clinical_check`, B1) | seed |
| `case_id` | str | e.g. `"DEMO-001"` | seed |
| `data_mode` | str | `synthetic` · `public` · `mimic` | seed |
| `exam_type` | str | exam name | seed |
| `exam_date` | str | ISO date | seed |
| `report_text` | str | full report text | seed |
| `selection` | object | `source` (`queue` · `random`), `rank_position` (int or null), `score` (float or null). **Hidden from the reviewer** | seed (later D3) |
| `status` | str | `pending` · `assigned` · `in_review` · `revealed` · `done` · `forwarded` · `closed` | workflow only |
| `assigned_reviewer` | str or null | null exactly when `pending` | screen 1 |
| `rule_flags` | list of str | e.g. `laterality_mismatch`, `comparison_pending`, `prior_retrieval`, `birads_0`, `recommendation`, `hedging`, `clinical_correlation` | seed (later D6) |
| `checklist` | list of items | see below; content defined in B1 | seed (later D6/D10) |
| `u1` | null | placeholder; content and screen decided in B9 (C1, F1) | – |
| `blind_verdict` | object or null | see below; set from `revealed` on, then locked | screen 2 |
| `findings` | list of findings | see below; empty until submission | screen 3 |
| `final_outcome` | str or null | `no_issue` · `findings` | screen 3 |
| `outcome_changed` | bool or null | final outcome differs from the blind verdict (C1, F2: rule from B3; for now stated by the reviewer) | screen 3 |
| `change_reason` | object or null | `prompted_by` (`checklist` · `u1` · `own_reconsideration` · `other`), `text`. Required when `outcome_changed` is true | screen 3 |
| `clinical_check` | object or null | Fixed question after the checklist (B1, section 4): `answer` (`checked` · `comment`), `comment` (required for `comment`), `at`. Required before submitting; set from `done` on | screen 3 |
| `timestamps` | object | `assigned_at`, `opened_at`, `blind_saved_at`, `submitted_at`, `closed_at` (ISO, UTC) | workflow |
| `history` | list | one line per transition: `at`, `action`, `by`, `from`, `to`; assignments also `reviewer` (optional, missing in older lines) | workflow |

### `checklist` item

| Field | Type | Values |
|---|---|---|
| `item_id` | str | e.g. `CL-LAT`; unique within the case (one per point) |
| `item` | str | one of the seven B1 items: `left_right` · `dictation` · `impression_findings` · `hedging` · `comparison` · `recommendation` · `communication`. Points of the same item are shown in one card |
| `question` | str | phrased as a question, no diagnosis (B1) |
| `quote` | str or null | passage of `report_text`; **must appear verbatim** in the report (checked by `validate_case`). LLM output goes through `verified_checklist(points, report_text)` first, which drops points whose quote is not found (B1 5.5) |
| `source` | str | `rule` · `flag` · `llm` (shown as "Rule", "Flag: [name]", "LLM", B1 5.4) |
| `flag` | str or null | name of the rule flag, set exactly when `source` is `flag` (e.g. `prior_retrieval`) |
| `reaction` | str or null | `confirm` · `dismiss` · `comment` (every item needs one before submitting) |
| `comment` | str or null | required when the reaction is `comment` |

### `blind_verdict`

| Field | Type | Values |
|---|---|---|
| `option` | str | `no_concern` · `minor_discrepancy` · `possibly_significant` · `information_missing` (B3) |
| `what_where` | str or null | required unless `no_concern` |
| `notes` | str or null | the reviewer's own notes (optional, B3 section 5). Missing counts as null |
| `saved_at` | str | ISO time |

### `findings` item

| Field | Type | Values |
|---|---|---|
| `finding_id` | str | set at submission: `<case_id>-F1`, `-F2`, … |
| `what_where` | str | required |
| `lane` | str | `report_discrepancy` · `pending_images` · `clinical_history_missing` · `follow_up` · `communication` · `planned_correlation` (B2) |
| `significance` | str or null | `minor` · `possibly_significant`; required for `report_discrepancy`, null otherwise |
| `urgent`, `learning_case` | bool | optional flags (B3) |
| `message_to_owner` | str or null | |
| `owner_status` | str | `open` · `resolved` |
| `owner_decision` | str or null | e.g. "addendum written", "not needed" |
| `resolved_at` | str or null | ISO time |
| `contact` | object or null | Urgent findings only (B3, section 4): `method` (`phone` · `in_person` · `message`), `at` (ISO), `by`. Set on screen 4 with `document_urgent_contact`; an urgent finding cannot be resolved before it. Missing counts as null |
| `owner_review` | object or null | What the original reader did on screen 4 (B4 section 7, B5 section 6), set when the finding is resolved there; see below. Missing counts as null |

### `owner_review` (screen 4, B4 and B5)

Built with `owner_review(...)` and passed to `resolve_finding(..., review=...)`. Only on a resolved finding.

| Field | Type | Values |
|---|---|---|
| `addendum_needed` | bool | step 1 (B4) |
| `no_reason` | str or null | when `addendum_needed` is false: `correct_as_signed` · `disagree` · `already_addressed` · `other` |
| `no_reason_text` | str or null | required for `other` |
| `catalogue` | object or null | when `addendum_needed` is true: `main_reason` and `second_reason` (one of the 15 B4 categories, `ADDENDUM_CATEGORIES`), `own_label` (required for "Other"), `available_at_signing` (bool or null when hidden), `available_source` (`reader` · `reader_no_system_in_demo` · null), `announced` (bool), `passage` (str or null), `changes_management` (`yes` · `no` · `unsure` · null) |
| `suggestions` | object | what the app suggested and whether the reader applied it: `announced` {`suggested`, `applied`}, `passage` {`suggested` (list of quotes), `applied`} |
| `draft` | object or null | B5 record, never the addendum text: `template`, `template_version`, `used`, `share_kept` (all null while no templates exist) |
| `route` | str or null | `queue` · `random`, added by `resolve_finding` from `selection.source` (B4 field "Route", for B7). Screen 4 never sees it |

## Format 0.3: fields of the LLM step

A 0.3 case has all five fields below; a 0.2 case has none of them. The LLM step never changes a 0.2 file: it reads it (the synthetic seed or `<processed>/demo/mimic_cases.json`) and writes the enriched cases to a new file next to it. The app reads that file through `DEMO_SEED_FILE`.

| Field | Type | Values / meaning |
|---|---|---|
| `text_source` | str | the text the LLM read: `synthetic` (synthetic mode), `public_original` (public mode), `text_clean_R1` (mimic mode: the cleaned text, never the raw text, which can contain inline addenda) |
| `checklist_status` | object | one entry per checklist item, see below |
| `checklist_dropped` | list | points the LLM returned that failed a check (quote not found, wrong section, too short), each with `item` and `reason`. **Hidden from the reviewer**; counted for the guardrail figures |
| `report_data` | object | Report data panel (B6), see below |
| `llm_run` | object | run record: `run_id`, `model`, `digest`, `at`, `prompt_versions`, `purpose` (`demo` or `analysis`; more keys allowed). **Hidden from the reviewer** |

In mimic mode a 0.3 case also needs `selection.note_id` (set by the case builder, hidden with `selection`). `u1` in a 0.3 case is null or an object with at least `text` and `wording` (see below).

Optional fields of a `checklist` point in a 0.3 case:

| Field | Type | Values |
|---|---|---|
| `span` | [int, int] | exact position of `quote` in `report_text`; `report_text[start:end] == quote` |
| `wording` | str | `template` (B1 question template), `llm` (worded by the LLM and checked) or `template_fallback` (LLM wording failed a check) |
| `occurrences` | int | how often the quote occurs (all are highlighted) |
| `slots` | object | short values the LLM returned for the template, e.g. the dictation word |
| `triggers` | list of str | the rule that made the item fire, e.g. `S1`, `hedging`, `N5` |

### `checklist_status`

One entry for each of the seven items: `{"status": ..., "reason": ..., "triggers": [...]}`.

| `status` | Meaning | On screen 3 |
|---|---|---|
| `points` | at least one verified point; must match the points in `checklist` | the card |
| `no_concern` | the item was asked and nothing was found | "No concern identified" |
| `not_applicable` | no rule trigger, the item was not asked | listed with "No concern identified" (B1 5.9) |
| `error` | asked, but no valid answer (`reason` required, e.g. `transport`, `too_long`) | **"Check not available"**, never "No concern" |

### `report_data`

Keyed by variable: `{"value": ..., "source": ..., "quote": ..., "reviewer_action": ...}`. `source`: `llm` · `flag` · `rule` · `system` · `not_recorded` (then `value` is null). `quote`: null or a passage of `report_text`. `reviewer_action`: null, or `{"action": "correct" | "change", "value", "by", "at"}` from screen 3 (`value` is the reviewer's value for `change`, null for `correct`; the original `value` is kept). Only `llm` and `flag` values can have one; set with `check_report_data` or `confirm_all_report_data`.

| Variable | Values |
|---|---|
| `clinical_history` | `absent` · `brief` · `sufficient` |
| `comparison_status` | `done` · `none` · `pending` · `requested` · `not_stated` |
| `contrast_stated` | `with` · `without` · `not_stated` |
| `announced_addendum` | true / false |
| `side_mentions`, `earlier_exams` | integer |
| `time_block` | text |
| `reporting_radiologist`, `trainee_involved`, `workload`, `subspecialty`, `speech_recognition`, `contrast_given`, `outside_images_arrival` | `not_recorded` in MIMIC (the data a hospital would add, B6) |

## Functions the screens use

| Screen | Call | Change |
|---|---|---|
| 1 | `assign_case(case, reviewer)` | pending → assigned (also reassign before the blind verdict) |
| 1 | `unassign_case(case)` | assigned / in_review → pending (optional) |
| 2 | `open_case(case, reviewer)` | assigned → in_review |
| 2 | `save_blind_verdict(case, reviewer, option, what_where, notes=None)` | in_review → revealed |
| 3 | `react_to_checklist(case, reviewer, item_id, reaction, comment)` | stays revealed (screen 3 reacts per card: same reaction for every point of the item) |
| 3 | `answer_clinical_check(case, reviewer, answer, comment)` | stays revealed; required before `submit_review` |
| 3 | `check_report_data(case, reviewer, variable, action, value=None)`, `confirm_all_report_data(case, reviewer)` | stays revealed; optional "Correct" / "Change" / "All correct" in the Report data panel (B6) |
| 4 | `document_urgent_contact(case, finding_id, method, by)` | stays forwarded; required before resolving an urgent finding |
| 3 | `new_finding(...)` then `submit_review(case, reviewer, findings, outcome_changed, change_reason)` | revealed → done / forwarded |
| 1 (or 4) | `resolve_finding(case, finding_id, decision, by, review=None)` | forwarded → closed after the last finding (C1, F3); screen 4 passes `owner_review(...)` as `review` |
| 1 | `status_counts(cases)`, `lane_counts(cases)` | first dashboard figures: `in_queue`, `in_progress`, `reviews_completed` (incl. forwarded), `cases_resolved` (done + closed), `open_findings` |

Pattern in a screen:

```python
from core import cases as store, workflow as wf

case = store.get_case(case_id)
try:
    wf.save_blind_verdict(case, reviewer, option, what_where)
    store.save_case(case)
except wf.WorkflowError as e:
    st.error(str(e))
```

Screen 2 shows only `store.blind_view(case)`: case ID, exam, date, report text, status and the blind verdict. No selection, rule flags, checklist or U1 (B3).
Screen 3 shows `store.reveal_view(case)`: everything except `selection`, `ground_truth`, `checklist_dropped` and `llm_run`; it refuses a case without a saved blind verdict.
The full case is only used to call the workflow functions and to save.

## Rules

1. Only `core/workflow.py` changes `status`, `blind_verdict`, `findings` and `timestamps`.
2. `selection` never reaches screens 2–4 (workflow, section 4); rule flags, checklist and U1 never reach screen 2.
3. Seed cases are synthetic. No MIMIC text in `llm/examples/` or anywhere in git.
4. A change to this format raises `schema_version` and is agreed with the screen owners first.
5. `selection.score` and `rank_position` in synthetic cases are illustrative and must be labelled as simulated on screen 1.
6. The LLM never receives `selection`, `ground_truth` or `context`: only `report_text` and `exam_type` reach a prompt. LLM outputs that quote MIMIC reports are MIMIC data and stay in `<processed>/demo/`.
