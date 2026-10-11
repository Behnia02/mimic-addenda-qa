# EDA change log after the hand-over (2026-10-01 → 2026-10-11)

**Status:** binding until the affected documents are revised. **Supersedes** `eda-sync-2026-10-10.md` (absorbed here).
**Why this document exists:** the hand-over documents were exported on 2026-10-01. Afterwards the team reviewed the EDA notebook (`03_eda_Combination.ipynb`) and changed several interpretations and recommendations. Data preparation had already started on the basis of the old documents, so the old documents are **not silently rewritten**: this log lists every changed statement, where it stands, what it says now, why, and what it means for work already done.
**Precedence:** where this log and another document disagree, **this log wins**. `eda-findings.md` in the project is already synced (2026-10-10); the downloaded export copy of `eda_findings.md` from 2026-10-01 is outdated.
**Numbers:** almost all numbers are unchanged. What changed is mainly the **strength of interpretation** and the **status of recommendations** — plus three corrections (header check, small-cell suppression, regression fit).

---

## 1. The six changes in short

| # | topic | before (hand-over, 2026-10-01) | now (notebook, team review) |
|---|---|---|---|
| K1 | **Outcome (C7)** | c1 primary outcome; c3 recommended after the audit; `has_addendum` sensitivity only | **`has_addendum` is the reference outcome**; c1 and c3 are **exploratory variants** until the report–addendum audit (two independent annotators) and a team decision |
| K2 | **Cleaning rule (C1)** | R2 primary (also cut attending-review blocks), R1 sensitivity | **R1 provisional** (used in all EDA analyses, Chapters 6–9), **R2 alternative to test**, neither validated; final choice in data preparation, then affected analyses are recomputed |
| K3 | **Classifications** | type A, "planned" markers, addendum-only reports treated as established categories | **candidate classifications produced by fixed rules**; a pathology correlation is not shown to be QA-irrelevant; a marker in the RR does not confirm the reason for the later addendum |
| K4 | **Section header check (C3)** | "100 % clean context — wrapping-robust, validated" | **calculation corrected** (old code classified every occurrence as clean): main labels ≥ 99.7 %, TECHNIQUE 99.67 %, DLP 90.2 % → indirect support only, **error rate not measured** |
| K5 | **Features** | "final feature set", tasks F1–F6; planned-marker flags listed as features | "**proposed features to test**" (significance is not a selection criterion), tasks **F1–F7** (F7 = previous-report history, strictly preceding reports, optional); planned-marker flags **not automatically predictors** (they define c3 by construction) |
| K6 | **Multivariable model (9.2/9.3)** | IRLS fit; age ≥ 80 Holm-significant (0.048) | L-BFGS fit with convergence check; ORs practically unchanged; **age ≥ 80 no longer below 0.05 after Holm (0.055)**; > 25 previous reports still below (0.044) |

Additional corrections and additions in the notebook (no document conflict, for information):
- **Privacy fix (5.3b/5.3d):** unplanned rates are now suppressed on their own positive / negative counts (previously on `has_addendum` counts — the "other" unplanned rate 5.9 % rested on < 10 positives); cross-tables old × new mention type are local-only (masking alone was recoverable from margins).
- **Manual marker inspection (after 5.3d):** 27 reports, single reviewer, targeted sample → 12 separate amendment blocks, 15 future / reference / other / uncertain. R1 also cuts **header-form announcements** ("Addendum:" announcing a later update) → the 395 plain-header reports are an **upper bound** for genuine amendment blocks.
- **Age check (3.1):** the 46 reports with age < 18 belong to 28 patients, all aged 17, reproduced from `patients` → year-based approximation, not a paediatric cohort.
- **Local text previews** are behind flags that default to off (`ENABLE_LOCAL_TEXT_PREVIEWS`, `ENABLE_LOCAL_SMALL_CELL_DIAGNOSTICS`).

---

## 2. Impact on data preparation (read this first if you are already implementing)

| if you have already … | then … |
|---|---|
| implemented C1 as **R2 only** | keep it, but make the attending-review cut a **switch** (`cut_attending: bool`) so that R1 and R2 can both be produced and compared; also flag other "attending review" forms (`attending_review_mention`) — the forms still need inspection |
| set the cleaned text as the single `text_clean` | produce **both variants** (`text_clean_r1`, `text_clean_r2`) or a parameterised function; the EDA numbers (Chapters 6–9) refer to R1 |
| implemented the plain-header cut exactly as in the C1 record | add a check for **header-form announcements** (header followed by future / conditional wording) before cutting; until decided, count how many of the cuts are affected and report it |
| set the column role `outcome` = `has_unplanned_addendum` | change to **`outcome` = `has_addendum`**; `addendum_pathology_correlation`, `has_unplanned_addendum` (c1) and the c3 column are **additional / exploratory** columns |
| added planned-marker flags as model features | keep them as **descriptive / outcome-definition columns**; use as predictors only after an explicit decision and never as evidence of predictive discovery under c3 |
| built F1–F6 | add **F7** (optional): previous-report count from strictly preceding reports only |
| implemented C3 header detection as "validated" | keep the rule, but add a **small validation step** (sample of detected / not detected headers, error rate) before relying on section-based inputs |
| used the expected acceptance numbers of the C1 record | R1 on train: **407** changed reports, 14 addendum-only; R2: **556** / 14 — both must be reproducible |
| started modelling baselines | evaluate under **`has_addendum` (reference)** and report c1 / c3 alongside; the c3 heuristic reference (lift ≈ 4.6 at 3 %) is exploratory |

Unchanged and safe to implement as specified: C2 (keep + flag short reports), Unicode whitespace normalisation, exclusion flag `addendum_only_report`, F1–F4 and F6 definitions, build change requests BCR-1, BCR-2, BCR-4 … BCR-9, ground rules (decide on train, implement once, apply to all splits, freeze before test).

---

## 3. Statement-level changes per document

IDs: `<document>-<n>`. "Location" refers to the section of the document as exported on 2026-10-01 (identical in the project).

### 3.1 `decision-record-C1-inline-addenda.md`

| ID | location | previous statement | now | reason / notebook source | impact |
|---|---|---|---|---|---|
| C1-1 | header (Status) | "revised 2026-10-01 after EDA 7.3b–7.3d: **R2 is now the primary rule**" | R1 provisional, R2 alternative to test; neither validated | K2; notebook 5.4, 5.6, 10.3 | see §2 (switch R1 / R2) |
| C1-2 | §2.6 | "Given the asymmetric risk … **R2 becomes the primary rule** and R1 the sensitivity analysis" | the O/E ≈ 19 is a **timing concern**; association size does not reveal timing; R2 is tested, not adopted | notebook 5.3d, 7.3b findings, 10.1(c) | — |
| C1-3 | §2.2 table, attending-review row | "originally treated as report-time information; revised: treated as possible leakage (R2)" | **timing not observed**; kept under R1 (provisional) | notebook 5.3d | — |
| C1-4 | §2.2 table, plain-header row | 395 reports = "supplement written into the report … leakage + label noise" | **upper bound**: includes header-form announcements; "possible leakage and label noise" | manual inspection (27 reports), 5.5 findings | count affected cuts (§2) |
| C1-5 | §2.4 | cut points "correct" (395 / 395) | checks the **implementation**, not the validity of every cut | notebook 5.5 findings | — |
| C1-6 | §3 table | "(e) R2 (recommended)" | no rule recommended yet; R1 = provisional analysis rule, R2 = alternative | K2 | — |
| C1-7 | §4 heading line | "**Rule R2 (option e)** — revised; originally option (d) / R1" | "Provisional: R1; alternative R2; decision in data preparation" | K2 | — |
| C1-8 | §6 acceptance checks | primary numbers given for R2 (556), R1 in brackets | report **both**: R1 407 / R2 556 changed, 14 addendum-only each | K2 | — |
| C1-9 | §8 sensitivity 1 | "R1: keep attending-review blocks" as sensitivity | R1 vs R2 is a **comparison**, not primary vs sensitivity | K2 | — |
| C1-10 | §10 open question 1 | "Approve R2 as the primary text rule (R1 as sensitivity analysis)?" | "Validate R1 against R2 (incl. other attending-review forms and header-form announcements) and choose the rule" | K2; notebook 10.4 | — |
| C1-11 | new | — | add: manual marker inspection (27 reports: 12 amendment blocks, 15 future / reference / other / uncertain); marker occurrence and position alone do not establish an issued amendment; alternative headings need contextual checks | notebook cell after 5.3d | — |

### 3.2 `decision-record-C7-outcome-definition.md`

| ID | location | previous statement | now | reason / source | impact |
|---|---|---|---|---|---|
| C7-1 | §5 | "**Option (c1) as primary outcome** … Recommended extension: (c3) … to be adopted into the primary outcome if the audit confirms" | **`has_addendum` remains the reference outcome**; c1 and c3 are exploratory variants; a change of scope requires the audit (two independent annotators) and a team decision | K1; notebook 9.4, 10.3, 10.4 | column roles (§2) |
| C7-2 | §5.1 | "**Primary outcome** `has_unplanned_addendum` = …" | rename to "exploratory variant c1"; definition unchanged | K1 | — |
| C7-3 | §6 column roles | "`outcome` = `has_unplanned_addendum` (or the (c3) outcome after approval); `outcome_sensitivity` = `has_addendum` …" | `outcome` = **`has_addendum`**; c1 / c3 = exploratory outcome columns | K1 | see §2 |
| C7-4 | §1, §2.7 | announced addenda "are **planned by definition**, whatever their content" | candidate classification; a marker in the RR does not confirm the reason for the later addendum | K3; notebook intro (terminology) | — |
| C7-5 | §2.8 | "→ **planned comparison addendum (type B)**" | "**consistent with** a planned comparison addendum; content of the later addendum not verified" | K3 | — |
| C7-6 | §2.9 | BI-RADS 0 / prior-film retrieval "→ planned" | "consistent with planned comparison addenda" | K3 | — |
| C7-7 | §3 point 1–2 | type-A and announced addenda "are written regardless of report quality" | not shown; whether pathology correlations are QA-relevant is a question for the audit | K3 | — |
| C7-8 | §10 sensitivity 1 | "Original outcome `has_addendum` (size of the definition effect)" | `has_addendum` is the **reference**; c1 / c3 are reported alongside to show the definition effect | K1 | — |
| C7-9 | §11 fairness / §12 open questions 1 and 6 | subgroup results "for the primary outcome"; "Approve (c1) as primary"; "Adopt (c3) into the primary outcome …" | fairness under `has_addendum` with c1 / c3 alongside; open question: "change scope to c1 or c3 after the audit?" | K1; notebook 8.4 | — |

### 3.3 `decision-record-C3-section-extraction.md`

| ID | location | previous statement | now | reason / source | impact |
|---|---|---|---|---|---|
| C3-1 | §2 "Wrapping-robust" | "all frequent labels occur in a clean context" | corrected: main labels ≥ 99.7 % (TECHNIQUE 99.67 %), lowest among top 40 DLP 90.2 % → **indirect support**, error rate not measured | K4; notebook 6.4 findings | add validation step (§2) |
| C3-2 | §3 table option (b) | "wrapping-robust; **validated on train**" | "indirect support; not validated" | K4 | — |
| C3-3 | §2 outcome relation | "missing IMPRESSION is **not** a quality signal (O/E 1.01)" | "shows little association beyond template / exam type; not proof that it is never a quality issue" | notebook 6.4b / synced findings | — |
| C3-4 | §2 / §4 | (not mentioned) | detecting a NOTIFICATION (or any) section does not establish whether its content existed at signing; section presence cannot confirm or exclude temporal leakage | notebook 6.4 findings | — |

### 3.4 `decision-record-C2-short-reports.md`

| ID | location | previous statement | now | impact |
|---|---|---|---|---|
| C2-1 | header (Data basis) | "the proposed rule R2 additionally removes attending-review blocks" | "the alternative rule R2 …" (R2 not proposed as primary) | none — C2 decision unchanged |

### 3.5 `analysis-specification.md` (v0.3 proposed)

| ID | location | previous statement | now | impact |
|---|---|---|---|---|
| SPEC-1 | §2 | "**Primary outcome:** c1, or c3 if adopted after the manual audit" | primary / reference = **`has_addendum`**; c1 / c3 exploratory | column roles |
| SPEC-2 | §4 | "**C1 rule R2:** … R1 (keep attending-review blocks) as sensitivity analysis" | R1 provisional, R2 to test (K2) | §2 |
| SPEC-3 | §3 table | structure / language features incl. "planned-marker flags (feature tasks F1–F5)" | candidates to test (F1–F7); planned-marker flags descriptive / outcome-definition, not automatic predictors (K5) | — |
| SPEC-4 | §8 baselines | "B1 exam-name queue (EDA 7.4: c3 lift ≈ 4.6 at 3 %)" | B1 learned on training data; within-train c3 value is exploratory, to be checked under the reference outcome | — |
| SPEC-5 | §10 | race groups "white / black / merged Asian–Hispanic–other / unknown"; "results under `has_addendum` only to illustrate the workflow-driven sex difference" | merging = **option to discuss**; fairness under **`has_addendum` (reference)** with c1 / c3 alongside | — |
| SPEC-6 | change log 2026-10-01 | "outcome definitions c1 / c3 (C7); text cleaning rule R2" | add entry 2026-10-11: reference outcome `has_addendum`; R1 provisional / R2 to test; F1–F7; this change log | — |

### 3.6 `data-preparation-handover.md`

| ID | location | previous statement | now | impact |
|---|---|---|---|---|
| HO-1 | §2 task table, C1 | "rule **R2** … R1 (keep attending-review blocks) as sensitivity analysis" | validate R1 vs R2 (incl. other attending-review forms, header-form announcements), choose, then recompute affected analyses | §2 |
| HO-2 | §2 task table, C7 | c1 / c3 as candidate outcome definitions for the primary outcome | reference `has_addendum`; c1 / c3 exploratory columns | §2 |
| HO-3 | §2b | feature tasks F1–F6 | **F1–F7** (F7 previous-report history, strictly preceding reports, optional); F5 with separate descriptive / outcome-definition / predictor roles; F2 with documented detection limitations | §2 |
| HO-4 | §2b footnote | counts "with the provisional C1 rule R1; small deviations under R2 are expected" | unchanged and still correct — keep | — |

### 3.7 `data-quality-log.md`

| ID | entry | previous handling / wording | now |
|---|---|---|---|
| LOG-1 | A5, G19, G26 | "C1 rule R2 primary, R1 sensitivity" / "revised: R2 primary" | R1 provisional, R2 to test; G19 plain-header count = upper bound (header-form announcements) |
| LOG-2 | G14, G20, G24, G25 | "primary outcome c1 / c3", "planned markers", "= marker of planned comparison addenda" | exploratory variants, reference `has_addendum`; "consistent with planned …" |
| LOG-3 | G16 | "first-report effect is explained by the missing comparison" | "marginal gradient largely overlaps with comparison content; adjusted OR 1.03 (0.96–1.10)" |
| LOG-4 | B2 / B3 / G23 | header rule "wrapping-robust" | indirect support from the corrected context check (≥ 99.7 % main labels); error rate not measured |
| LOG-5 | new | — | G27 (info): small-cell suppression corrected in EDA 5.3b/5.3d (unplanned rates on own counts; cross-tables local-only) |

### 3.8 `data-quality-outline.md`

| ID | location | previous statement | now |
|---|---|---|---|
| OUT-1 | §1 C7 | "c1 (exclude type A) primary; **c3** after audit confirmation" | reference `has_addendum`; c1 / c3 exploratory pending audit |
| OUT-2 | §1 C1 | "rule **R2** …" | R1 provisional, R2 to test |
| OUT-3 | §1 C7 description | "about 21 % of addenda **are** planned pathology correlations" | "about 21 % are flagged as candidate pathology correlations" |
| OUT-4 | §2 step 3 | F1–F6 | F1–F7 |

### 3.9 `build-change-requests.md`

| ID | location | previous statement | now |
|---|---|---|---|
| BCR-a | BCR-3 | outcome columns "after the team decision" | unchanged; column role `outcome` = `has_addendum`, new columns exploratory |
| BCR-b | BCR-5 | "first report adj. OR 1.03 (n.s.)" | unchanged numbers; wording "overlaps with comparison content", F7 strictly preceding reports |

### 3.10 `data-preparation-kickoff.md` (pasted into new Claude chats)

| ID | location | previous statement | now |
|---|---|---|---|
| KO-1 | §3 reading table | "`decision_record_C1…` — text cleaning rule (**R2**)"; "feature tasks F1–F6" | R1 provisional / R2 to test; F1–F7; **read this change log first** |
| KO-2 | §4 decisions table | "C7 primary outcome (c1 or c3)"; "C1 rule R2 (R1 as sensitivity)" | "C7: change of scope from `has_addendum` to c1 / c3?"; "C1: R1 vs R2" |
| KO-3 | §8 first task | "Start with C1 (rule **R2**) … 556 reports changed under R2" | implement C1 with an R1 / R2 switch; verify R1 = 407 and R2 = 556 changed, 14 addendum-only each |

### 3.11 `eda-findings.md` and README

| ID | document | status |
|---|---|---|
| FIN-1 | `eda-findings.md` (project) | already synced 2026-10-10 — current |
| FIN-2 | `eda_findings.md` (downloaded export 2026-10-01) | outdated → replace with the project version |
| RD-1 | `00_README_how_to_review.md` | step 4 says "§2.6 why R2 replaced R1" → read C1 together with entries C1-1 … C1-11; add this change log as step 0 |

---

## 4. Notebook leftovers (small fixes for `03_eda_Combination.ipynb`)

| cell | currently | suggested |
|---|---|---|
| Findings 5.3b | announced addenda would move "out of the **primary outcome**" | "out of the exploratory c3 variant" |
| 10.3, row C3 | "input in 6.7 / 9.4 (**record to be written**)" | "`decision_record_C3_section_extraction.md` (proposed)" |
| 5.6 findings, 5.7, 10.3 | file names `decision-record-C1-…` (hyphens) | use one spelling across repo and notebook (export files use underscores: `decision_record_C1_…`) |
| 5.7 | ",," | "," |

## 5. Thesis draft

`Thesis_Draft_Data_Build_EDA.docx` (2026-10-10) is based on the synced state. Eight wording corrections were made as tracked changes (2026-10-11, author "Claude"): type A as rule-based candidate (§6.4), "may learn … without necessarily helping QA", key takeaway 6.4, Table 18 "consistent with a planned comparison addendum", Table 5 "possibly written after signing", case-control caveat (§6.11), Holm results for > 25 previous reports and age ≥ 80 (§6.11), recommendation O/E likely slightly inflated (§6.9).

## 6. Banners added to the affected documents

Each affected document got one line at the top (content otherwise unchanged):

> ⚠ **Partly superseded (2026-10-11)** — see `eda-change-log-post-handover.md`, entries <IDs>. Where they disagree, the change log wins.

When the team has decided C1 and C7, the entries are folded into the documents in one revision and the banners are removed.
