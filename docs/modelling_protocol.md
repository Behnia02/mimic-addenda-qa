# Modelling protocol (v1.9)

**Status:** signed off by the team on 2026-12-04. Every later change is a new version with a line in the change log (§10) and an entry in `docs/decision_records/decision_log.md`.

**Builds on:** `docs/analysis_specification.md` (v0.4), modelling outline v0.3, C7 record §8.1 / §13, `docs/text_cleaning_rules.md` §12. For the decisions listed here this file governs; for everything else the specification governs.

**Data:** tags `data-v1.0` (model inputs) and `data-v1.1` (adds fairness groups). Model inputs are identical under both. Every run checks that `data-v1.1` is an ancestor of the code commit and that the version columns of the loaded files match §7.

## 1. Fixed before the first run

| # | item | decision |
|---|---|---|
| P1 | research question, hypothesis | as outline v0.3 §1: the best text model beats B1 on recall at 3 % capacity, patient-level paired-bootstrap 95 % CI of the difference . . *Read at 10 % capacity since 1.8w (§6v); 3 % is exploratory. See clarification 1.9i in §6v.* |
| P2 | reference outcome | `has_addendum`; c1 and c3 always alongside. Scope change only by C7 §13, before the test evaluation. *Decided 2026-10-27 after audit stage 2: scope unchanged (§6h)* |
| P3 | capacity (D4) | top share of **all** reports of the evaluation set at 3 / 5 / 10 %; per modality and per period as sensitivity. No normative sampling rate exists; 3 % matches the reported review rate of Harvey et al. 2016, 5 % the upper end of reported practice (grey literature), 10 % is our expanded-programme scenario. From 1.8t the selection is made at 10 % (§6t), because the queue then holds more positives and the comparison between candidates has lower variance; 3 % and 5 % stay as secondary results. The capacity curve (0–20 %) covers all other budgets. Sources: `claude/literature-review-notes.md`, claim L1 |
| P4 | selection metric (D3) | recall at 10 % primary, reference outcome (amended 1.8t; before that: recall at 3 %); recall at 3 % and 5 %, C1, C3 and AUPRC secondary; feature ablations use the spec §3.1 rule |
| P5 | top-k definition | reports sorted by score descending, ties broken by a seeded random key, never by row order. k = capacity × n, not rounded; the report at the boundary counts with its fractional share. The same definition is used for point estimates and bootstrap draws |
| P6 | folds | 5 folds grouped by `subject_id` on train only. Fold = SHA-256 of `"<salt>\|<subject_id>"`, first 8 bytes as unsigned integer, modulo 5; salt `mimic-radiology-addenda-cv-v1`. Written once to `processed/cv_folds.parquet` and verified on every run. A content hash of the assignment goes into every CV results JSON. *Why five folds:* k = 5 or 10 are the common choices; fewer folds train each model on less data, more folds cost more compute for little gain. With 1.6 million reports each held-out fold holds about 320,000 reports (about 3,500 reference and 2,500 c3 positives), enough for stable per-fold values, while 10 folds would halve the c3 positives per fold and double every B3 run (about 1 h per fold on the available laptops); with nested tuning the inner training set still covers three folds (60 % of the data). Uncertainty is estimated by the patient-level bootstrap (P11), not by the spread across folds, so more folds would add little. Claim register L23 |
| P7 | B1 | main-exam rate learned on the training folds only, smoothed towards the overall training rate with prior strength m = 20; unseen exams get the overall rate |
| P8 | imbalance | no class weights for B2 / B3 (B3's inverse-probability weights for the negative sample restore the natural distribution and are not class weights); class weights or negative subsampling allowed for later families, in training only. Evaluation always at natural prevalence. ENC / LLM: all positives + negatives 1:10 |
| P9 | seeds | global seed 20261021 for tie keys, subsampling and bootstrap; fold *f* uses seed + *f*. Recorded in every JSON |
| P10 | tuning | B0–B3 use fixed settings (§6), no tuning. Every later family gets a fixed number of configurations, set in its config before its first run; no extra trials after seeing validation; validation may be used in several logged rounds only under §6u |
| P11 | uncertainty | patient-level bootstrap, 1,000 resamples, percentile 95 % CI; model differences by paired bootstrap (same patient resample for all models) |
| P12 | text input for ENC (D6) | section input (IMPRESSION → FINDINGS → full text); truncated full text as S4 |
| P13 | missing values | checked and reported (aggregate counts) before modelling. Categorical: own level `missing`; exam lines missing or ≤ 0: `unknown`; numeric: median of the training folds; flags (F2, F4, F5) and the prior-report count must have no missing values (the run stops otherwise). Age capped at 91 |

## 2. Data use rules

- **Train, grouped CV:** tuning, feature ablations, all development comparisons.
- **Validation:** for the final choice between the four candidates (§6t) in logged rounds (§6u). Never to fit a model, a weight, a feature, a hyperparameter or a threshold.
- **Test:** once, locked pipeline, after the stage-2 summary, the outcome-scope decision (C7 §13) and BCR-3 condition 2. *All three are done (2026-10-27): stage-2 summary committed, scope unchanged (§6h), BCR-3 condition 2 accepted and closed.*. After 1.8u the test also needs validation to be closed (§6u).
- Debug runs on a subsample of train patients never write results files.

## 3. Model families and names

Data-preparation work items are called M1–M10 and features F1–F7; model families therefore use names, not numbers.

| ID | model | script |
|---|---|---|
| B0 | random queue | `11_baselines.py` |
| B1 | exam-name queue | `11_baselines.py` |
| B2 | logistic regression, structured features | `11_baselines.py` |
| B3 | TF-IDF + logistic regression (+ selected B2 features) | `11_baselines.py` |
| GBM | gradient boosting, structured + reduced text | `12_gbm.py` |
| ENC | fine-tuned clinical transformer encoder | `13_transformer.py` |
| LLM | local generative LLM (optional, see §4) | `13_transformer.py` |
| FUS | stacking of out-of-fold scores + metadata | `14_evaluate.py` |
| BM | marker-only queue: logistic regression on the four F5 flags (reference queue only, §6h) | `11_baselines.py` |

Stopping rules: a family enters validation only if its CV recall at 3 % is not lower than B1's in ≥ 4 of 5 folds. Tie between families (paired-bootstrap CI of the difference includes zero): the simpler family wins (B3 < GBM < ENC < LLM < FUS). FUS is kept only if it beats its best component under the same rule (train CV; met in §6r); on validation the sequential rule of §6t applies.

**Rationale for the entry rule (added 2026-10-24).** The rule is a consistency screen before a family may use the validation split, not a significance test. B1 is the reference because it is the simplest meaningful queue (exam type only); a family that cannot match it consistently does not justify a validation step. Requiring ≥ 4 of 5 folds prevents a family from passing on its pooled mean when one strong fold drives it. The threshold of 4 of 5 is our own choice, analogous to the feature-entry rule of the analysis specification (§6); if a family were truly equal to B1 it would pass by chance in about 19 % of cases (≥ 4 of 5 under independent coin flips; folds are not fully independent, so this is a rough guide only). Whether a difference is real is decided by the patient-level paired bootstrap (P11). Observed behaviour: B2 selected under c3 passes in 1 of 5 folds, consistent with its bootstrap interval including 0; all families that clearly beat B1 pass in 5 of 5. Claim register L24.

## 4. What counts as the "LLM" method (D1, open with the supervisor)

- **ENC (always run):** a pre-trained clinical transformer encoder, fine-tuned locally on the binary outcome.
- **LLM:** a generative LLM with open weights, run locally, used as (a) embedding extractor + logistic regression, or (b) zero- / few-shot risk prompt on a stratified subsample with all positives. Question asked of it: does a general LLM add anything over ENC?
- **Never:** a hosted model or external API with report text.
- If the supervisor accepts ENC as the LLM method, LLM stays optional; otherwise LLM variant (a) becomes mandatory, (b) optional, and ENC stays the main comparison.
- Checkpoints and versions are fixed in the configs before the first run.

## 5. Fairness on validation

Fairness on validation is a **guardrail**: it can remove a candidate, never promote one.

1. Selection runs on P4 (recall at 10 %, §6t) and gives the retained candidate.
2. The guard is computed for every candidate at 10 % capacity, for sex, age group (EDA groups: 17-29, 30-44, 45-59, 60-69, 70-79, 80+) and race (hybrid, incl. `not_recorded`). Language, insurance and marital status: descriptive only.
3. A group is checked only if it has ≥ 100 validation positives under the outcome in question.
4. A group is flagged for a candidate if, under both `has_addendum` and c1, its recall at 10 % is below 0.8 × the overall recall and the patient-level bootstrap 95 % CI of the gap (group − overall) lies entirely below 0. A candidate fails if any group is flagged.
5. If the retained candidate fails, the candidate with the highest recall at 10 % that passes and whose paired-bootstrap CI of the difference to the retained one includes 0 (not clearly worse) replaces it; if none passes, the retained candidate stays and the failure is reported as a finding. The guard is binding in every validation round. It is a selection safeguard, not a certification of fairness.
6. The final fairness analysis runs on test, once.

## 6. Baseline settings (B0–B3)

- **B2 inputs:** main exam (one-hot; exams with < 100 reports in the training folds merged into one level), exam lines (1 / 2 / ≥ 3 / unknown), age (cubic spline, 5 knots), time block (F6), relative log length (F1), number of core sections and weak structure (F2), comparison category (F3, *pending* merged into *none* because it is part of F5), language-family flags (F4). L2-regularised logistic regression, C = 1.0, lbfgs, max_iter 1,000; convergence warnings are counted and recorded.
- **Feature entry (spec §3.1):** fit the full set (F7 always, F5 under `has_addendum` and c1) and the full set without each group on the same folds with the same settings. A group stays if mean ΔAUPRC (with − without) > 0, ΔAUPRC > 0 in ≥ 4 of 5 folds, and precision at 3 / 5 / 10 % is not lower in ≥ 4 of 5 folds. F5 is tested under `has_addendum` and c1 and never used under c3; F7 is tested under all three outcomes. The selected B2 set per outcome is read from `results/ablation_b2.json`, never typed in.
- **B3:** R1 `text_clean`; word 1–2-grams and character 3–5-grams (`char_wb`), sublinear TF-IDF, min_df 5, at most 200,000 features each; plus the selected B2 features of the outcome (B2 transformers fitted on the full training folds); logistic regression (liblinear), C = 1.0. Because a vocabulary fitted on full training folds does not fit in memory, the vectorisers and the logistic regressions of each fold are fitted on **all reference positives plus a random 10 % of the reference negatives** of the training folds (seed + fold), with inverse-probability weights (negatives × 10), so that the weighted training sample represents the full training folds; c1 and c3 positives are subsets of the reference positives and are therefore all included. Every held-out report is scored. The choice follows the pre-specified comparison on a 10 % patient sample (notebook cell 5.0): hashed word n-grams failed the rule (recall at 3 % more than 1 point lower than the vocabulary word + character version under c1 and c3), and the loss came mainly from dropping the character n-grams, not from hashing. **Check of the sampling (pre-specified):** on the same 10 % patient sample and folds as cell 5.0, B3 is fitted once with all negatives and once with the 10 % sample (notebook section 8). The sampling is accepted if, under all three outcomes, recall at 3 % is at most 1 point lower and AUPRC at least 95 % of the all-negatives fit; otherwise the share of negatives is raised to the largest that fits in memory and B3 is rerun. **Result and follow-up (2026-10-23):** the check reproduced cell 5.0 exactly but failed the rule under c1 (−1.5 points) and c3 (−1.4 points). Its design confounds sampling with training size: on the 10 % patient sample, 10 % of negatives leaves only about 14,000 training reports, whereas the full run trains on about 141,000 (the size of the check's all-negatives fit), so it does not answer whether 10 % is enough at full scale. As the rule requires, the share of negatives is therefore examined at full scale with a **saturation check on fold 0** (notebook 8.2): 5 %, 10 % and 20 % of negatives, nested samples from the same random draw. Logic: if doubling the negatives (10 → 20 %) no longer changes the result measurably and relevantly, the learning curve has flattened and more negatives are not expected to help (indirect evidence, stated as such). **Decision rule (equivalence, fixed before 8.2 runs):** 10 % is kept if, under all three outcomes, the 95 % patient-level paired bootstrap interval (1,000 draws, as in P11) of the difference in recall at 3 % (20 % − 10 %, fold 0) lies entirely within ±1 point; AUPRC is reported, not used. The margin of 1 point is about a tenth of the smallest model gain reported in the bootstrap (B3 − B1 under c3: +9.7 points), so a sampling effect within it cannot change any model comparison; it was set after the chapter 7 results and before 8.2 (stated in the thesis). Otherwise B3 is rerun with the largest share of negatives that fits in memory (at least 20 %). **Fallback (2026-10-23, fixed before evaluating):** the 20 % fit on fold 0 did not finish within the agreed time limit (no completed regression after about 2.7 h; laptop RAM at 90–92 %, single-core liblinear), so a 20 % run for all five folds (estimated ≥ 15 h) is not feasible on the available hardware and the 20 % comparison is dropped. Instead the same equivalence rule is applied to **10 % vs 5 %** (both already computed on fold 0): 10 % is kept if, under all three outcomes, the 95 % patient-level paired bootstrap interval of the recall difference at 3 % (10 % − 5 %) lies within ±1 point. Logic: if doubling the negatives from 5 % to 10 % no longer changes the result, the learning curve has flattened and a further doubling is expected to change it even less (weaker, indirect evidence; stated as such). If the rule fails, a 15 % fit on fold 0 is run (overnight) and compared with 10 % under the same rule; 20 % is reported as computationally infeasible. **Result of the fallback (2026-10-23):** 10 % − 5 % in recall at 3 % on fold 0: reference +0.40 [−0.23; +0.93] (within ±1), c1 +0.48 [−0.18; +1.20], c3 +0.84 [0.00; +1.54] (not within ±1) → rule not met; the learning curve still rises slightly under c1 and c3. As fixed above, a **15 % fit on fold 0** is run (fresh kernel, nothing else running) and compared with 10 % under the same rule. Fixed now, before that run: (a) 15 − 10 % within ±1 under all outcomes → 10 % is kept; (b) not within ±1 → B3 is rerun with 15 % for all five folds; (c) the 15 % fit does not finish within 3 hours → 10 % is kept and reported as computationally limited. **Amendment v1.3c (2026-10-23, before any 15 % result):** the 15 % fit on fold 0 had not finished after 3 h (vectorising 10.9 min, then no completed regression). The time limit was a compute choice, not part of the evidence, so it is replaced by a stronger design: on a second laptop with more RAM, B3 is fitted with **10 % and 15 % on all five folds** (nested samples from the same draw, notebook `05b_baselines_B3_sampling_team.ipynb`, each fit checkpointed, may run over several nights), together with B1 and B2 selected. Rule: 10 % is kept if, under all three outcomes, the patient-level paired bootstrap 95 % interval (1,000 draws) of the pooled recall difference at 3 % (15 % − 10 %, all folds) lies within ±1 point; otherwise 15 % is adopted and the B3 results of that run replace the 10 % ones (`results/models/b3_sampling_10_vs_15.json`). Its 10 % fits must reproduce the committed B3 result (cross-check of data and settings). The fold-0 run on the first laptop is reported descriptively only. If the 15 % fits do not finish on the second laptop either, case (c) applies. **Result of the fold-0 run (2026-10-23, finished after 6.2 h, beyond the 3 h limit, memory at 90–99 %):** 15 % − 10 % in recall at 3 % on fold 0: reference −0.26 [−0.70; +0.29], c1 +0.22 [−0.32; +0.82], c3 +0.04 [−0.44; +0.72], all within ±1 point; AUPRC 0.3348 / 0.3369, 0.1172 / 0.1194, 0.0535 / 0.0546. Formally descriptive under v1.3c; it agrees with case (c) (10 % kept). Whether the all-folds run on the second laptop is still carried out is a team decision; if it is not, this is reported as a deviation from v1.3c with its reason. **Result of the all-folds run under v1.3c (second laptop, 2026-10-25, clean tree, same fold hash; `results/models/b3_sampling_10_vs_15.json`):** the 10 % fits reproduce the committed B3 result (recall at 3 % 43.62 / 29.38 / 24.06 %). 15 % − 10 %: reference +0.11 [−0.10; +0.35], c1 +0.22 [−0.06; +0.48], c3 +0.19 [−0.06; +0.46], all within ±1 point → **10 % kept (formal decision under v1.3c)**. **Additional exploratory run, 20 % vs 10 % on all folds** (same laptop, `b3_sampling_10_vs_20.json`, rule stated in the file before evaluation: retain 10 % if all CIs lie within ±1 point): reference +0.25 [+0.06; +0.52], c1 +0.26 [−0.04; +0.51], c3 +0.30 [−0.02; +0.60]; within ±1 point, so 10 % stays. This also answers the saturation check of v1.3 (20 % had been infeasible on the first laptop): the learning curve still rises slightly (about 0.1–0.3 points per doubling), so the reported B3 results are conservative by roughly a quarter of a point, far below every model comparison (smallest B3 − B1 gain +9.7 points). In all cases the report states that more negatives can only improve B3, so the B3 results are a conservative estimate and the B3 − B1 / B3 − B2 comparisons do not depend on the sampling share. **Thresholds of the earlier checks:** the rules of cell 5.0 and section 8.1 (recall at 3 % at most 1 point lower, AUPRC at least 95 %) were own choices, fixed in advance but without further justification; they are reported as such.
- `short_report` is descriptive only. Fairness groups are never inputs.

## 6b. GBM on structured features (settings fixed 2026-10-23 before the first full run; team sign-off recorded after the run)

- **Purpose:** test whether B2 is limited by its additive form. GBM uses exactly the selected B2 inputs per outcome (from `results/ablation_b2.json`); exam, exam lines, time block and comparison category as native LightGBM categoricals (category coding fixed once from the data, no outcome information); no rare-exam merge, no spline (trees handle age directly). Text enters GBM only in a later, separately specified step (nested folds or per-fold reduction, because of stacking leakage).
- **Two variants:** GBM full (interactions allowed) and GBM additive (same configuration, each feature in its own interaction group via `interaction_constraints`: non-linear effects, no interactions). B2 → GBM additive measures non-linearity, GBM additive → GBM full measures interactions.
- **Fixed settings:** LightGBM binary objective, learning rate 0.1, up to 2,000 trees with early stopping (patience 50, log-loss), `subsample_freq` 1, `min_data_per_group` 100, `max_cat_to_onehot` 4, seed as P9, no class weights (natural prevalence, as B2).
- **Tuning budget (P10):** 12 configurations drawn once with the global seed from the grid num_leaves {15, 31, 63, 127} × min_child_samples {100, 500, 2,000} × colsample_bytree {0.6, 0.8, 1.0} × subsample {0.7, 1.0} × reg_lambda {0, 1, 10} × cat_smooth {10, 50}; no further trials.
- **Nested selection:** for outer fold k, inner fold (k + 1) mod 5 is used for early stopping and for choosing the configuration (highest recall at 3 % on the inner fold, ties by AUPRC; P4); the winner is refitted on all four training folds with the early-stopping tree count scaled by 4/3 and scores fold k. The additive variant gets its own early-stopping tree count on the inner fold. The outer fold never influences a choice.
- **Comparisons:** entry rule against B1 (§3); patient-level paired bootstrap (P11) for GBM additive − B2 selected, GBM full − GBM additive, GBM full − B1, GBM full − B2 selected, and B3 − GBM full where B3 scores are available. Interpretation by mean |SHAP| per feature (TreeSHAP) on 20,000 held-out reports of fold 0, aggregated.
- **Optional extension (not yet decided):** one B2 variant with a few pre-specified, theory-driven interactions (e.g. modality × structure and language features) and the out-of-fold exam rate instead of one-hot; only if fixed here before running.

## 6c. Interactions across the model ladder (2026-10-24)

How each model family handles interactions, and where each kind of interaction is tested:

| kind of interaction | B1 | B2 / B2-rate | B3 | GBM (structured) | GBM with text (planned) | ENC (planned) |
|---|---|---|---|---|---|---|
| structured × structured (e.g. exam × age, length × comparison) | none (exam only) | none (additive; age as spline) | none between structured inputs | **yes**, tested as GBM full vs GBM additive (interaction constraints) | yes | — |
| word × word, nearby | — | — | partly, through word 1–2-grams and character 3–5-grams | — | through the B3 score / compressed text | yes, in context |
| word × word, anywhere in the report | — | — | no (each n-gram adds its weight independently) | — | no | **yes** (attention over the whole input) |
| text × structure (e.g. hedging × exam type) | — | the hand-built language flags (F4) enter additively | no (text and structured features add up) | the hand-built text features (F1–F5) can interact with exam etc., the words cannot | **yes**, the main purpose of this step | only if fused with structured inputs (FUS) |
| words × modality, directly | — | — | no | — | indirectly | indirectly |

**Tests and their order.**
1. **Structured interactions:** GBM full vs GBM additive (§6b), done 2026-10-24: +1.3 to +1.9 points of recall at 3 % from interactions.
2. **Text × structure:** GBM with the out-of-fold B3 score or per-fold compressed text (SVD) as an additional input; nested folds because of stacking leakage; specified as its own protocol entry after B3 is final (C-tuning).
3. **Words × modality (optional):** B3 fitted separately per modality group (e.g. CT, MR, ultrasound, radiography, other), same settings as B3; compared with B3 on the same folds. Only if step 2 shows a relevant gain from interactions.
4. **Word interactions in context:** ENC (transformer encoder).

**Not done:** explicit interaction terms in the logistic regressions (e.g. exam × every word), because 919 exams × up to 400,000 text features are infeasible and would overfit; the tree-based and transformer models above learn the relevant interactions instead.

## 6d. B3 tuning of the regularisation strength (approved 2026-10-24, before the run)

- **Purpose:** fair comparison. B3 has used C = 1 without tuning, while GBM (and later ENC) are tuned; an untuned baseline would overstate their gains (claim register L22).
- **Values:** C ∈ {0.3, 1, 3} (logarithmic steps around the current value). All other B3 settings unchanged (vocabulary word 1–2-grams + char_wb 3–5-grams, min_df 5, at most 200,000 features each, liblinear, all positives + 10 % of negatives with inverse-probability weights, selected B2 features).
- **Design:** single-split tuning on outer fold 0: the three values are fitted on the three inner training folds and compared on the inner fold (0 + 1) mod 5 = 1, using the same negative sample as the main run; criterion recall at 3 % (AUPRC breaks ties), separately per outcome. Reported as single-split tuning, not fully nested (compute: one B3 fit takes about 1 h on the available laptops).
- **Decision rule:** the C with the highest inner recall at 3 % is chosen per outcome. If it is C = 1 under all outcomes, nothing is rerun and B3 is reported as tuned with the default best. If another value wins under at least one outcome and its inner recall at 3 % is at least 0.5 points above C = 1, B3 is refitted on all five folds with the chosen C for that outcome; otherwise C = 1 is kept (differences below 0.5 points on one inner fold are treated as noise; own threshold).
- **Consequences of a refit:** baseline notebook 6.1, 7.1 and 7.2 rerun; GBM notebook only 3.2 and 6.2 (bootstrap with the new B3 scores; cell 3.2 selects the B3 run by its settings key instead of requiring exactly one complete run). The results JSONs are rewritten with the new protocol version.

## 6e. GBM with text (fixed 2026-10-24, before the first full run; notebook `07_gbm_text.ipynb`)

- **Question:** do text and structure interact, and does a model that combines the text signal with the structured inputs beat B3? (§6c, step 2.)
- **Inputs:** the selected B2 inputs as in §6b, plus two out-of-fold scores: the B3 score (logit) and the smoothed exam rate (logit, m = 20, as B2-rate).
- **Cross-fitting:** for outer fold k, a training report in fold j gets the score of a B3 model trained on the folds other than k and j; the held-out fold k gets the main-run score (model on all four training folds). The model "all folds except a and b" serves outer folds a and b, so 10 extra B3 fits cover all outer folds. Negative sample of each pair model drawn with seed + 100 + 10a + b. The exam rate is cross-fitted the same way.
- **B3 settings:** as the main B3 run; C per outcome from the B3 tuning (§6d, `results/models/b3_tuning.json`); where C = 1, the held-out scores are taken from the main run and must reproduce the committed B3 result; otherwise they are refitted with the same seeds as the main run.
- **Variants:** GBM+text (all interactions) and GBM+text with the B3 score in its own interaction group (structured inputs may still interact with each other); the difference measures text × structure interactions. *Explanation:* the text-separate variant has the same inputs and configuration as GBM+text, but LightGBM's `interaction_constraints` define two groups, [B3 score] and [all other inputs], and every tree may use inputs from one group only. The B3 score therefore never appears in a tree together with another input, and the model is the sum of an effect of the text score and an effect of the structured inputs. GBM+text can instead learn e.g. that a high B3 score counts more for some exams or that a medium score is only suspicious in a short report. GBM+text − text separate is thus the value of text × structure interactions (analogous to GBM full − GBM additive in §6b); text separate − B3 shows whether the structured inputs add anything to the text score without interactions.
- **Training sample:** only the B3 models (main run and pair models) are fitted on all positives plus 10 % of negatives; every report is scored. The GBM itself is trained on all reports of the training folds and evaluated on all reports of the held-out fold, with no sampling.
- **Tuning:** the 12 configurations of §6b on the inner fold (k + 1) mod 5, recall at 3 %, trees by early stopping × 4/3; the text-separate variant uses the winning configuration with its own early stopping.
- **Comparisons:** GBM+text − B3, GBM+text − GBM full, GBM+text − text separate, text separate − B3, GBM+text − B1; patient-level paired bootstrap; entry rule against B1.
- **Known limitation:** the cross-fitted scores of the inner training folds come from models that also saw the inner validation fold, so the configuration choice can be slightly optimistic; the outer fold is never used by any model producing its inputs or by the GBM, so the reported results are unaffected.
- **Results:** `results/models/gbm_text_cv.json`, `gbm_text_bootstrap.json`.
- **Rationale (added 2026-10-25).** *Why the B3 score and not the word features:* the GBM already receives the hand-built text features (F1–F5); the word-level signal is added as one out-of-fold B3 score rather than the up to 400,000 sparse word and character features, because (1) that many features make a GBM very slow and memory-hungry on the available laptops, (2) trees split on one feature at a time and most words are rare, so a GBM finds few useful splits and overfits, whereas linear models such as B3 are the stronger tool for sparse text, and (3) one condensed score lets the GBM do what it does well, combining the text signal with the structured inputs. What is lost: interactions of individual words with structure; a per-fold SVD of TF-IDF (a few hundred dimensions) is the planned middle way if text × structure interactions turn out to matter. *Why cross-fitting:* a B3 score from a model trained on the same report already knows its label, looks better on the training data than on new reports, and the GBM would learn to trust it blindly (stacking leakage); each score therefore comes from a model that saw neither the report's own fold nor the held-out fold. *Why 10 pair models:* the model "all folds except a and b" scores fold b for outer fold a and fold a for outer fold b. *Known weakness:* training scores come from three-fold models, held-out scores from the four-fold main run, so the GBM sees slightly weaker scores in training than in evaluation; this makes a gain of GBM+text over B3, if anything, conservative.

## 6f. Sensitivity analyses (plan fixed 2026-10-25, before any sensitivity run)

Sensitivity analyses never change the model choice; they test whether a conclusion holds. Each run writes its own results JSON and is compared with the main run by the patient-level paired bootstrap (P11) on the same folds. The S numbers follow the modelling outline §8.

| # | analysis | models | data | when |
|---|---|---|---|---|
| S1 | C1 cleaning rule R2 instead of R1 (text and text features from the R2 files); raw text as reference | B3 | train CV | now (before validation) |
| S2 | `has_addendum` vs c1 vs c3 | all | train CV, test | built into every run (all three outcomes always reported) |
| S3 | + admission / care-setting variables (the columns with role "sensitivity-only" in the build; list taken from the column roles before the run) | B2 selected, GBM structured | train CV | now |
| S4 | section input (IMPRESSION → FINDINGS → full text, as P12) instead of full text | B3 | train CV | now |
| S5 | temporal validation: train on early periods, evaluate on late periods | final candidate | train / test | after the validation selection |
| S6 | short reports excluded | final candidate | train CV (optional preview), test | after the validation selection; final on test |
| S7 | label noise: inline-supplemented negatives relabelled (C1 record §8) | final candidate | train CV (optional preview), test | after the validation selection; final on test |
| S8 | workflow keywords masked in the text (mask list fixed in the implementation commit before the run; at least the word family "addend…" and the attending-review header phrase) | B3 | train CV | now |
| S9 | type B as negative | all | train CV, test | only if a validated type-B rule exists (C7 audit); otherwise reported as not done |
| S11 | c3 without the BI-RADS 0 and prior-retrieval markers (post-hoc, defined after audit stage 2; §6h) | B1, B3, GBM with text; final candidate | train CV (existing OOF scores, no refit); test (final candidate, descriptive) | B1 / B3 now; GBM with text after its official run; test after the single test run |
| S10 | decision-curve analysis: net benefit = (TP − w × FP) / n at each capacity 0–20 %, for a range of weights w (cost of one unnecessary review relative to one missed addendum), against random review and B1 | final candidate, B1, B0 | test (CV as preview) | after the single test run |

- **Text vs language signal (S1, S4, S8):** the thesis speaks of a *language* signal only if B3 under S8 and S4 keeps a lead over B1 whose paired-bootstrap 95 % CI of recall at 3 % excludes zero under all three outcomes; otherwise it speaks of a *text* signal and reports what carries it.
- **Why only B3 for the text sensitivities:** GBM structured uses no text, and GBM with text receives the text only as the B3 score and performs within 1 point of B3 (§6e), so B3 represents both; ENC gets its own section-input variant (P12).
- **Why S5–S7 and S10 later:** they concern the model that goes to test, which is known only after the validation selection; S6 and S7 change only the evaluation set or labels, so a CV preview on existing out-of-fold scores costs minutes.
- **S10 (added 2026-10-25):** decision-curve analysis translates the capacity results into net benefit for different cost ratios of a review against a missed addendum (Vickers and Elkin 2006; claim register entry to add). Reported for the final candidate on test, with B1 and random review as comparisons.

## 6g. Residual addendum blocks in the cleaned text (fixed 2026-10-27, before any count)

- **Finding (stage-2 audit reading, 2026-10-26):** C1-v2.3 misses inline addendum blocks whose header is "Addendum" in mixed case without a colon (e.g. "Addendum -", "Addendum --", or "Addendum" alone at a line start), so post-signing text can remain in the model input of the text models (B3, GBM with text, ENC). The plain word "addendum" also occurs in legitimate report-time sentences ("an addendum will follow"), so no single pattern separates leaks from mentions.
- **Tiers** (one per report, strongest wins; `tools/leak_check_c1.py`, check version leak-C1-v1): **T1** "Addendum" followed by a dash (-, --, en / em dash), anywhere; **T2** "Addendum" at a line start without a colon and without a future / conditional word (C1's announcement list) in the rest of the sentence; **T3** any other "addend…". C1 already removes the colon form and the upper-case paragraph header.
- **Counts** per tier and outcome on train (aggregates, small cells hidden, complement hidden).
- **Effect without refit:** B1 and B3 (main-run out-of-fold scores) re-evaluated on **E1** = all reports without T1, **E2** = without T1 + T2, **E3** = without every report that still contains "addend…" (worst case: removes every possible leak whatever its form); paired patient-level bootstrap of B3 − B1 (recall at 3 %) per set.
- **Decision rule:** if under E3 the B3 − B1 lead stays within **0.5 points** of the lead on all reports under all three outcomes, the residual blocks are reported as a documented limitation (with the tier counts and E1–E3) and nothing is refitted. Otherwise a new C1 rule version is built from T1 and a T2 variant validated against the stage-2 `inline block` marks (precision / recall), followed by a new data version and refits of all text models before the validation selection. E1 and E2 are reported as the probable size of the effect; the decision uses E3 because it does not depend on classifying T2 correctly. The margin of 0.5 points is an own choice (half of the sampling-check margin, about a twentieth of the smallest B3 − B1 gain); to be confirmed by the team before the counts are seen.
- **Relation to S8:** S8 masks only the word family "addend…", not the block content, so it does not answer this question; it shows that the word itself is worth about 0.2 points.
- **Counts (2026-10-27, `results/leak_check_c1_counts.json`, train):** T1 29 reports, 0 positives under all outcomes; T2 203 reports, 60 / 60 / 45 positives (0.34 / 0.42 / 0.35 % of all reference / c1 / c3 positives); T3 2,659 reports, 1,296 / 858 / < 10 positives (7.25 / 6.05 / – %).
- **Amendment v1.7c (2026-10-27, after the counts, before any effect result).** *Reason:* the counts show that T3 is dominated by announcement-type mentions (planned positives, almost none under c3); E3 under reference and c1 therefore measures the share of B3's lead that comes from legitimate report-time announcements, not leakage, and a new C1 version could not remove them. The rule is restated:
  1. **T1 and T2 count as leakage** (post-signing text that would not exist at prediction time; the same kind of text C1 cuts, missed only because of the mixed-case header). The leak decision uses the count-based upper bound: the measured recall at 3 % can be inflated by at most the share of all positives inside these reports, 0 (T1) and 0.34 / 0.42 / 0.35 points (T2), all below the 0.5-point margin → **documented limitation**, no new C1 version. A new C1 version would also require a new data version and refits of all text models, including ENC, which is disproportionate to an effect of at most 0.4 points; the thesis states the inconsistency of C1-v2.3 explicitly.
  2. **T1 is also label noise:** all 29 reports were supplemented inline but count as negatives (same mechanism as C1 record §8); they are added to S7.
  3. **E3 is decisive only under c3** (empirical check of point 1); under reference and c1, E3 is reported as the share of the lead coming from announcements. E1 and E2 are reported under all outcomes.
- **Effect result (2026-10-27, `results/leak_check_c1_effect.json`, B3 − B1 recall at 3 %):** all reports +12.63 / +14.49 / +9.71; E1 (without T1) +12.65 / +14.46 / +9.88; E2 (without T1 + T2) +12.47 / +14.28 / +9.52; E3 (without every "addend…") +10.37 / +11.80 / +9.57. Under c3 the E3 lead changes by −0.14 points (within 0.5), and E2 changes the lead by at most −0.21 points under any outcome, in line with the count-based bound → **decision under v1.7c: documented limitation, no new C1 version.** Under reference and c1, E3 lowers the lead by 2.26 / 2.69 points: the share of B3's lead that comes from reports mentioning an addendum, mostly announcements (planned positives, already separated by c3). The `decision` field written by the tool still applies the pre-amendment rule (E3 under all outcomes) and reads "new C1 rule version needed"; the binding decision is the one under v1.7c recorded here.

## 6h. Outcome scope after audit stage 2, and two additions (2026-10-28)

- **Stage-2 result** (`results/audit_stage2_summary.json`): announcement rule precision 0.989 [0.941; 0.998] (target met), recall 0.9975 (upper bound); κ q1 1.0, q2 0.669 [0.197; 1.0]; planned share of the addenda after a marker: announced 0.930, comparison pending 0.781, BI-RADS 0 / prior-film retrieval 0.594 (lower bounds, `mixed` counts as not planned). Primary reader Ben (planned: João), second readings by one other reader.
- **Scope (decided 2026-10-27, C7 §13):** unchanged. `has_addendum` stays the reference outcome; c1 and c3 stay in every main table; no outcome becomes the headline. Reasons in the decision log (row "Outcome scope after stage 2"): c3 over-removes after BI-RADS 0 / retrieval (about 4 in 10 removed addenda unplanned), q2 had no pre-set target, and c3 is defined by markers that text models also read.
- **Addition 1, S11 (post-hoc, exploratory): c3 without the BI-RADS 0 and prior-retrieval markers** (`c3b` = c1 and `marker_announced` = 0 and `marker_comparison_pending` = 0). Defined **after** the stage-2 result was known, so it is never pre-specified, never used for model selection, and reported as a post-hoc sensitivity analysis. Derived in the modelling code from the frozen c1 column and F5 flags (no new data version). First step without refit: the out-of-fold scores of the main runs under c1 and under c3 (B1, B3, GBM with text; later the final candidate) are evaluated against the c3b labels on the same folds (recall at 3 / 5 / 10 %, AUPRC, paired bootstrap of B3 − B1). A refit under c3b is not planned. F5 flags are never predictors under c3b either.
- **Addition 2, BM: marker-only baseline.** Logistic regression on the four planned-marker flags (F5: announced, comparison pending, BI-RADS 0, prior-film retrieval), L2, C = 1, same folds and settings style as B2, no tuning. Run under `has_addendum`, c1 and c3b (under c3 the markers are zero for every positive by definition, so BM is not run there). Purpose: how much of the text models' lead over B1 is planned-marker detection; comparisons BM − B1 and B3 − BM by paired bootstrap. BM is a reference queue only: it is not subject to the entry rule (§3) and never a selection candidate.
- **Timing:** (1) **BM** now, on train CV (only folds and F5 flags; minutes). (2) **S11 for B1 and B3** now, on their existing out-of-fold scores. (3) **S11 for GBM with text** after its official run (plan T4). (4) **S11 for the final candidate** on the test set, after the single test run, descriptive only (plan T21). Neither addition is used for the validation selection, so neither has to wait for it or may influence it. Results `results/models/s11_c3b.json`, `results/models/bm_marker_baseline.json`.
- **Implementation (2026-10-28):** `scripts/11_baselines.py` v1.2.0, options `--bm` and `--s11`; `src/addenda/models/markers.py` (`BM-S11-v1`). Under c3b, BM and B1 are refitted on the c3b labels (both cheap, no text); B3 and GBM with text are never refitted: in the BM file B3 is the model trained under c3, in the S11 file each model appears twice, trained under c1 and under c3.
- **Results (2026-10-28, official runs, commit 3ab3136, clean tree; recall at 3 %, reference / c1 / c3b):** c3b has 13,124 training positives (c3 12,846, c1 14,188); nesting checks 0 (c3 ⊆ c3b ⊆ c1).
  - **BM:** 12.32 / 11.95 / 5.16 %; BM − B1 −18.68 [−19.53; −17.79] / −2.94 [−3.70; −2.17] / −8.96 [−9.68; −8.22]; B3 − BM +31.30 / +17.43 / +18.55 points (all intervals far from 0). The markers alone are a weaker queue than the exam name under every outcome; the lead of the text models over B1 is not explained by marker detection.
  - **S11:** B3 (trained under c3) − B1 on c3b +9.59 [8.87; 10.30] (on c3: +9.71); B3 trained under c1 vs under c3 −0.27 [−0.66; 0.09]; GBM with text − B3 +0.30 [−0.06; 0.66] (trained under c3) and +0.65 [0.27; 1.05] (trained under c1). The c3 conclusions do not depend on removing the BI-RADS 0 / retrieval addenda.

## 6i. Encoder diagnostics and fusion (train CV only; decided before running tools/encoder_diagnostics.py v0.2.0)
Primary metric: recall at 3 %, reference outcome (P4). Key secondary, always reported: recall at 10 %, reference.
In the diagnostics (A, C) all other outcomes and capacities are descriptive. C1 and C3 enter only the fusion
adoption rule (B).

A. Windows pilot. Statistic: (ENC - B3 | truncated) - (ENC - B3 | not truncated), global fold queue, same
   patient-bootstrap draws.
   - 95 % CI entirely below 0: evidence for the hypothesis. The weights of the current ENC run were deleted by
     scripts/14 after scoring, so all five folds of ENC v1 are retrained with the same design, seed and data,
     changing only the step that deletes the weights. The pilot compares windowed inference with head+tail
     inference using the same new weights (paired, same draws); the aggregation rule and the length-bias check
     are fixed in a protocol entry before the pilot runs.
     Reproduction check (reported, not a condition): recall at 3 %, reference, of the retrained head+tail scores
     versus the current ENC scores, paired difference with 95 % CI. A difference of more than 1 point is
     investigated as a possible fault of the run before the pilot; if no fault is found, the pilot proceeds on
     the new weights and the difference is reported as run-to-run variation. Gains of the pilot are attributed
     to windowed inference only through the comparison on the same weights.
   - 95 % CI includes 0: inconclusive; not enough evidence to justify retraining. No retraining.
   - 95 % CI entirely above 0: evidence against the specific hypothesis that ENC loses more ground to B3 on
     truncated reports. No retraining.
   Neither of the last two shows that windowed inference could not help. Truncation is confounded with report
   length; results are reported as "compatible with", not as causal.
B. Fusion. Primary: fixed 50/50 within-fold rank mean of B3 and ENC, untuned.
   Candidate if Fusion - B3 at 3 %, reference, has a 95 % CI entirely above 0. Adopted only if it beats B3 by
   >= 1 point with CI > 0 in at least 2 of the 3 outcomes (reference, C1, C3) at 3 %. Otherwise B3 is kept
   (tie rule, section 3). Fusion - GBM+text is always reported.
   Secondary: fixed 50/50 rank mean of GBM+text and ENC. Exploratory only: always reported, never a candidate,
   never adopted, never replaces the primary. B3 + GBM+text + ENC is not run.
   If a windows pilot later changes ENC, the primary fusion is recomputed with the same rule.
C. Overlap: descriptive only.
D. Scores per report were copied between two machines of the same credentialed member, because fusion and overlap
   need both models' per-report scores on one machine (exception to section 9).
E. Time limit: retraining and pilot must finish before the freeze (22 Nov). If they cannot, the analysis stops at
   the diagnostic and this is reported as a limitation; the rules are not changed to fit the time.

- **Results (2026-11-03; train CV only; see `results/models/encoder_diagnostics.json`):**
  - **A, windows-pilot trigger:** 15.21 % of reports were truncated, containing 34.12 % of reference positives. At reference recall@3 %, the difference-of-differences was −6.80 percentage points (95 % patient-bootstrap CI: −7.85 to −5.78). The pre-specified rule triggers the windows pilot. This is compatible with a relative encoder disadvantage on truncated reports; it is not a causal estimate because truncation is confounded with report length.
  - **B, primary fusion:** B3+ENC − B3 at reference recall@3 % was +0.83 points (95 % CI: +0.48 to +1.22), passing the candidate gate. At 3 %, gains were +1.46 points for C1 (95 % CI: +0.95 to +1.92) and +1.22 for C3 (95 % CI: +0.71 to +1.73); both meet the pre-specified two-of-three-outcomes rule. The fusion passes that train-CV rule and proceeds as a candidate for validation selection; it is not yet the final model.
  - **Fusion vs GBM+text:** at recall@3 %, B3+ENC − GBM+text was +0.51 points for reference (95 % CI: +0.13 to +0.86), +0.72 for C1 (+0.21 to +1.16), and +0.91 for C3 (+0.38 to +1.43). The secondary GBM+text+ENC fusion remains exploratory.


## 6i-b. Windowed scoring pilot of the fine-tuned encoder (train CV only)

Decided 2026-11-07, before any windowed score exists. Tools: `tools/encoder_windows.py` (scoring) and
`tools/windows_pilot_analysis.py` (analysis), both v0.2.0. Both stop unless the tools, `scripts/14`, this protocol
(with section 6i-b) and the decision log are committed and unchanged. The debug test writes nothing and is exempt.

**Model.** The retrained ENC v1 run `encft_7b4d7ed69a97_133ff4e0639e_aafecb1a8f3c_full`: the design of 6i A, the
same seed and data, with the fold weights kept (`scripts/14` v0.2.1, `--keep-weights`).
Reproduction against the original run: −0.14 [−0.39; 0.16] points of recall at 3 %, reference. The other cells
differ by up to 0.57 points. One repetition shows the order of run-to-run variation; it is not an estimate of it.

**Windows.**
- Only reports with more than 510 tokens are rescored (text_clean, the tokenizer of `scripts/14`, no special
  tokens).
- A report of n tokens gets k = ⌈(n − 510) / 255⌉ + 1 windows of 510 tokens, spread evenly from token 0 to a
  last window that ends at the last token (starts rounded). Examples: 766 tokens give starts 0, 128 and 256; 1,019
  give 0, 254 and 509; 1,021 give 0, 170, 341 and 511.
- Consecutive windows start at most 255 tokens apart, so they overlap by at least 50 %. From 766 tokens on they
  start more than 127 tokens apart (at most 75 % overlap), so no two windows are near copies. A report of 511 to
  765 tokens has exactly two windows; when it is only slightly longer than 510 tokens they overlap almost fully,
  but such a report loses only a few tokens under head+tail anyway.
- The number of windows changes in steps with the length (for example 765 tokens give 2 windows, 766 give 3). The
  length-band results below show whether this creates a length effect.
- Every window is [CLS] + 510 tokens + [SEP].
- All other reports keep their head+tail score from the same run. Those scores are identical by construction,
  and the tool checks this.

**Aggregation.** The one rule used for decisions: per outcome, the mean of the two highest window logits (values
before the sigmoid). A truncated report always has at least two windows.

*Sensitivity analyses (amendment of 2026-11-07, before any windowed score of the real run; no extra GPU time, the
same window logits are aggregated differently):* the maximum and the mean of all window logits, per outcome, are
computed for every truncated report and compared with head+tail in the same way (all reports and truncated
reports). They are always reported, whatever they show. They are never used for the decision and can never
replace the primary rule. Their scores are written to separate files.

**Check before any result.** The loaded weights must reproduce the stored head+tail scores of the run on a seeded
sample of 64 held-out reports per fold (32 truncated, 32 not), with a maximum absolute logit difference of 1e-3.
Otherwise the run stops.

**Decision.**
- Statistic: windows − head+tail, on the same weights, the same reports, the global fold queue and the paired
  patient bootstrap; recall at 3 %, reference outcome.
- If the 95 % CI lies entirely above 0, windowed scoring becomes the ENC version used in fusion and in the final
  refit and scoring.
- Otherwise head+tail is kept, and the primary fusion stays B3 + the original ENC as evaluated in 6i.
- Other outcomes and capacities are secondary.

**Fusion after a positive pilot.** Fusion B3 + ENC-windows (fixed 50/50 within-fold rank mean) is evaluated by the
rule of 6i B. It replaces the evaluated fusion of 6i only if two things hold:
1. it meets that rule;
2. its paired difference to the evaluated fusion at 3 %, reference, has a point estimate ≥ 0.

Fusion B3 + head+tail of the retrained run is reported as well (descriptive): Fusion B3+windows − Fusion B3+head+tail
isolates the effect of the windows from run-to-run variation.

**Length control (descriptive).** For both head+tail and windows:
- the share of truncated reports in the 3/5/10 % queue;
- precision within the truncated reports of the queue;
- recall by token-length band: ≤ 510, 511–1,000, 1,001–2,000, > 2,000;
- the share of reports with 1, 2, 3, 4 and 5+ windows in each queue, next to their share of all reports. A
  report with more windows has more chances of a high window score by chance. In the head+tail queue the number
  of windows is the number the report would get under windowed scoring (head+tail scores one input per report).
  Over-representation of reports with many windows is a descriptive signal, not proof that the number of windows
  caused it: these reports may also hold more useful signal.
Small cells are hidden. None of these changes the decision rule.

**Out of scope.** Training with windows, long-context models (for example Clinical-Longformer), aggregations
other than the three above, and tuning. Any of these needs its own protocol entry.


## 6i-c. Encoder with repeated positives (train CV only)

Decided 2026-11-12, before any run with this option. Tool: `scripts/14_encoder_finetune.py` v0.2.2.

**Hypothesis.** ENC-FT-v1 trains for one epoch, so every positive is seen once. Seeing each positive twice may help
the encoder learn rare patterns.

**Design.** ENC-FT-v1 unchanged except `--pos-repeat 2`:
- every reference positive of the training sample appears twice per epoch, each appearance with weight 1/2, so the
  total positive weight is unchanged;
- the items are shuffled over the epoch; the two appearances almost always fall in different batches (not
  enforced);
- about 10 % more training items and optimiser steps (fold 0: about 155,600 items and 38,900 micro-batches,
  against 141,285 and 35,322). The test is of this package, not of repeated exposure alone.
Scoring is head+tail, as before. The run has its own folder and score files (`…76a8a3eee794_full`).

**Comparison.** Paired patient bootstrap on the same folds (`tools/bootstrap_components.py compare`) against both
existing head+tail runs (`…be9d09a567d7_full` and `…aafecb1a8f3c_full`). Requiring both is a conservative adoption
criterion, not an estimate of run-to-run variation, which one repetition cannot give.

**Decision.** Adopted only if recall at 3 % is higher by at least 1 point with the 95 % CI above 0 in at least 2 of
the 3 outcomes, against each of the two runs.
- If adopted: it replaces ENC in the fusion (recomputed by the rule of 6i B) and in the final refit.
- Otherwise: nothing changes.
Other capacities are descriptive.

**Priority.** The final refit and the selection on validation come first; this run must not delay them.


Result (2026-11-14; train CV only). ENC with --pos-repeat 2 (run 76a8a3eee794) met the pre-specified adoption criterion against both comparator runs: the original run (be9d09a567d7) and the retrained run (aafecb1a8f3c). At recall@3%, paired differences versus the original were +1.71 [1.35; 2.08] for reference, +2.27 [1.76; 2.78] for C1, and +2.58 [1.98; 3.06] for C3. Versus the retrained run, they were +1.86 [1.46; 2.20], +2.18 [1.76; 2.65], and +2.26 [1.74; 2.79], respectively. All three outcomes met the ≥1-point estimate criterion with 95% CIs above zero in both comparisons. Recall was higher in all five folds.

At the descriptive secondary capacity of 10%, the paired differences for the reference outcome were +1.81 [1.41; 2.26] versus the original and +1.40 [0.94; 1.77] versus the retrained run. These secondary results were not part of the adoption rule. The two comparator runs differ by up to about 0.6 percentage points in some cells; this observed difference is not a reliable estimate of run-to-run variability. The patient-bootstrap CIs quantify uncertainty conditional on the fitted runs and do not capture training-run variability. Only one --pos-repeat 2 run was fitted. In fold 0, training used 38,929 micro-batches versus 35,322 in the original design, about 10.2% more. Under the pre-specified rule, ENC with --pos-repeat 2 replaces the previous encoder for the fusion recomputation under rule 6i B. Final model selection remains on validation.

Fusion recomputed (2026-11-16; train CV only; `tools/encoder_diagnostics.py` v0.3.0 with `--enc-key 76a8a3eee794`; `results/models/encoder_diagnostics_posrepeat2.json` and `paired_encoder_posrepeat2_vs_b3_gbm_text.json`). All checks of the tool passed. Recall at 3 % (reference / C1 / C3): B3 43.63 / 29.38 / 24.08; GBM+text 43.95 / 30.12 / 24.39; ENC 45.41 / 31.78 / 25.66; Fusion B3+ENC 45.14 / 31.60 / 26.23. At 10 %: 58.61, 59.03, 59.48 and 60.50 for the reference outcome.

- Rule 6i B: Fusion − B3 at 3 % was +1.51 [1.11; 1.88] (reference), +2.22 [1.75; 2.66] (C1) and +2.15 [1.62; 2.67] (C3); the rule is met. Fusion − GBM+text: +1.19 [0.80; 1.57], +1.48 [1.01; 1.91], +1.84 [1.30; 2.35].
- Against its best component, which is now ENC: Fusion − ENC at 3 % was −0.27 [−0.65; 0.07] (reference), −0.18 [−0.68; 0.23] (C1) and +0.57 [0.05; 1.04] (C3); at 10 % it was +1.02 [0.61; 1.44], +1.38 [0.85; 1.88] and +1.55 [0.99; 2.11]. Under section 3 (FUS is kept only if it beats its best component) the fixed 50/50 fusion does not beat ENC at the selection metric; at 10 % (key secondary, descriptive) it does.
- ENC against the simpler families at 3 %: ENC − B3 +1.78 [1.33; 2.24], +2.40 [1.82; 3.02], +1.58 [0.96; 2.23]; ENC − GBM+text +1.46 [1.01; 1.91], +1.66 [1.10; 2.24], +1.27 [0.61; 1.91]; higher in 5 of 5 folds. At 10 %, ENC − GBM+text was +0.45 [−0.14; 0.99] for the reference outcome (no clear difference).
- Secondary fusion GBM+text+ENC (exploratory): no clear difference to the primary fusion in any cell.
- Truncation (descriptive): difference of differences at 3 %, reference, −7.70 [−8.69; −6.62]; compatible with a relative disadvantage of ENC on truncated reports, not a causal estimate.

No candidate is added or dropped here. The candidates for validation are fixed in the validation protocol, before validation is touched; one stacking variant is tested first (6r).


## 6j. Section-aware B3 (B3-sec; fixed 2026-11-03, before any code or run; branch modelling-catarina)

- **Question:** does B3 improve if impression, findings and the rest of the report get separate vocabularies, so the same word can carry a different weight by section?
- **Evidence for the hypothesis:** S4 (impression → findings → full text only) lowers B3 recall at 3 % by 3.6 / 4.4 / 4.9 points, so every section carries signal; the current B3 pools them in one vocabulary.
- **Variant:** B3-sec. Sections from the frozen parser C3-v1 (`addenda.sections`, no change), three parts per report: IMPRESSION (bodies of all impression headers), FINDINGS (bodies of all findings headers) and OTHER (text before the first header and every other header with its body). A report without impression and findings headers goes entirely to OTHER. The two header labels are dropped (their presence already enters through F2). One word 1–2-gram and one char_wb 3–5-gram vectoriser per part.
- **Known parser limit:** a sub-heading inside the findings ends the findings section (C3 record 10.3), so that text goes to OTHER; no text is lost, it is only filed under another part.
- **Feature budget held constant:** each of the 6 vectorisers has max_features = 66,666 (total ≤ 400,000, as B3), so a gain is attributable to sectioning, not to more features. min_df 5, sublinear TF.
- **Everything else as B3 (main run):** cohort, folds (hash 7b4d7ed6…), negative sample (all positives + 10 %, seed + fold, inverse-probability weights), C = 1 (no tuning), selected B2 features per outcome.
- **Primary metric:** recall at 3 %, reference outcome (P4); recall at 5 and 10 % and AUPRC reported alongside.
- **Adoption rule (as the fusion rule of 6i, branch afonso-tests):** B3-sec replaces B3 only if B3-sec − B3 is ≥ 1 point with a patient-level paired 95 % CI above 0 in at least 2 of the 3 outcomes at 3 %. Otherwise B3 is kept and the result is reported.
- **If adopted:** the primary fusion of 6i is recomputed with B3-sec in place of B3, under the same rule; GBM+text is not refitted before the freeze.
- **Where it runs:** code and debug runs on the developer's laptop (8 GB RAM, too small for the full vocabulary); the five-fold run on a team machine with enough memory, from a clean checkout of this branch, after the main B3 run exists on that machine. Scores stay on that machine (T15); only the results JSON and bootstrap components are shared.
- **Debug runs** (10 % of patients) are used only to check memory and run time; no decision uses them.
- **Time limit:** if the full five-fold run cannot finish before the freeze (22 Nov), it is reported as tried and stopped.
- **Results:** `results/models/b3_sections_cv.json` (`scripts/11_baselines.py --b3-sec`).

## 6k. WP0: types of found and missed addenda (diagnostic; 2026-11-03 to 2026-11-05; branch modelling-behnia)

- **Purpose:** a diagnosis of the official out-of-fold scores, not a model. It shows which kinds of addenda the review queue finds and misses, bounds the recall a report-based model can reach (addenda triggered by information that arrives after signing), and gives WP8 (new inputs) its order of work. It never enters a model, the validation selection or the test run; the types are derived from the addendum text and are therefore never a model input.
- **Data and scores:** train cohort and folds of the main runs (hash `7b4d7ed6…`); out-of-fold scores of GBM + text and B3 from their checkpoints, no refit; queue membership at 3 % and 10 % with the same definition as `addenda.models.metrics` (seeded tie-break, fractional last report). The overall recall per model and outcome reproduces the official results exactly (check in the results file).
- **Types:** each linked addendum gets one flag per rule and one primary type: pathology (the frozen type-A rule of C7 §5.1), laterality, dictation, clinical_info, correction, prior_study, added_finding, communication, recommendation, other. Rules in `src/addenda/addendum_types.py`; types that arrive after signing: pathology, prior_study, clinical_info.
- **Rule check (one reader):** 148 training addenda (12 per rule type, 40 of "other", at most one per patient, seed 20261102), read blind to the rule type with `docs/wp0_reading_guideline_v1.0.md`, committed before the first item was read. One reader by decision of 2026-11-03 (the check steers WP8 and the ceiling; a second reading of 30 items stays possible, items fixed in the local key). Agreement with the reader: v0.1 52.7 %, v0.2 80.4 %, **v0.3 82.4 %** (84.5 % counting the reader's second type). Precision of each type was compared with an 80 % threshold, our own choice fixed before the check. v0.2 and v0.3 were changed on the same 148 items, so the agreement of v0.3 is optimistic; v0.3 is frozen (2026-11-05) and no further change is made on this sample. No separate validation sample (decided 2026-11-05).
- **Clarifications during the reading (do not change a rule of the guideline; applied from the first item):** (1) every judgement uses only what the addendum states, never assumptions about the report the reader does not see; the rules see the same text, so a disagreement is an error of the rule. (2) Rule 7 replaced before the first item it applied to: a comparison with a prior or outside study is `prior_study` whether or not the addendum mentions availability, unless it says the images were available at signing. (3) `correction` covers every statement of the signed report that the addendum declares wrong, including the record of a communication and patient or exam data. (4) Fixed comment labels for recurring patterns (e.g. conference review, careweb lookup, device position, attending agreement, procedure documentation, full report in addendum).
- **Changes v0.1 → v0.3 (all from the rule check):** laterality only with both sides in one sentence and a correction word, or an explicit side error; dictation only with an explicit error phrase; correction without the broad words (error, replace, rather than, should be); any comparison counts as prior_study ("compared" only with a study named nearby; a prior that is still pending does not); a recommendation is the primary type only if it leads the addendum; documentation addenda (attending agreement, procedure, technique, tracking entry, "no change") are `other`; an addendum with content but no marker is `added_finding`; clinical_info before correction.
- **Results (rules v0.3; `results/wp0_addendum_types.json`):** GBM + text, reference, recall at 3 %: added_finding 5,667 addenda, 26.2 %, 41.7 % of all misses; communication 2,073, 27.1 %; clinical_info 2,017, 35.9 %; prior_study 2,222, 47.6 % (under c3 15.0 %); correction 1,149, 12.8 %; pathology 3,695, 99.1 %. Share of addenda triggered after signing: reference 44.4 %, c1 29.9 %, c3 26.0 %; under reference half of it is pathology, found at 99 %, so the bound is meaningful only under c3 (recall bound about 74 %).
- **Limitations:** the types are the reasons the addenda state, not necessarily the true reasons (types visible only through the report, such as a silent side change, are undercounted); one reader; rules tuned on the check sample; the agreement of 82 % means single type shares can be off by a few points.
- **Use:** WP8 works on the most-missed types in the order added findings, communication, correction; candidate features, their pass rule and their leakage rules are fixed in a separate section before any count.

## 6l. WP8: new report-side inputs for the most-missed addendum types (fixed 2026-11-05, before any count; branch modelling-behnia)

- **Principle:** WP0 (§6k) showed which addendum types the queue misses (added findings 42 % of the misses at 3 % under reference, then communication, clinical information, prior studies, corrections). WP8 adds only signals that the existing models cannot see: B3 sees every word and word pair, GBM + text the structured inputs. Every candidate is therefore a relation, an absence or an artefact in the report, not a single word. Source: the original report at signing (R1 `text_clean`; sections from the frozen parser C3-v1, `addenda.sections`), never the addendum. The WP0 types are never an input; they are used only in the target-type check.
- **Candidates:**

| # | Candidate | Definition (report at signing) | Target type | Grounding |
|---|---|---|---|---|
| N1 | Impression leaves findings out | Findings section present and impression missing, or impression length / findings length (characters) in the lowest decile of the training reports with both sections | added_finding | mechanism: what the summary leaves out is added later; report-text risk triggers (Reiner 2017) |
| N2 | Measurement conflict | A measurement (number with mm or cm, converted to mm) in the impression that does not occur in the findings | correction | addendum categories (Patra et al. 2021) |
| N3 | Side conflict | The impression contains "left" or "right" and the findings contain that side nowhere (findings present) | laterality, correction | Digumarthy et al. 2018; Patra et al. 2021 |
| N4 | Dictation artefacts | Share of word tokens that occur fewer than 5 times in the training reports, top decile; or an immediately repeated word ("the the") | dictation, correction | voice-recognition errors (Vosshenrich et al. 2020) |
| N5 | Critical finding without documented communication | A term of the critical-finding list below, not negated, and neither a communication phrase nor a NOTIFICATION section in the report | communication | critical findings as a review trigger (Reiner 2017); guidance on communicating results (ACR) |
| N6 | Earlier addenda of the patient | At least one earlier report of the same patient with a linked addendum whose report time is at least 30 days before the current report | all | own mechanism; differs from F7 (number of earlier reports, excluded in the B2 ablation) |
| N7 | Missing expected section | For main exams with at least 500 training reports, a canonical section of C3-v1 is "expected" if at least 90 % of that exam's training reports have it; the report lacks at least one expected section | added_finding, other | WP0 reading (addenda that add a missing technique section); differs from F2 (count of core sections, the same for every exam) |

- **N5 term list (own choice, fixed now, not from a source):** pneumothorax; pneumoperitoneum or free air; intracranial, subdural, epidural or subarachnoid hemorrhage; aortic dissection; pulmonary embolism or embolus; malpositioned or misplaced tube, line or catheter; esophageal intubation; endotracheal tube in a mainstem bronchus; volvulus; testicular or ovarian torsion; ectopic pregnancy; acute infarct; cord compression. Negation: a term preceded within five words by no, without, negative for, resolved, or ruled out does not count. Communication phrases as in `addenda.addendum_types` (discussed, communicated, notified, paged, telephoned, conveyed, called to, by phone).
- **Leakage rules:** only what existed when the report was signed. N6: an addendum copies its parent's report time, so its writing time is unknown; only earlier reports at least 30 days before the current one count (assumption: an addendum is written within 30 days; stated as such). N1 decile, N4 vocabulary and N7 norms are computed without labels on the training reports for the data check; in the model build they are recomputed inside each training fold.
- **Data check (one run, train, aggregates only, `results/wp8_candidate_checks.json`):** per candidate, the addendum rate with and without the feature under reference, c1 and c3, the rate for its target type, and the rate ratio within the ten deciles of the B3 out-of-fold score.
- **Pass rule (own thresholds, fixed before the counts; all must hold):** (1) at least 1,000 training reports with and without the feature; (2) rate ratio with / without ≥ 1.5 under reference and c3, lower end of the 95 % interval > 1; (3) for the target type a rate ratio ≥ 1.5; (4) new beyond B3: Mantel-Haenszel rate ratio across the B3 score deciles ≥ 1.3 under reference and c3, lower end of the 95 % interval > 1. A candidate that fails is reported as checked and dropped.
- **Build:** every candidate that passes enters GBM + text together as additional inputs, same folds, settings and configurations as the official run. Adoption as the fusion rule of §6i: recall at 3 % higher by at least 1 point with a patient-level paired 95 % interval above 0 in at least 2 of the 3 outcomes. If the group is adopted, each candidate's contribution is shown by a drop-one ablation.
- **Timing:** data check by 2026-11-08, build in the week of 2026-11-09, before the freeze (2026-11-22). If the build does not finish before the freeze, it is reported as tried and stopped.
- **Result of round 1 (2026-11-05, `results/wp8_candidate_checks.json`, tool 1.0.1):** no candidate passes; condition 4 fails for all. Rate ratio with / without (reference / c3) and Mantel-Haenszel rate ratio within the B3 deciles (reference / c3): N1 0.60 / 0.77, 0.84 / 1.03; N2 1.97 / 2.19, 0.96 / 1.19; N3 1.66 / 1.39, 1.24 / 1.10; N4 1.82 / 2.01, 1.07 / 1.29; N5 0.77 / 1.07, 0.77 / 1.03; N6 1.23 / 1.06, 1.19 / 1.04; N7 1.13 / 1.48, 0.79 / 1.06. N2 and N3 enrich their target types (correction 3.3-fold, laterality and correction 2.3-fold), but the signal is already in the B3 ranking. N1 and N5 point the other way (fewer addenda). All seven are dropped; no build. The thresholds are not changed after the counts (N4 under c3, 1.29 against 1.3, stays a fail).

- **Limitations:** seven candidates on the same training data risk chance hits (condition 4 and the CV adoption rule guard against this); the rate intervals ignore clustering by patient; N6 rests on the 30-day assumption; the WP0 types used in condition 3 are rule-based (82 % agreement).

## 6l-b. WP8 round 2: trigger-based inputs and data-driven candidates, checked at the top of the list (fixed 2026-11-05, before any count; branch modelling-behnia)

- **Why a second round:** round 1 showed that simple signals on the report surface are already reflected in the B3 ranking. Round 2 changes three things: (a) candidates aim at the trigger that WP0 identified for a frequently missed type and use information outside the report text, which B3 does not see; (b) further candidates are found in the data on two folds and confirmed on the other three; (c) the decisive condition is measured at the top of the B3 ranking, where recall at 3 % is decided, instead of averaged over all deciles.
- **Trigger-based candidates (pre-specified, checked on all five folds):**

| # | Candidate | Definition (known at signing) | Target type |
|---|---|---|---|
| T1 | Prior exam despite no comparison | `comparison_category` is `no_section`, `empty_section` or `none`, and the patient has an earlier report (strictly earlier `charttime`) of the same `modality_group` | prior_study |
| T2 | Prior exam of the same exam despite no comparison | as T1, with the same `main_exam_name` instead of the same modality group | prior_study |
| T3 | Missing or empty indication | the report has no indication / history section, or its text has fewer than three words | clinical_info |
| T4 | Repeat exam within 24 hours | the patient has another report of the same `modality_group` at most 24 hours earlier | prior_study, added_finding |

  Times within a patient are usable despite the date shifting (MIMIC shifts all dates of a patient by the same amount). Only earlier reports count; a later report is never used. All earlier reports of a training patient are in the training split (patient-level split).
- **Data-driven candidates (discovery on folds 0 and 1, confirmation on folds 2 to 4):** a fixed list of report properties is computed for every report: words of the findings, impression, indication, technique and comparison sections; number of sentences in the findings; number of negation words; number of uncertainty phrases; number of measurements; number of distinct anatomical side words; number of digits; share of rare words (round 1, N4); days since the patient's previous report; number of the patient's reports in the previous 7 days. On folds 0 and 1 only, each property is split at its training median (binary "above median"; for counts with a median of 0, "at least one") and the condition below is computed within the B3 top-20 % zone. The (at most) three properties with the largest rate ratio under reference that also meet the condition under c3 become candidates D1 to D3. They are then checked on folds 2 to 4 with the same rule; only a confirmed candidate counts. Folds 0 and 1 are never used for a confirmation.
- **Pass rule (own thresholds, fixed before the counts):**
  1. at least 1,000 training reports with and without the feature overall, and at least 200 with the feature in the B3 top-20 % zone;
  2. trigger candidates only: rate ratio for the target type (WP0 types, rules v0.3) at least 1.5;
  3. **top of the list:** within the B3 top-20 % zone (deciles 9 and 10 of the out-of-fold score, within fold), the Mantel-Haenszel rate ratio across the two deciles is at least 1.3 with the lower end of the 95 % interval above 1, under reference and c3. For D1 to D3 this is computed on folds 2 to 4 only.
- **Build and adoption:** as §6l (GBM + text with the passing candidates; adoption at +1 point recall at 3 %, paired 95 % interval above 0, in at least 2 of the 3 outcomes; drop-one ablation if adopted).
- **Output:** `results/wp8_round2_checks.json` (aggregates only; the discovery ranking is reported in full, so the selection is traceable).
- **Limitations:** T1, T2 and T4 depend on the patient's history inside MIMIC (left truncation: earlier exams elsewhere are unknown); the discovery list is fixed but its thresholds (median split) are simple; condition 3 uses only a fifth of the reports, so its intervals are wider.

- **Result of round 2 (2026-11-06, `results/wp8_round2_checks.json`):** no candidate meets the rule. T3 (missing or almost empty indication) enriches clinical-information addenda (rate ratio 1.83) and raises the addendum rate within the B3 top-20 % zone (Mantel-Haenszel 1.26 [1.18; 1.34] reference, 1.73 c1, 1.39 [1.28; 1.52] c3), just below 1.3 under reference. T1, T2 and T4 lower the rate within the zone (reference: T1 0.67 [0.64; 0.70], T2 0.75, T4 0.67 [0.63; 0.71]). No discovered property met the condition on folds 0 and 1 under reference and c3, so nothing was confirmed.

## 6l-c. WP8 build: GBM+text with the inputs T1, T3 and T4 (2026-11-06; branch modelling-behnia)

- **Inputs:** T3 for its signal at the top of the B3 ranking; T1 and T4 because a feature that lowers the addendum rate within the top zone is as informative for the ranking as one that raises it (the round-2 rule tested only raised rates). T2 is left out as a narrower version of T1. The three inputs carry no fitted parameters and use no labels (patient history and the report's own text), so they need no fold-wise fitting.
- **Model:** GBM+text exactly as the official text run (§6e): same 12 configurations, nested selection with inner fold (k + 1) mod 5, the cross-fitted B3 score and exam rate from the text run's checkpoints; the three inputs are added as binary columns (`scripts/12_gbm.py --variant text --wp8`).
- **Adoption (unchanged, §6l):** recall at 3 % at least 1 point higher than GBM+text with a patient-level paired 95 % interval above 0 in at least two of the three outcomes. Reported alongside: the comparison with B3 and B1, and the entry rule.
- **Status:** model development on the training split; the inputs were chosen after the round-2 counts. The validation split stays untouched and is the independent check of any adopted model (validation selection, §2).
- **Output:** `results/models/wp8_gbm_text_build.json`.
- **Result (2026-11-06, run on a team machine from a clean checkout of this branch, commit 2536be7):** not adopted. GBM+text [WP8] − GBM+text at 3 %: −0.01 [−0.26; 0.24] (reference), −0.02 [−0.30; 0.25] (c1), −0.05 [−0.34; 0.21] (c3); at 5 and 10 % all differences within ±0.2 points with intervals around 0; entry rule 5 of 5 folds. The reference models reproduce the official text run exactly. The information of T1, T3 and T4 is already carried by the exam, the comparison category and the B3 score inside GBM+text.
- **Conclusion of WP8 (§6l to §6l-c):** report-surface signals (round 1) are already in the B3 ranking; trigger-based signals from absences and the patient's history (round 2) show associations within the B3 ranking but add nothing to GBM+text. Report-side and history-based inputs of this kind do not improve the queue; further gains have to come from the text model or the model structure.

## 6m. Laterality flag X2 as a candidate input (fixed 2026-11-05, before the ablation; branch modelling-catarina)

- **Origin:** the data check of WP8 (`results/laterality_check.json`, rule fixed before its run): X2 (unilateral exam whose impression names the opposite side) has an exam-standardised O/E of 1.87 (95 % CI 1.52 to 2.26) under c1 with 104 positives, the only tier meeting the pre-set rule.
- **Ablation (analysis specification §3.1, same rule as F5 and F7):** B2 selected and GBM full (structured), each fitted with and without X2 on the same folds, seeds and settings (GBM: the configuration and tree count chosen per fold in the main GBM run, no new tuning), under reference, c1 and c3 (X2 does not define any outcome). X2 stays for a model and outcome only if mean ΔAUPRC > 0, ΔAUPRC > 0 in at least 4 of 5 folds, and precision at 3 / 5 / 10 % is not lower in at least 4 of 5 folds.
- **Expected size, stated in advance:** at most 0.73 points of recall under c1 (every flagged c1 positive), realistically 0.1 to 0.3. The value of X2 for the thesis is mainly as evidence that unplanned addenda track real errors.
- **Consequence:** if X2 stays for GBM full, it enters GBM+text at its next refit on the GPU PC (not before the freeze); otherwise it is reported as tested and not kept.

## 6n. Capacity curves and reporting metrics (fixed 2026-11-04, before any curve was computed; branch modelling-catarina)

- **Why:** the supervisor asked for metrics beyond recall at 3 % (meeting of 29 October). These are reporting additions only: the selection metric stays recall at 3 % (P4; superseded: selection at 10 % since 1.8t, §6t, and 10 % as the primary capacity of the thesis since 1.8w, §6v), and no model, outcome, capacity or threshold is chosen with them. Which capacity is the headline of the thesis is not decided here.
- **What, for every model with train-CV out-of-fold scores, under all three outcomes:** recall, precision, lift (precision / prevalence) and NNR (reports reviewed per addendum found = 100 / precision) at review capacities 1 to 20 %, with patient-level bootstrap 95 % intervals on the draws of P11; the review share needed to find 25 / 50 / 75 % of the addenda (smallest capacity on a 0.1-point grid), with intervals; AUROC and AUPRC per fold (mean, minimum, maximum; point estimates).
- **AUROC is secondary:** with about 1 % positives most negatives are easy to rank and inflate it (claim register L4); it is reported, never used for a decision, and always next to AUPRC.
- **Same queue as every result:** ranking within fold, seeded tie-break, fractional k (P5), counts pooled over folds. Before writing, each model's recall and precision at 3 / 5 / 10 % must reproduce its committed results JSON within 0.01 points, otherwise the run stops.
- **Where it runs:** on the machine that holds each model's scores (section 9, T15); B0 and B1 are computed from labels and exam names on any machine.
- **Privacy:** rates only; a rate is hidden as "<10" when its true positives, false positives in the queue or positives are below 10.
- **Test set:** the same tool is run on the final candidate after the single test run (own entry then).
- **Results:** `results/models/capacity_curves.json` (`tools/capacity_curves.py`).
- **Amendment (2026-11-05, before any text-model curve was computed):** the main B3 run regenerated on another laptop reproduces the committed B3 within 0.04 points (liblinear numerics differ between machines; 9 cells differ, B1 and B2 are identical). The reproduction check therefore allows 0.05 points; it still stops on any real mismatch (another model, other folds or another report order), which shifts recall by far more.

## 6o. WP6: audit of the review queue's "false positives" (fixed 2026-11-05, before any report was drawn or read; branch modelling-catarina)

- **Question:** of the train reports the B3 queue ranks in the top 3 % of their fold that have no linked addendum, what share shows a problem a quality reviewer would want corrected, compared with negatives ranked low? An addendum exists only when someone noticed a problem, so the measured precision may understate what the queue delivers.
- **Queue:** the main B3 run (reference outcome, out-of-fold scores of the 5-fold train CV), regenerated on the auditing laptop on 2026-11-05; the tool recomputes its recall and precision at 3 % and stops unless both match `results/models/baselines_cv.json` within 0.05 points. Scores never leave the laptop (section 9).
- **Groups (train only, `has_addendum` = 0):** T = top 3 % of the fold's queue (P5 ranking and tie key); C = ranked below the top 20 % (outside every budget of the capacity curve), the background rate of visible problems.
- **Sample:** 100 from T and 50 from C, one report per patient over pilot and sample, seed 20261105, shuffled into one reading order, sealed in `results/audit_wp6_seal.json` (sample hash, guideline hash, queue, sizes) and committed before any report is read. Minimum if reading time runs short: the first 60 T and 30 C items in reading order; stated in the summary. With 25 % in T and 8 % in C the difference is about three standard errors; the 95 % interval for T is about ±9 points.
- **Pilot:** 10 reports (5 T, 5 C) outside the sample, read with the draft guideline; nothing from it enters the estimates. The guideline (`docs/audit_wp6_guideline_v1.0.md`, made-up examples only) is then frozen and committed; the draw refuses to run otherwise.
- **Blinding:** the sheet shows item number, exam name and report text only, never the group, score or rank.
- **Labels:** A clear problem a reviewer would ask to correct; B possible problem; N no visible problem; U cannot judge; a type for A and B (laterality, inconsistency, dictation, omission, other). Definitions and decision rules in the guideline.
- **Readers:** one primary reader on all items; a second reader, blind to the first, on a random 30 (kappa for A versus not A). Without a second reader this is a stated limitation. Both are credentialed PhysioNet users.
- **Analysis (fixed now):** share A in T and in C with 95 % Wilson intervals (U excluded from the denominators and counted); the difference T − C with Newcombe's hybrid score interval. Primary: A; secondary: A or B. Rule: the thesis says the queue finds uncorrected problems beyond the background only if the interval of T − C lies above 0; otherwise it reports no evidence that the addendum proxy understates the queue. Corrected precision at 3 % (descriptive): p + (1 − p) × share A in T, with p the queue's measured precision; stricter version with the excess over C only. Wording: "reviewer-judged need for supplementation", never "error rate".
- **Privacy:** sheets, ids, keys and labels stay in `<processed>/audit_wp6/`; the summary holds shares, intervals and counts with 1 to 9 hidden. Whether shares based on fewer than 10 items may be shown in the thesis is the open supervisor question of the decision log (data handling of the audit); until then the summary follows the precedent of `audit_stage1_summary.json` and `audit_stage2_summary.json`.
- **Results:** `results/audit_wp6_summary.json` (`tools/audit_wp6.py analyse`).

## 6p. Cascade: re-ranking the top of the queue (fixed 2026-11-07, before any code or run; branch modelling-behnia)

- **Why:** recall at 3 % depends only on the order at the top of the ranking. The single-stage models learn mostly to separate easy negatives from the rest; a second model trained only on the top zone learns what separates reports with an addendum from high-risk reports without one (hard negatives). Two-stage retrieval and re-ranking is standard in information retrieval and recommender systems.
- **Zone:** for outer fold k, the top 20 % of each fold by the reference B3 score as seen by fold k (cross-fitted pair scores for the training folds, the out-of-fold score for fold k; the same B3 inputs as GBM+text, §6e), so no label of fold k influences which training reports enter the zone. One zone per outer fold, used for all three outcomes.
- **Variants (all fixed now, no tuning beyond the nested GBM selection):**
  - **control:** zone reports ordered by GBM+text; shows the effect of the zone definition alone.
  - **(a) zone TF-IDF:** B3 refitted on the zone reports of the training folds only (same vectorisers, selected B2 inputs and C = 1 as B3; all zone positives plus 25 % of the zone negatives, inverse-probability weights), scoring the zone reports of fold k.
  - **(a+) rank average:** within the zone, the mean of the percentile ranks of (a) and GBM+text.
  - **(b) zone GBM:** GBM+text refitted on the zone reports only (same inputs, the 12 configurations, nested selection with inner fold (k + 1) mod 5).
- **Final ranking:** zone reports of fold k ordered by the variant's score, all ahead of the reports outside the zone, which keep their GBM+text order. Recall, precision and the bootstrap are computed as for every model (P5, P11).
- **Adoption (as §6l):** a variant replaces GBM+text only if its recall at 3 % is at least 1 point higher with a patient-level paired 95 % interval above 0 in at least two of the three outcomes; if several variants qualify, the one with the highest mean recall at 3 % over the three outcomes. The validation split stays untouched and is the independent check of an adopted variant.
- **Where it runs:** code and debug runs (2 % of patients) on a team laptop; the five-fold run on the team machine that holds the B3, cross-fitted B3 and GBM+text checkpoints (`scripts/12_gbm.py --variant text --cascade`). Scores stay on that machine.
- **Output:** `results/models/cascade_cv.json`.
- **Result (2026-11-08, team machine, clean tree, script 1.3.0; `results/models/cascade_cv.json`):** the control reproduces GBM+text (differences at most 0.05 points at every capacity), so the zone definition alone changes nothing. Recall at 3 % (reference / c1 / c3), difference to GBM+text with patient-level paired 95 % interval: (a) +0.23 [−0.12; +0.60] / +0.34 [−0.14; +0.80] / +0.73 [+0.25; +1.21], but at 10 % −0.84 / −0.89 / −0.79 points (intervals below 0); (a+) +0.50 [+0.24; +0.75] / +0.44 [+0.11; +0.77] / +0.70 [+0.36; +1.08], also positive at 5 % and 10 %; (b) −0.22 [−0.50; +0.04] / −0.16 [−0.47; +0.17] / +0.22 [−0.14; +0.62]. No variant reaches +1 point in any outcome → **none adopted; GBM+text stays the reference model**. (a+) is the only variant with an interval above 0 in all three outcomes; it is reported as a consistent but small gain (about half a point) below the pre-specified threshold. Reading: a TF-IDF model trained on the zone alone reorders the top of the zone but loses the broader signal further down; the zone GBM selected very small models (few zone positives per fold). Together with §6l–6l-c, changing either the inputs or the model structure on the GBM side moves recall at 3 % by less than one point; no further experiments of this kind are planned.

## 6q. GBM+text with positive-class reweighting (train CV only)

Decided 2026-11-15, before any run with this option. Tool: `tools/gbm_text_posweight.py` v0.1.0.

**Question.** The official GBM+text trains on all train reports with equal weight, while negatives far outnumber
positives. Does up-weighting positives improve the review queue?

**Design.** One variant only: `scale_pos_weight = 10` for all three outcomes, added to each of the 12
configurations. Everything else is unchanged: configurations, nested selection (inner recall at 3 %, then AUPRC),
inner fold, trees × 4/3, inputs, folds and the cross-fitted B3 score. This is reweighting, not oversampling: no row
is repeated.

**Comparison.** Paired patient bootstrap on the same folds and draws against the official GBM+text (loaded from
its checkpoints), also against B3 and B1.

**Decision.** The rule of 6l: recall at 3 % higher by at least 1 point with the paired 95 % CI above 0 in at least
2 of the 3 outcomes.
- If met: the weighted model enters the selection on validation as an additional candidate. GBM+text stays a
  candidate; neither replaces the other on train CV, and the validation rule decides.
- Otherwise: the weighted model is not carried forward.
The main B3+ENC fusion is not affected. Results at 5 % and 10 % are descriptive.

**Limitations fixed in advance.**
- The result evaluates the weight 10 only; it does not show that 10 is the best value.
- The number of trees is chosen by early stopping on unweighted log-loss, which is sensitive to the inflated
  probabilities of the weighted model. The number of trees and the inner recall at 3 % per fold are reported next
  to those of the official run, descriptively.
- The weighted scores are not calibrated probabilities.

**Priority.** The final refit and the selection on validation come first; this run must not delay them.

**Amendment (2026-11-15, before the rerun).** The first run (tool v0.1.0) was not a valid test: early stopping kept
1 tree in every fold completed. Training used `scale_pos_weight = 10`, but the trees were stopped on the unweighted
log-loss of the inner fold, which rises from the first tree because the weighted model's probabilities are
inflated. This was the limitation listed above, seen through the pre-specified diagnostic (trees per fold). No
comparison with GBM+text from that run is used, and its results file is not committed.
Corrected design (tool v0.2.0): the early-stopping log-loss is weighted like the training loss (positives × 10,
`eval_sample_weight`), only for fits with `scale_pos_weight`; the official runs are unchanged. Everything else
stays as decided: the weight 10, the 12 configurations, selection by inner recall at 3 % then AUPRC, the
comparison and the decision rule. The rerun has its own checkpoint folder. The trees per fold are still reported
descriptively.

**Result (2026-11-15; train CV only; tool v0.2.0).** The rule was not met: at recall@3%, the paired differences
against the official GBM+text were −0.04 [−0.30; 0.19] (reference), −0.04 [−0.35; 0.23] (C1) and
−0.26 [−0.65; 0.06] (C3); no outcome reached +1 point and every interval includes 0 (no clear difference). The
weighted model is not carried forward and GBM+text is kept. Descriptively, recall at 5 % and 10 % and the AUPRC
were within about 0.1 point or slightly lower. Early stopping worked as amended: 39 to 316 trees per fold (median
235). The result concerns the weight 10 with this design only.


## 6r. Stacked fusion of B3 and ENC (train CV only)

Decided 2026-11-16, before any code or run. Tool: `tools/fusion_stacking.py` v0.1.0 (to be written after this entry).

**Status.** Designed after the results of 6i-c were known (the 50/50 fusion ties with ENC at 3 % and is ahead at 10 %; ENC loses ground to B3 on truncated reports). It is therefore not independent of the train-CV results; validation is the independent check.

**Question.** Does a fusion with learned weights, which may trust B3 more on truncated reports, beat ENC alone?

**Design.** One variant, no tuning.
- Inputs per report and outcome: r_B3 and r_ENC, the within-fold rank percentiles of the B3 score and of the ENC score (run `…76a8a3eee794_full`), u = (average rank − 0.5) / n, transformed to −ln(1 − u) so that the top of the queue is spread out; t = 1 if the report has more than 510 tokens (as in 6i), else 0; and the products t × r_B3 and t × r_ENC.
- Model: logistic regression with intercept on these five inputs, L2 with C = 1,000 (effectively unregularised), lbfgs, no class weights, one model per outcome.
- Cross-fitting: for outer fold k the model is fitted on the reports of the other four folds, with their out-of-fold scores and labels, and scores fold k. No label of fold k enters the fit.
- Queue, recall and bootstrap as for every model (P5, P11).

**Comparison.** Paired patient bootstrap on the same draws: Stacking − ENC, Stacking − Fusion 50/50, Stacking − B3, Stacking − GBM+text, at 3, 5 and 10 %, three outcomes. The fitted coefficients per fold are reported.

**Decision (section 3 and P4).**
- Stacking is kept as a FUS candidate only if Stacking − ENC at 3 %, reference, has a 95 % CI entirely above 0. Otherwise ENC stays ahead of FUS and the result is reported.
- It replaces the 50/50 fusion as the reported fusion only if Stacking − Fusion 50/50 at 3 %, reference, has a 95 % CI entirely above 0; otherwise the 50/50 fusion (no fitted parameters) stays.
- Recall at 10 %, reference, is the key secondary and is always reported with its interval. If P4 is amended before the validation protocol is fixed, the same two comparisons are read at the amended capacity; that amendment is recorded separately with its reason.
- No further fusion variant is run before validation.

**Limitations fixed in advance.**
- The out-of-fold scores of the four training folds come from base models that were trained with fold k in their training data, so the fitted weights may be slightly optimistic for fold k.
- Truncation is confounded with report length.
- One variant; the result does not show that this form is the best fusion.

**Priority.** The validation protocol and the final refit come first; this run must not delay them.

**Result (2026-11-16; train CV only; tool v0.1.0, commit f6d9dfc; `results/models/fusion_stacking.json`).** All checks of the tool passed. Recall at 3 / 5 / 10 %, reference: Stacking 45.95 / 51.54 / 61.09; ENC 45.41 / 50.49 / 59.48; Fusion 50/50 45.14 / 50.82 / 60.50; B3 43.63 / 49.22 / 58.61; GBM+text 43.95 / 49.41 / 59.03.
- Stacking − ENC at 3 %: +0.54 [0.22; 0.82] (reference), +0.97 [0.56; 1.33] (C1), +1.45 [0.99; 1.90] (C3); at 10 %: +1.61 [1.23; 1.96], +1.92 [1.46; 2.39], +2.07 [1.57; 2.63]. Higher in 5 of 5 folds in every cell.
- Stacking − Fusion 50/50 at 3 %: +0.81 [0.59; 1.05], +1.14 [0.86; 1.48], +0.88 [0.53; 1.21]; at 10 %: +0.59 [0.33; 0.82], +0.54 [0.22; 0.86], +0.52 [0.19; 0.90].
- Stacking − B3 at 3 %: +2.32 [1.94; 2.72], +3.36 [2.87; 3.90], +3.03 [2.52; 3.52]; Stacking − GBM+text: +2.00 [1.60; 2.35], +2.62 [2.15; 3.10], +2.72 [2.16; 3.19].
- Coefficients (reference, range over folds): x_B3 0.46 to 0.48, x_ENC 0.62 to 0.65, truncated × x_ENC −0.08 to −0.02; under C1 and C3 the weight of ENC falls more on truncated reports (−0.20 to −0.15). The weights are stable across folds.

Decision under the pre-specified rule: both intervals at 3 %, reference, lie above 0, so stacking is kept as the FUS candidate and replaces the 50/50 fusion as the reported fusion. This is a train-CV result under the limitation fixed in advance (the training-fold scores come from base models that saw the held-out fold); the gain over ENC at 3 % is about half a point and is not treated as confirmed. The method is frozen as described above and is confirmed or not on validation. No further fusion variant is run.


## 6s. Encoder with three repetitions of the positives (train CV only)

Decided 2026-11-16, before any run with `--pos-repeat 3`. Tool: `scripts/14_encoder_finetune.py` v0.2.2 (unchanged).

**Question.** Two appearances of each positive improved ENC (6i-c). Does the gain grow, level off or reverse with three?

**Design.** As 6i-c, with `--pos-repeat 3`: every reference positive appears three times per epoch, each with weight 1/3 (total positive weight unchanged). Same seed, data, micro-batch, accumulation and head+tail scoring as the `--pos-repeat 2` run (`…76a8a3eee794_full`). About 9 % more training items and optimiser steps than that run (fold 0: about 169,900 items and 42,500 micro-batches). The test is of this package, not of repeated exposure alone. The run has its own folder and score files.

**Comparison.** Paired patient bootstrap on the same folds (`tools/bootstrap_components.py compare`) against the `--pos-repeat 2` run; B3 and GBM+text are reported alongside.

**Decision.** Adopted only if recall at 3 % is higher than the `--pos-repeat 2` run by at least 1 point with the 95 % CI above 0 in at least 2 of the 3 outcomes. Otherwise the `--pos-repeat 2` run stays and the result is reported as the dose-response of the repetition. Other capacities are descriptive.

**If adopted (amendment to 6r, made before any `--pos-repeat 3` result).** It replaces ENC in the final refit, and the stacked fusion of 6r is recomputed with it: same tool, inputs, model, cross-fitting and rule, read against the new ENC. This is the frozen design applied to a new input, not a further fusion variant. If not adopted, no fusion is computed with it.

**Stop.** This is the last change to the training of this encoder before validation: no `--pos-repeat` above 3 and no change of epochs, learning rate or sampling.

**Limitations fixed in advance.** One run; the bootstrap intervals do not capture run-to-run variation. This is a further comparison on the same train CV, so a small gain may be chance; the 1-point threshold and the validation split guard against that.

**Priority and time limit.** The validation protocol and the final refit come first. If the five folds are not complete by 2026-11-19, 12:00, the run is stopped and reported as tried and stopped.

**Result (2026-11-19; train CV only; run `…713241f896c6_full`).** All five folds were completed on 2026-11-19, before the time limit. The adoption rule was not met: at recall@3 %, ENC with `--pos-repeat 3` minus ENC with `--pos-repeat 2` was −0.04 [−0.36; 0.29] (reference), +0.01 [−0.42; 0.44] (C1) and −0.03 [−0.48; 0.44] (C3); no outcome reached +1 point, every interval includes 0, and the `--pos-repeat 3` run was higher in 2, 3 and 1 of 5 folds. At 5 % and 10 % (descriptive) the differences lie between −0.20 and +0.12 points, with intervals around 0. Recall at 3 % (reference / C1 / C3) was 45.37 / 31.79 / 25.63 with `--pos-repeat 3` and 45.41 / 31.78 / 25.66 with `--pos-repeat 2`. Against the simpler families the two runs behave alike: ENC − B3 at 3 % +1.74 [1.29; 2.21], +2.41 [1.81; 3.00], +1.55 [0.93; 2.19]; ENC − GBM+text +1.42 [0.96; 1.88], +1.67 [1.10; 2.26], +1.24 [0.59; 1.87]. The `--pos-repeat 2` run stays as ENC and the stacked fusion of 6r is not recomputed. Read as a dose-response, a third repetition adds nothing measurable over two. One run per setting; the bootstrap intervals do not capture run-to-run variation. As stated under **Stop**, this closes the training of this encoder before validation.

## 6t. Validation selection at 10 %, adoption check and fairness guard (amendment to P4, §5 and the adoption rule)

Decided 2026-11-20, before any validation label was read. Tool: `scripts/20_validation_evaluation.py` v0.1.0, tests in `tests/test_validation_evaluation.py`. A train-only dry run of the tool reproduces the committed CV recall of B3, GBM+text, ENC and Stacking within 0.01 points.

**Candidates.** B3, GBM+text, ENC (`--pos-repeat 2`) and Stacking (6r), in this order of complexity, with the final fits recorded in the decision log (scripts 16 to 19). B1 is not evaluated on validation. The fixed 50/50 fusion of B3 and ENC (mean of rank percentiles within validation, no training) is reported for description only; it takes part in no selection, adoption or guard step.

**Selection.** Primary metric: recall at 10 % review capacity, reference outcome. Start with B3; each more complex candidate, in the order above, replaces the current one only if the 95 % interval of (candidate − current) lies entirely above 0. This is a conservative rule that favours the simpler model; it is not a correction for multiple comparisons and gives no global control of the error rate. For the validation selection it replaces the clause of §3 "FUS is kept only if it beats its best component": Stacking is compared with the candidate selected so far, not separately with its components. The clause of §3 is a train-CV stopping rule and was met in 6r (Stacking − ENC +0.54 [0.22; 0.82] at 3 %, +1.61 [1.23; 1.96] at 10 %, reference). Consequence: if ENC does not clearly beat B3 but Stacking does, Stacking is selected without a direct test against ENC.

**All pairs.** The paired difference of every pair of candidates (and of the 50/50 fusion) is reported for all outcomes and capacities. These comparisons are descriptive: they select nothing and no claim of simultaneous significance is made.

**Metric definitions.** Queue = all validation reports ranked by score, k = capacity × n with a fractional last report, ties broken by a seeded key (global seed, P9; validation has no fold). Paired patient-level bootstrap, 1,000 draws, the same draws for every candidate and group, percentile 95 % intervals (P11). Recall at 3 % and 5 %, C1, C3 and AUPRC are reported for every candidate in every round as secondary results and never select. AUPRC is a point estimate (scikit-learn average precision on the original scores).

**Adoption check.** The rule of 6i B / 6l (recall at 3 % at least 1 point higher than B3 with the paired 95 % CI above 0 in at least 2 of 3 outcomes) is computed and reported for every candidate against B3. It is **not binding** for the validation selection, because the selection metric is now recall at 10 %. Making it binding would need an amendment before round 1 (then a selected candidate that fails it is replaced by B3, and the order is selection, adoption, guard).

**Fairness guard.** As §5 (replaced by this amendment), at 10 % capacity, binding in every round. For the final candidate the paired per-group difference to B3 is always reported (descriptive). The guard makes no statement about clinical or operational readiness.

**Calibration.** Not part of the selection. A separate descriptive step for the selected model only, with an isotonic calibration fitted on train out-of-fold scores. No calibration is fitted on validation labels, because that would change the model that is tested later.

**Reading of 6r at the new capacity.** 6r says that its two comparisons are read at the amended capacity if P4 is amended before the validation protocol is fixed. At 10 %, reference (train CV): Stacking − ENC +1.61 [1.23; 1.96] and Stacking − Fusion 50/50 +0.59 [0.33; 0.82]. Both lie above 0, so Stacking stays the FUS candidate and the reported fusion.

**Disclosure.** P4 is changed after the train-CV results were known. At 10 % Stacking leads ENC by +1.61 points [1.23; 1.96] and the 50/50 fusion leads ENC by +1.02 [0.61; 1.44], whereas at 3 % the 50/50 fusion tied with ENC. The change therefore tends to favour the fusion candidates, and the thesis says so. The reason for moving the **selection** to 10 % is statistical: more positives in the queue, lower variance of the comparison. The capacities themselves are anchored in the literature (3 %: Harvey et al. 2016; 5 %: Reiner 2017; 10 %: Maurer 2021); the literature supports the range, not the choice of 10 % as the selection point. The guard capacity moves with the selection capacity so that the guard assesses the queue that is selected. The adoption rule was written at 3 % and stays as a reported check. No validation or test label has been read. Decisions at 3 % (6i-c, 6s) are not reopened.

**Expected consequences (train CV, reference, 10 %; rough).** ENC − B3 +0.87 [0.35; 1.40] (expected half-width on validation about 1.0); ENC − GBM+text +0.45 [−0.14; 0.99] (about 1.1); Stacking − ENC +1.61 [1.23; 1.96] (about 0.75); Stacking − B3 +2.48 [2.08; 2.88] (about 0.8). Estimates, not results.

**Limitations fixed in advance.** The guard has low power for small groups and is not assessed below 100 positives. Validation intervals are about twice as wide as in CV. The selection is on the same labels as the intervals.


## 6u. Validation in logged rounds, closure and test rule (amendment to §2, §3 and P10)

Decided 2026-11-20, before any validation label was read.

**Reason.** §2 allowed one validation look per family. Validation is used in a bounded number of logged rounds, while the test is run once.

**Phase A (done, no labels).** The four final fits and their validation scores are recorded in the decision log (rows of 2026-11-19 and 2026-11-20; scripts `16_encoder_final.py` to `19_stacking_final.py`). Tree models follow rule A, decided 2026-11-19 before any validation result: per outcome the configuration chosen by most of the five outer CV folds, trees = median of `trees_full` x 5/4. Nothing in phase A is changed here.

**R1. Metric.** That of §6t, fixed for all rounds.

**R2. Round 1.** Planned, with the four candidates of phase A. Its result is the provisional selection.

**R3. What a later round may change.** Only the replacement of a candidate by a new one that meets all three conditions: (a) an amendment committed before the round; (b) developed and accepted on train CV only, with an acceptance rule fixed before it is run (like 6s); (c) no round-1 validation result is used in any modelling decision (a procedural rule that code cannot enforce). A new encoder replaces ENC and Stacking is recomputed with the frozen design of 6r, so the selection stays at four candidates. Validation labels are never used to fit a model, a weight or a threshold.

**R4. Budget.** At most 3 rounds in total (hard limit in the script). A round after the first needs `--reason` naming the amended change or a documented technical incident. No calendar deadline; the limits are event-based.

**R5. Logging.** Each round writes `results/validation/validation_round<N>.json`, never overwritten. No evaluation against validation labels happens outside a logged round.

**R6. Closure.** `--close-validation` declares the last logged round final, writes `results/validation/validation_closed.json` (decision and candidates) and stops later rounds. Validation must be closed before the test run.

**R7. Reporting.** All rounds are reported. Round-1 numbers of existing models stay valid. After a re-selection on the same labels the validation estimate of the final model is optimistic and is described as such; a round 2 is flagged as adaptive. The test gives the clean estimate.

**Test rule.** One run, after validation is closed, on saved models; nothing changes after seeing it and it is not re-run. Models: the chosen model (primary); B3 as the mandatory paired comparator; and descriptive models declared at closure, including the base encoder and, if one was adopted, the new encoder. The test never chooses a model.

**Disclosure.** All train-CV results were known when this rule was written; a protocol rule is changed after CV results. No validation or test label has been read.


## 6v. Descriptive analyses of the selected model on validation, later on test (amendment to §5, §6f, §6n and R5)

Decided 2026-11-22, after validation round 1 and before any of these analyses was run. Tool: `scripts/21_validation_analyses.py` v0.1.0, pure functions in `src/addenda/models/validation_analyses.py`, tests in `tests/test_validation_analyses.py`.

**Reason.** The draft needs a complete out-of-sample account of the selected model: fairness as planned in the analysis specification (section 10), the sensitivity analyses of §6f that need no refit, the capacity curves of §6n and the comparison with B1 that the hypothesis P1 is about. §6t evaluated four candidates only for the selection and the fairness guard; B1 was not evaluated on validation.

**Amendment to R5.** R5 allowed no evaluation against validation labels outside a logged round. These analyses read the validation labels but are **descriptive only**: they choose no model, weight, threshold or capacity, they cannot change the decision of a round, and they describe the model that the round selected. Each run writes `results/validation/validation_analyses_round<N>.json` for one logged round and is never overwritten. If a later round selects another model, the analyses are run again for that round; both files are reported. The procedural rule R3 (c) applies to them as to the round itself: no result of these analyses is used in any modelling decision. In particular, the design and the train-CV acceptance rule of any new encoder (R3) use no result of these analyses; they are fixed in an amendment that cites only train-CV results. These analyses are run for round 1 while validation is open; this is stated in the thesis.

**Capacity roles (team decision 2026-11-22).** 10 % is the primary review capacity of the thesis, as for the selection (§6t): the hypothesis P1, the fairness analysis and the sensitivity analyses are read at 10 %; 3 % and 5 % are reported throughout as exploratory, and the curves of 1 to 20 % as the robustness check. This replaces the statement of the analysis specification (section 10) that the main comparison on test stays at 3 %. The change was made after the train-CV and validation round-1 results were known; the thesis says so (as §6t).

*Clarification (2026-12-13, 1.9i).* This note adds context to the paragraph above, which is kept unchanged as part of the record. The selection capacity had already moved to 10 % in §6t (1.8t, 2026-11-20), before validation round 1, and §6t already anchored the 10 % capacity in the literature (Maurer 2021). When P1 was moved to 10 % with 1.8w (2026-11-22), no result on which P1 is tested was known: validation round 1 evaluated only the four candidates for the selection and the fairness guard, B1 was not evaluated on validation (§6t, §6v Reason), and the descriptive analyses that include B1 were run only after this decision. The test set was read once, after the closure of validation (§6u, §6aa). On the test set, P1 holds at all three capacities (Stacking − B1, reference: 3 % +16.98 [15.82; 18.39], 5 % +18.18 [16.95; 19.73], 10 % +17.54 [16.08; 19.16]), so the conclusion does not depend on the capacity. No rule and no result changes.

**Content (all on validation, one global queue per model and outcome, P5; paired patient bootstrap with the draws of §6t, P11).**
- **Main table:** recall, precision and lift at 3 / 5 / 10 % for B3, GBM+text, ENC, Stacking, the 50/50 fusion and **B1** (smoothed exam rates, m = 20, learned on all of train); paired differences selected model − B1, B3 − B1, ENC − B1 and selected model − B3; AUROC and AUPRC (point estimates).
- **Capacity curves (§6n):** recall, precision, lift and NNR at 1 to 20 % and the review share needed for 25 / 50 / 75 % recall, with intervals, for every model except the 50/50 fusion.
- **Fairness (analysis specification §10):** for the selected model, B3 and B1, per level of sex, age band, race, insurance, marital status and language: recall, precision and selection rate at 3 / 5 / 10 % under all three outcomes; gap to the overall recall and to the largest informative level, with intervals; recall difference of the selected model to B3 and to B1; AUROC / AUPRC within the level. For all reports and for reports with a linked stay only. Levels with fewer than 100 positives are not reported, 100 to 299 are indicative, 300 or more are interpreted. The binding guard of §6t is unchanged; this is its descriptive complement.
- **S5-A (stability over time and modality):** the same per-level table for the anchor-year group and the modality group (P3 names both as sensitivity). This is **not** the temporal validation S5 of §6f (train on early periods, evaluate on late ones), which needs a refit of every base model including the encoder; S5 itself is reported as not done for the draft (limitation).
- **S6:** the short reports (fewer than 20 words, decision C2) removed from the evaluation set and the queue rebuilt on the remaining reports.
- **S7:** negatives with an inline addendum block counted as positives under every outcome (plain header of rule C1 found on the raw text, or "Addendum" + dash in the cleaned text, tier T1 of §6g).
- **S11:** c3b labels (§6h); the selected model and B3 with their c3 scores, B1 with the exam rates of c3b learned on train.
- **S10:** net benefit per 100 reports at 1 to 20 % for cost weights 0.01, 0.02, 0.05, 0.1 and 0.2 (cost of a review without an addendum relative to the benefit of an addendum found), against B1, random review and reviewing everything; the best capacity per weight; the paired difference to B1 at 3 / 5 / 10 %.
- **Calibration (descriptive, for the selected model only):** isotonic regression fitted on the train out-of-fold scores of all five folds, applied to the validation scores; reliability table in ten equal-count bins, Brier score, expected calibration error, calibration in the large, and expected against observed addenda in the queue at 3 / 5 / 10 %. No calibration is fitted on validation labels. Calibration does not change the ranking, so no recall changes.

**Dry run.** `--dry-run` runs every analysis on train fold 0 (out-of-fold scores; B1 and the calibration learned on folds 1 to 4) with 20 draws and writes nothing.

**Test.** After closure the same tool runs once on test (`--split test`), on the model named in the closing record, as part of the single test run of §6u; §6f names S6, S7 and S10 as final on test.

**Limitations fixed in advance.** Validation intervals are about twice as wide as in CV; the per-group intervals are wider still. The selected model was chosen on the same validation labels, so its validation figures are slightly optimistic (R7). Group comparisons describe the queue, not causes; age, sex and race are not model inputs, but the text can encode them. The calibration is fitted on cross-fitted scores of the training folds; the final fit on all of train may be scaled slightly differently, which the reliability table shows.


## 6w. Replacement encoder: radiology encoder first, long-context encoder second (amendment under §6u R3)

Decided 2026-11-26, before any run of a new encoder. The design cites only train-CV results; no result of validation round 1 (§6t) or of the descriptive analyses (§6v) is used (R3 (c), 1.8x).

**Aim.** Test whether another pretrained encoder improves the selected system. Two properties of ENC motivate it: its pretraining on general clinical notes, with radiology reports a minority (step 1), and the truncation at 510 tokens, which affects 15.2 % of training reports and 34.1 % of the reference positives (§6i, step 2).

**Sequence (fixed).** Step 1: RadBERT. Step 2: a general long-context encoder (ModernBERT-base), specified in its own amendment before its first run and compared with the encoder in force after step 1. No other encoder is tested before validation closes. Clinical encoders pretrained on MIMIC-IV notes are excluded, because their pretraining may contain the reports of our validation and test splits.

**Step 1 candidate.** `UCSD-VA-health/RadBERT-RoBERTa-4m`, hub revision 7162dace6aaa3fe2a51b95ab086d03b99b8c6aa7: RoBERTa-base further pretrained on 4.42 million radiology reports of the US Veterans Affairs health system (Yan et al. 2022). No MIMIC data in its pretraining, so the risk of known overlap with our reports is low.

**Recipe.** As ENC (`scripts/14_encoder_finetune.py`, `--pos-repeat 2`, runbook): the same cohort, folds and order (hash checks), training sample (all reference positives and 10 % of the negatives, inverse-probability weights), one model with three outputs and weighted binary cross-entropy, one epoch, 16 reports per optimiser step, AdamW (learning rate 2e-5, weight decay 0.01), 10 % linear warm-up then linear decay, gradient clipping 1.0, 32-bit precision, the same torch and transformers versions. Nothing is tuned. Changes that follow from the base model only:
- its own tokenizer, special tokens and padding token; the attention mask is built from the tokenizer's values;
- the full report is tokenised once without special tokens; reports with more than 510 content tokens keep the first 128 and the last 382; the tokenizer adds the special tokens (`build_inputs_with_special_tokens`);
- classification head: the head of `AutoModelForSequenceClassification` for the base model, as ENC (for RoBERTa a dense layer and an output layer on the first token); the script checks that only the head is newly initialised.
The default path of the script is unchanged; a regression test on a fixed sample checks that token ids, attention masks, the truncation flag, the settings key and the output paths equal those of the previous version.

**Truncation flag.** Recomputed with the RadBERT tokenizer (more than 510 content tokens) and reported as the share of all and of positive training reports. In the stacked fusion with RadBERT, t is this flag: the frozen design of §6r applied to the new encoder.

**Comparisons (train CV, same folds and bootstrap draws, P11).**
(a) RadBERT − ENC: diagnostic, never decisive.
(b) Stacking' (B3 + RadBERT; same tool, inputs, model, cross-fitting as §6r) − Stacking: decisive.
(c) Stacking' − equal-weight fusion of B3 and RadBERT: reported, as in §6r.
Reported, never decisive: 3 % and 5 % capacity, results by token-length band (§6i-b bands), RadBERT − B3 and − GBM+text.

**Acceptance rule.** RadBERT replaces ENC only if Stacking' − Stacking at recall at 10 % is at least 1 point higher with the paired 95 % CI above 0 in at least 2 of the 3 outcomes (the rule of §6i-c and §6s, at the selection capacity of §6t). The system decides, not the encoder alone: a RadBERT that beats ENC alone but does not improve the stacking is not adopted. Otherwise ENC stays and RadBERT is reported as tested and not adopted.

**If accepted.** Final fit (script 16 with the same option), Stacking' final fit (script 19, frozen design), then validation round 2 under §6t and §6u with B3, GBM+text, the new encoder and Stacking'; the fairness guard is binding; ENC is reported descriptively and declared for the test (§6u, test rule). If step 2 is decided before round 2, a single round 2 covers the encoder in force after both steps; round 3 stays for a technical incident. Round 2 is adaptive and its estimates are described as optimistic (R7).

**Where it runs.** On the designated GPU machine (decision log, T15), which holds the B3 out-of-fold scores needed for Stacking'. Per-report scores stay local.

**Time limit.** If the five folds of step 1 are not complete by 2026-12-08, the run is stopped and reported as tried and stopped; the rule is not changed to fit the time. Step 2 runs only if step 1 is decided by 2026-12-10.

**Limitations fixed in advance.** One run per encoder; the bootstrap intervals do not capture run-to-run variation. The comparison changes the base model, its tokenizer and the truncation flag together, so it tests the package. A second encoder on the same train CV raises the chance of a gain by chance, which the 1-point threshold and the validation round guard against.

**Disclosure.** Designed after validation round 1 was read. The design uses no validation result; this is a procedural rule that code cannot enforce.

**Result (2026-11-29; train CV only; run `…db82039a5c32_full`, `scripts/14_encoder_finetune.py` v0.3.0, `tools/fusion_stacking.py` v0.2.0; `results/models/fusion_stacking_radbert.json`).** All checks of the tool passed, including the reproduction of the 6r result by Stacking (ENC). The acceptance rule is met in all three outcomes: Stacking (B3 + RadBERT) − Stacking (B3 + ENC) at recall at 10 % was +1.25 [0.88; 1.60] (reference), +1.50 [1.00; 1.98] (C1) and +1.81 [1.26; 2.29] (C3), higher in 4 of 5 folds each. Recall at 10 % (reference / C1 / C3): Stacking (RadBERT) 62.34 / 52.60 / 48.29; Stacking (ENC) 61.09 / 51.10 / 46.48. At 3 % (descriptive) the difference was +1.05 / +1.32 / +1.46. Diagnostic: RadBERT − ENC at 10 % +1.73 [1.28; 2.24], +2.20 [1.59; 2.83], +2.49 [1.88; 3.12], higher in 5 of 5 folds in every cell. The RadBERT tokenizer truncates more reports (17.31 % of all, 40.95 % of reference positives, against 15.21 % and 34.12 %). In the stacking with RadBERT the interaction of truncation with the encoder score is close to 0 under the reference outcome (−0.03 to +0.01 across folds) and negative under C1 and C3 (−0.19 to −0.15). Under the rule, RadBERT replaces ENC as the encoder in force. Step 2 (long-context encoder) is compared with it under its own amendment; the final fits (encoder and Stacking' with the frozen design) and validation round 2 (§6u) follow once step 2 is decided, or directly if step 2 is not run. One run per encoder; the intervals do not capture run-to-run variation (two runs of ENC with the same design differed by up to about 0.6 points). Fold 1 resumed from its checkpoint after an interruption (as designed; the dropout seed is reset on resume) and fold 3 restarted from the beginning after an interruption before its first checkpoint; neither changes the design.

## 6x. Three-input stacking and the long-context encoder (step 2 of 6w), before validation round 2 (amendment under §6u R3)

Decided 2026-11-30, before any run of either part. The design cites only train-CV results (6r, 6w); no result of validation round 1 (§6t) or of the descriptive analyses (§6v) is used (R3 (c)). The RadBERT final fit and the Stacking (B3 + RadBERT) final fit are done (decision log, 2026-11-30) and are not changed here.

### A. Stacking of B3, RadBERT and ENC (train CV only; no GPU)

**Question.** RadBERT and ENC differ in pretraining (radiology reports of another health system against clinical notes of the same hospital) and in tokenizer, so part of their errors may differ. Does a stacking that uses both encoders beat the stacking in force, B3 + RadBERT (6w)?

**Design.** The frozen design of §6r with one more score input. Inputs per report and outcome: x_B3, x_RadBERT and x_ENC (within-fold rank percentiles, −ln(1 − u), as §6r; RadBERT run `…db82039a5c32_full`, ENC run `…76a8a3eee794_full`); t = 1 if the report has more than 510 tokens under the RadBERT tokenizer (the flag of the encoder in force, as in 6w); and t × x_B3, t × x_RadBERT, t × x_ENC. Logistic regression with intercept, L2 with C = 1,000, one model per outcome, cross-fitted on the four other folds (§6r). One variant, no tuning. Tool: `tools/fusion_stacking.py` v0.3.0, `--stack3`.

**Checks before any result.** As 6w, and Stacking (B3 + RadBERT) recomputed by the tool reproduces the 6w result at 3 / 5 / 10 %, reference (47.00 / 52.82 / 62.34) within 0.01 points.

**Comparisons (same folds and bootstrap draws, P11).** Decisive: Stacking (B3 + RadBERT + ENC) − Stacking (B3 + RadBERT). Reported, never decisive: the differences to RadBERT, ENC, B3 and GBM+text; 3 % and 5 %; the coefficients per fold.

**Acceptance rule (as 6w).** Accepted only if the decisive difference at recall at 10 % is at least 1 point with the paired 95 % CI above 0 in at least 2 of the 3 outcomes. If accepted, its final fit is computed with `scripts/19_stacking_final.py` extended to three inputs (the same frozen design, the B3, RadBERT and ENC final fits recorded in the decision log), and it replaces Stacking (B3 + RadBERT) as the stacking candidate of validation round 2. Otherwise nothing changes and it is reported as tested and not adopted.

**Limitations fixed in advance.** Designed after the 6w result was known. The two encoder scores are strongly correlated, so the single coefficients may be unstable (they are descriptive; the queue is what is evaluated) and the gain may stay below the threshold. The training-fold scores come from base models that saw the held-out fold (§6r). A further comparison on the same train CV raises the chance of a gain by chance; the 1-point threshold and the validation round guard against that.

**Result (2026-11-30; train CV only; `tools/fusion_stacking.py` v0.3.0, `--stack3`; `results/models/fusion_stacking_stack3.json`).** All checks of the tool passed, including the reproduction of Stacking (B3 + RadBERT) at 47.00 / 52.82 / 62.34 (reference, 3 / 5 / 10 %). The acceptance rule is not met: Stacking (B3 + RadBERT + ENC) − Stacking (B3 + RadBERT) at recall at 10 % was −0.07 [−0.26; 0.14] (reference), +0.12 [−0.07; 0.32] (C1) and −0.10 [−0.26; 0.09] (C3); no outcome reaches +1 point and every interval includes 0. At 3 % (descriptive) the differences were +0.14, +0.03 and −0.08. ENC receives small weights next to RadBERT (x_ENC 0.05 to 0.20 against x_RadBERT 0.46 to 0.62 across folds and outcomes), so its information is largely contained in RadBERT. Not adopted: Stacking (B3 + RadBERT) stays the stacking in force; no three-input final fit is computed.

### B. Step 2 of 6w: BioClinical ModernBERT-base at 2,048 tokens (train CV only)

**Change to 6w.** 6w excluded encoders pretrained on MIMIC-IV notes. The exclusion is lifted for this step: the supervisor stated that the quality of the results is what matters and that pretraining on MIMIC-IV notes is acceptable (meeting of 2026-11-27). Step 2 is specified here, as 6w required, before its first run.

**Candidate.** `thomas-sounack/BioClinical-ModernBERT-base`, hub revision c3648aa87af95837c809e6f0c5f85d08160db437 (Sounack et al. 2025): ModernBERT-base (about 150M parameters, 22 layers, context up to 8,192 tokens) with continued pretraining on a large biomedical and clinical corpus that includes MIMIC-III and MIMIC-IV clinical notes.

**Contamination (disclosure).** MIMIC-IV-Note contains the radiology reports of our validation and test splits, possibly including their addendum text. Pretraining is self-supervised (masked language modelling) and uses none of our labels, but the encoder may have learned patterns from these very reports, so its validation and test estimates may be optimistic in a way the bootstrap does not capture. ENC (Bio_ClinicalBERT) was pretrained on MIMIC-III notes of the same hospital (2001-2012; already a stated limitation); RadBERT saw no MIMIC data. If this encoder is selected, the thesis reports this caveat next to its results and keeps the RadBERT results as a comparison.

**Recipe.** As 6w (`scripts/14_encoder_finetune.py` v0.4.0, `--base-model modernbert --pos-repeat 2`): same cohort, folds, order, training sample, three outputs, loss, one epoch, 16 reports per optimiser step, AdamW, schedule, clipping, 32-bit precision, torch and transformers versions. Changes that follow from the base model or the hardware only:
- input of at most 2,048 tokens: reports with more than 2,046 content tokens keep the first 128 and the last 1,918; the tokenizer's start and end tokens are added;
- classification head of `AutoModelForSequenceClassification` for ModernBERT; the script checks that only the output layer is newly initialised;
- micro-batch 1 or 2 with accumulation 16 or 8 (16 reports per optimiser step, unchanged) and, if memory requires it, gradient checkpointing (the same computation, slower); both are recorded in the settings;
- the attention implementation is the one transformers selects on the GPU machine (flash-attention is not available on Windows); it is printed and recorded in the run log.

**Truncation flag.** More than 2,046 content tokens under the ModernBERT tokenizer, reported as the share of all and of positive training reports. Few reports are expected to exceed it, so t and its interactions in the stacking may be nearly constant and their coefficients unstable; the frozen design is applied unchanged.

**Pilot and go / no-go (fixed now).** A pilot with `--folds 0 --debug-frac 0.01` on the GPU machine measures memory and seconds per 1,000 training reports; debug runs compute no recall. The five folds are started only if (1) training runs without running out of memory (micro-batch 2, then 1, then gradient checkpointing, in this order) and (2) the projected time for the five folds, from the measured speed and the item counts of the RadBERT run, ends before 2026-12-06 23:59. Otherwise step 2 is not run and is reported as not run for lack of compute (one 8 GB GPU), not as a negative result.

**Comparisons (train CV, same folds and draws).** Decisive: Stacking (B3 + ModernBERT) − Stacking (B3 + RadBERT), the frozen design of §6r with the ModernBERT flag. Reported: ModernBERT − RadBERT and − ENC; 3 % and 5 %; results by token-length band.

**Acceptance rule (as 6w).** ModernBERT replaces RadBERT as the encoder in force only if the decisive difference at recall at 10 % is at least 1 point with the paired 95 % CI above 0 in at least 2 of the 3 outcomes. If accepted and part A was accepted, the three-input stacking is recomputed with ModernBERT in place of RadBERT (the same design, the ModernBERT flag) and compared with Stacking (B3 + ModernBERT) by the same rule; the stacking that the rule keeps is the stacking in force. If accepted: final fit (script 16) and stacking final fit (script 19), then validation round 2.

**Time limit.** If the five folds are not complete by 2026-12-07 12:00, the run is stopped and reported as tried and stopped; the rule is not changed to fit the time.

### C. Validation round 2

One round 2 (§6u) after A and B are decided (or B is not run or stopped), planned by 2026-12-09: B3, GBM+text, the encoder in force and the stacking in force, selected by §6t; the fairness guard is binding. The other encoders and stackings evaluated on train CV are reported descriptively on validation and take part in no selection step; they are declared as descriptive models for the test (§6u, test rule). Round 2 is adaptive and its estimates are described as optimistic (R7).

**Disclosure.** Designed after validation round 1 and the 6w result were known. No validation result is used; this is a procedural rule that code cannot enforce.

**6x B result (3 Dec 2026).** ModernBERT CV run 1a068e2da9e4 (BioClinical ModernBERT-base, revision c3648aa8, 2,048 tokens; 0.06 % of reports truncated against 17.31 % with RadBERT). Stacking (B3 + ModernBERT) − Stacking (B3 + RadBERT), recall at 10 %: reference +0.03 [−0.35; 0.45], C1 +0.16 [−0.37; 0.61], C3 +0.43 [−0.05; 0.98]. No outcome reaches +1 point with CI above 0: **not accepted**; RadBERT remains the encoder in force and no ModernBERT final fit is made. Descriptive: ModernBERT alone exceeds RadBERT alone at 10 % (+0.50 / +0.73 / +0.62), but the gain largely disappears inside the stacking, where B3 and the truncation flag already compensate for RadBERT's truncation. Output: `results/models/fusion_stacking_modernbert.json`; log `results/logs/fusion_stacking_modernbert_run.txt`.

**6x E (recorded 3 Dec 2026, after the 6x B result).** Exploratory hypothesis agreed with the supervisor: ModernBERT may be complementary to RadBERT because it reads almost the full report (0.06 % truncated against 17.31 %). Stacking of B3, RadBERT and ModernBERT (frozen design of 6r with one more input, truncation flag of the RadBERT tokenizer, as in 6x A; `tools/fusion_stacking.py` v0.3.2, `--stack3 --third modernbert`) against Stacking (B3 + RadBERT). Same decision rule as 6w: at least +1 point at recall@10 % with CI above 0 in 2 of 3 outcomes. Recorded after 6x B was seen; reported as such. If accepted, ModernBERT needs a final fit and a three-input stacking final fit before validation round 2; otherwise nothing changes.

**6x E result (3 Dec 2026).** Stacking (B3 + RadBERT + ModernBERT) − Stacking (B3 + RadBERT), recall at 10 %: reference +0.44 [0.19; 0.76], C1 +0.66 [0.28; 1.02], C3 +0.55 [0.15; 1.00]; higher in 5 of 5 folds in every cell (3, 5 and 10 %). CI above 0 in all three outcomes, but no outcome reaches +1 point: **not accepted**; Stacking (B3 + RadBERT) remains the stacking in force. Unlike ENC in 6x A (weights 0.05 to 0.20), ModernBERT receives the largest weight (0.37 to 0.48, against RadBERT 0.25 to 0.40 and B3 0.12 to 0.26): the two encoders are complementary, consistent with reading different parts of long reports. Reported as a small, consistent gain below the pre-set practical-relevance threshold; the threshold was not changed. Output: `results/models/fusion_stacking_stack3_modernbert.json`; log `results/logs/fusion_stacking_stack3_modernbert_run.txt`.

## 6y. Post-draft additions: term subgroups, stacking with the exam rate, addendum types, threshold rule (amendment under §6u R3)

Decided 2026-12-03, before any run of the parts below. The designs cite only train-CV results and earlier train-only analyses; no result of validation round 1 (§6t) or of the descriptive analyses (§6v) is used (R3 (c)). Only part B can change the final model. Parts A, C and D select nothing.

### A. Term subgroups of B3 and Reiner-trigger masking (interpretation, train only)

**Question.** The term-weight check of B3 (notebook 05, 5.3) sorts the 100 strongest terms towards an addendum into workflow, exam / technique and a residual group "wording and findings" that carries 68 to 77 % of the weight. Which kinds of language make up the residual, and how much of the lead of B3 over B1 comes from the report-text triggers named by Reiner (2017, 658)?

**Subgroups.** Workflow and exam / technique are assigned first, as in 5.3. Every remaining word term goes to the first subgroup, in this order, whose pattern matches inside the term (case-insensitive): (1) critical findings, `CRITICAL` of `src/addenda/wp8_candidates.py` (N5) without its negation window; (2) hedging, (3) recommendation, (4) technical limitation, (5) communication, (6) clinical correlation, (7) preliminary read, each the F4 pattern of `src/addenda/text_features.py`; (8) laterality, the words left / right (LAT-v1); (9) rest. Subgroups 1 to 4 are the Reiner triggers. Character n-grams form their own group and are not mapped to words. Single words that are only part of a phrase pattern do not match, so subgroup shares are lower bounds. No pattern is changed after the weights are seen.

**Part A1, weight shares.** The fold-0 refit of B3 as in notebook 05, 5.3 (same settings), one per outcome; weight share and number of terms per subgroup among the 100 strongest terms towards an addendum, and among the 500 strongest as robustness. Only aggregates leave the machine; the terms stay local.

**Part A2, S12.** A new sensitivity variant built like S8: the union of the patterns of subgroups 1 to 4 is replaced by a space before vectorising (`src/addenda/models/sensitivity.py`, `scripts/11_baselines.py --sensitivity S12`). B3 with the settings, folds, seeds and negative samples of the main run, three outcomes. Reported: recall at 3 / 5 / 10 % (10 % read first), B3 [S12] − B3 and B3 [S12] − B1 with the paired patient bootstrap (P11), and the share of reports and of positives with at least one masked match. Reading, descriptive: if B3 [S12] keeps a lead over B1 with the interval above 0 at 10 % in all three outcomes, the language signal goes beyond the Reiner triggers; B3 − B3 [S12] shows how much of the lead they carry.

### B. Stacking with the exam rate (train CV; can change the final model)

**Question.** The stacking of §6r uses only the B3 score, the encoder score and the truncation flag. Does the exam rate (B1), the strongest single structured signal, add to it?

**Design.** The frozen design of §6r applied to the stacking in force at the time of the run, with one more input: x_B1, the within-fold rank percentile of the B1 score (−ln(1 − u), as §6r; average ranks for ties). No interaction of x_B1 with the truncation flag. The B1 score of each report is out of fold: the exam rates for fold k are learned on the other folds only (P7, m = 20). Logistic regression with intercept, L2 with C = 1,000, one model per outcome, cross-fitted on the four other folds (§6r). One variant, no tuning.

**Checks before any result.** As §6w and §6x A; the stacking in force is reproduced within 0.01 points at 3 / 5 / 10 %, reference; B1 out-of-fold reproduces `results/models/baselines_cv.json` within 0.01 points.

**Decisive comparison.** Stacking in force + x_B1 − stacking in force, same folds and draws (P11). Reported, never decisive: 3 % and 5 %, the coefficients per fold, the difference to B1.

**Acceptance rule (as §6w).** Accepted only if the decisive difference at recall at 10 % is at least 1 point with the paired 95 % CI above 0 in at least 2 of the 3 outcomes. If accepted, the final fit uses `scripts/19_stacking_final.py` with the same input (B1 learned on all of train, P7) and the stacking with x_B1 replaces the stacking in force in the next validation round. If a later encoder becomes the encoder in force (§6x B), B is recomputed on its stacking under the same rule before that round. Otherwise nothing changes and B is reported as tested and not adopted.

**Interpretation, fixed now.** If B is adopted, the selected model uses the exam type, so selected model − B1 measures the value of the text on top of the exam type; the pure text effect stays B3 − B1 and encoder − B1.

**Limitations fixed in advance.** The training-fold scores come from base models that saw the held-out fold (§6r). B1 has many ties. A further comparison on the same train CV raises the chance of a gain by chance; the 1-point threshold and the validation round guard against that.

**6y B result (3 Dec 2026).** Stacking (B3 + RadBERT) + x_B1 − Stacking (B3 + RadBERT), recall at 10 %: reference −0.03 [−0.17; 0.14], C1 +0.08 [−0.05; 0.25], C3 +0.03 [−0.10; 0.18]; no outcome reaches +1 point: **not accepted**; Stacking (B3 + RadBERT) remains the model in force and no final fit with x_B1 is made. The exam rate receives small weights (0.01 to 0.10, against B3 0.21 to 0.33 and RadBERT 0.53 to 0.72): the exam-type signal is already carried by B3 (exam one-hot). Checks passed, including B1 out of fold against `results/models/baselines_cv.json`. Output: `results/models/fusion_stacking_b1.json`; log `results/logs/fusion_stacking_b1_run.txt`.

### C. Addendum types as an evaluation lens (train CV and test; selects nothing)

Recall per WP0 type (`src/addenda/addendum_types.py`, WP0-types-v0.3) for B1, B3, GBM+text, the encoder in force and the stacking in force; ENC and RadBERT descriptively where their scores exist. 10 % read first, 3 % and 5 % reported. Exploratory outcome **error-type addenda (narrow)**: positives are addenda of primary type correction, dictation or laterality; all other reports are negatives. It describes how well a queue finds this type; it does not define which addenda are relevant for quality assurance. Reported next to the reference outcome, never decisive.

Where: train CV on the out-of-fold scores (`tools/wp0_addendum_types.py types6y`), and the test set once after closure (§6u; `scripts/21_validation_analyses.py --split test`). Validation is not used. Cells < 10 suppressed.

### D. Threshold rule instead of a fixed review share (test only; selects nothing)

On the calibrated scores of the model named in the closing record (isotonic calibration fitted on the train out-of-fold scores, as §6v), for risk thresholds of 1, 2, 3, 5 and 10 %: share of reports reviewed, recall and precision, three outcomes; and the spread of the reviewed share by exam period and by modality. Run once on test after closure, together with S6, S7, S10 and S11 (`scripts/21_validation_analyses.py --split test`; the same tool runs C and D in its train-only dry run). Train CV is not used (the calibration is fitted on the same scores) and validation is not used. A threshold is reported as an operating rule, not as a validated rule.

### E. Not covered here

The design of S5 (temporal validation, §6f) is fixed in its own amendment (§6z).

**Disclosure.** Designed after validation round 1 and the §6w and §6x results were known. No validation result is used; this is a procedural rule that code cannot enforce.

## 6z. S5, temporal validation: design (amendment under §6u R3)

Decided 2026-12-03, before any S5 run and before the test run. S5 is the sensitivity analysis of §6f ("train on early periods, evaluate on late periods"; final candidate; train / test; after the validation selection). It selects nothing.

**Periods.** Exam periods of `addenda.periods` (periods-v1, from `approx_exam_year`, ± 1 year). Early: "<=2010" and "2011-2013". Late: "2014-2016", "2017-2019" and ">=2020". Reports without an approximate exam year are left out. The cut follows the period bins and is not chosen on any result; it puts the template change around 2012–13 inside the early training data.

**Models trained on the early train reports.** B1 (P7, m = 20); B3 with the settings of its final fit (scripts/17, seed SEED + 7); the encoder in force with the training code and settings of its final fit (scripts/14 and 16; the late reports are never in the training sample); the stacking of the closed model, with weights fitted on the early reports of the train out-of-fold scores (ranks within each fold) and applied to the early models' scores (x_B1 included if §6y B was adopted). Limitation fixed now: those out-of-fold scores come from base models trained on all periods.

**Size-matched reference.** B1 and B3 refitted on a seeded random sample of all train reports with an exam period (seed SEED + 9), of the same size as the early training set. It separates the effect of older training data from that of a smaller training set. No size-matched encoder (it would need another GPU fit).

**Evaluation.** The late test reports, once, after the closure of validation and with the single test run. Recall and precision at 3 / 5 / 10 % (10 % read first), three outcomes, paired patient bootstrap (P11). Pairs: early − all periods for B1, B3, the encoder and the stacking (all-period scores: the final models' test scores); early − size-matched for B1 and B3; B3 early − B1 early and stacking early − B3 early. Reading, descriptive: the early − all-period difference is the loss from training on older reports; the size-matched comparison shows how much of it the smaller training set explains; B3 early − B1 early shows whether the lead of the text model holds when the model is trained on the past.

**Timing and fallback.** The early fits may start once the model is closed (they read no test report); the test reports are scored only after closure. If the early encoder fit is not finished in time, S5 is reported for B1 and B3 only and the stacking and encoder rows are named as not done. A rehearsal on train only (early reports of folds 1 to 4, late reports of fold 0) checks the pipeline before the real run and is not reported.

**Code.** `tools/s5_temporal.py` (classic, encoder, evaluate; `--rehearsal`); output `results/test/s5_temporal.json`.

## Block 1: protocol (`docs/modelling_protocol.md`), new section immediately before `## 7. Provenance in every results JSON`

## 6aa. Validation round 2: candidates, one round and closure (amendment under §6u R3)

**Recorded 4 Dec 2026, after validation round 1 and the train-CV results of §6w, §6x and §6y; before any round-2 label is read.**

**Train-CV decisions that fix the candidates.** RadBERT replaced ENC as the encoder in force (§6w). Not adopted, each under the rule of §6w: three-input stacking with ENC (§6x A), ModernBERT as replacement (§6x B), three-input stacking with ModernBERT (§6x E; consistent gain of about +0.5 points at recall@10 %, below the +1 threshold) and the exam rate in the stacking (§6y B).

**Candidates of round 2, in tie-rule order (§6t):**
1. B3 (final fit 308acb8807b1)
2. GBM+text (final fit 13d4659c5991)
3. RadBERT (final fit abf19e48ca06; train CV db82039a5c32)
4. Stacking (B3 + RadBERT) (final fit 7f1a0f767292; frozen design of §6r, RadBERT truncation flag)

**Descriptive only** (reported, never in the selection, the adoption check or the guard): ENC (final fit 4eae0928eea5) and Stacking (B3 + ENC) (final fit 168167e0d1fe), the round-1 candidates; the 50/50 fusion of B3 and RadBERT.

**Rules unchanged.** Selection at recall@10 %, reference outcome, sequential rule of §6t; adoption check reported, not binding; fairness guard binding (§5); 1,000 paired patient-level draws, seed 20261021. Recall over rounds is optimistic (R7).

**One round 2, then closure.** This replaces the plan of §6x D ("round 2 now, round 3 only if ModernBERT is accepted"): ModernBERT was not accepted, so round 2 is the last planned round. Round 3 stays in the budget only for a documented technical incident in round 2 (for example a wrong score file or a code error), never for a new or changed candidate. After round 2 the validation is closed (`--close-validation`); the closing step declares the models of the single test run (§6u test rule): the final model, B3 as paired comparator, and the descriptive models.

**Encoder text input (P12).** P12 fixed the section input (IMPRESSION, then FINDINGS, then full text) for the encoder, with the truncated full text as S4. All encoder runs (ENC, RadBERT, ModernBERT) use the head and tail of the full text instead (decision log, 24 Oct). The section-input variant was not run; it is reported as a limitation.

**Checks before the test.** The rehearsals of the new test-side code passed on train only: `scripts/21_validation_analyses.py --dry-run` (including the threshold rule of §6y D and the addendum types of §6y C) and `tools/s5_temporal.py classic --rehearsal` and `evaluate --rehearsal` (fallback to B1 and B3 without an early encoder).

**Code.** `scripts/20_validation_evaluation.py` v0.2.0 (round-2 candidates and descriptive models; a real round needs 1.9h in the committed protocol; the dry run reproduces the committed CV recall of RadBERT and Stacking (B3 + RadBERT) from `results/models/fusion_stacking_radbert.json`), `scripts/21_validation_analyses.py` v0.3.0 (same train out-of-fold scores as script 20; encoder candidate RadBERT), `tests/test_validation_round2.py`.

**Disclosure.** Designed after round 1 and after the train-CV results above were known. No validation result of round 2 is used.

## 7. Provenance in every results JSON

Data tag, code commit, branch, clean working tree (files outside `notebooks/` and `results/`), output of `tools/check_local_data.py` (return code), all `*_version` columns and `provisional` of the loaded files, split salt, fold-assignment hash, seed, outcome, text variant, settings, protocol version. Expected versions: `rules_version` C1-v2.3, `sections_version` C3-v1, `relative_length_version` F1-v1, `text_features_version` F2-F5-v2, `features_version` F6-F7-v1, `provisional` 0. A mismatch stops the run; a dirty tree stops a full run before any model is fitted.

## 8. Code organisation

Logic in `src/addenda/models/` (loader, folds, design, metrics, bootstrap, results writer) with synthetic tests; numbered scripts 11–16 run stages from configs in `configs/models/`; notebooks under `notebooks/modelling/` for prototyping and figures only, committed without outputs. A number reported in the thesis must be reproducible from a script.

## 9. Reporting and privacy

Aggregates only; a rate only if numerator and denominator are ≥ 10; two rates on one denominator only if their difference is ≥ 10 cases. No report text, `note_id` or `subject_id` in results, notebooks with outputs, commits or chats. Per-report scores, the fold file and model weights stay local, also inside the team: they are not exchanged between machines (decision log, task T15). Paired comparisons of models run on different machines use bootstrap components (`tools/bootstrap_components.py`): exact per-fold counts, passed only between team members and never committed; only the rounded differences are. Steps that need several models' scores on the same reports (fusion, final selection, the test run, calibration) run on one designated machine that regenerates the models from the scripts and first reproduces the committed CV results within 0.01 points.

## 10. Change log

| version | date | change |
|---|---|---|
| 0.1 | 2026-10-22 | first draft |
| 1.0 | 2026-10-22 | signed off; model family names (§3); hash-based folds (P6); fractional top-k (P5); missing-value rule (P13); baseline settings incl. drop-one ablation and F7 under c3 (§6); provenance list (§7); code organisation (§8) |
| 1.1 | 2026-10-22 | B3: hashed word 1–2-grams with fold-wise IDF instead of vocabulary-based word + character TF-IDF; the vocabulary-based version ran out of memory on the full training folds (§6) |
| 1.2 | 2026-10-23 | B3: back to vocabulary word + character TF-IDF (v1.0 settings), fitted per fold on all positives plus 10 % of negatives with inverse-probability weights; hashing (v1.1) failed the pre-specified 10 % comparison (§6, P8) |
| 1.3 | 2026-10-23 | sampling check (8.1) failed its rule; design confounded with training size → saturation check on fold 0 (5 / 10 / 20 % negatives) with an equivalence rule: paired bootstrap interval of the recall difference at 3 % within ±1 point (margin = about a tenth of the smallest model gain); earlier thresholds labelled as own choices (§6) |
| 1.3a | 2026-10-23 | 20 % fit infeasible on the hardware (stopped after the agreed limit) → fallback: equivalence rule applied to 10 % vs 5 % on fold 0; if it fails, 15 % vs 10 % (§6) |
| 1.3b | 2026-10-23 | fallback rule not met (c1, c3) → 15 % fit on fold 0 with pre-set outcomes (a) keep 10 %, (b) rerun B3 with 15 %, (c) time limit 3 h → keep 10 %, reported as limited (§6) |
| 1.3c | 2026-10-23 | 15 % on fold 0 exceeded 3 h; replaced (before any result) by 10 % vs 15 % on all five folds on a second laptop, same equivalence rule on pooled recall at 3 %; fold-0 run descriptive only (§6) |
| 1.4 | 2026-10-23 | §6b GBM on structured features: full vs additive variant, fixed settings, 12-configuration budget, nested selection with inner fold (k + 1) mod 5; settings unchanged since before the first full run, sign-off recorded after the run (2026-10-24) |
| 1.4a | 2026-10-24 | GBM tuning-headroom check (GBM notebook chapter 8): Optuna TPE, 40 trials per outcome and fold (12 chapter-4 configurations first), same inner folds; tuned GBM adopted only if recall at 3 % gains ≥ 1 point with paired 95 % CI excluding 0 under ≥ 2 of 3 outcomes; sensitivity check, chapters 4–7 unchanged |
| 1.4b | 2026-10-24 | §6c added: how each model family handles interactions, where each kind is tested (GBM full vs additive done; GBM with text; optional B3 per modality; ENC), and why explicit interaction terms are not used |
| 1.4c | 2026-10-24 | rationale added for five folds (P6) and for the entry rule against B1 (§3); no change to either rule |
| 1.5 | 2026-10-24 | §6d B3 C-tuning approved before the run: C ∈ {0.3, 1, 3}, single-split on the inner fold of fold 0, recall at 3 %, refit only if another C gains ≥ 0.5 points under at least one outcome |
| 1.6 | 2026-10-24 | §6e GBM with text: cross-fitted out-of-fold B3 score and exam rate as inputs (10 pair models), full vs text-separate interaction constraint, 12 configurations of §6b, comparisons with B3 and GBM full |
| 1.6a | 2026-10-25 | §6e rationale added: B3 score instead of word features, cross-fitting against stacking leakage, 10 pair models, known weakness; no change to the design |
| 1.6b | 2026-10-25 | §6e: explanation of the text-separate variant and of the training sample (only B3 models are sampled; the GBM uses all training reports); no change to the design |
| 1.7 | 2026-10-25 | §6f sensitivity analyses: S1–S10 with models, data and timing fixed before any run; S1, S3, S4, S8 now on train CV (B3; S3 with B2 and GBM structured); S5–S7 on the final candidate after the selection; S9 only with a validated type-B rule; S10 decision-curve analysis added; rule for "language signal" (S4, S8) |
| 1.7a | 2026-10-25 | §6: results of the all-folds sampling run under v1.3c (15 % − 10 % within ±1 under all outcomes → 10 % kept; 10 % fits reproduce the committed B3) and of an exploratory 20 % run (+0.25 to +0.30 points, within ±1); no change to any rule or result |
| 1.7b | 2026-10-27 | §6g residual addendum blocks (stage-2 finding): tiers T1–T3, evaluation sets E1–E3, decision on E3 with a 0.5-point margin (documented limitation vs new C1 version); fixed before any count |
| 1.7c | 2026-10-27 | §6g amendment after the counts, before any effect result: T1 / T2 = leakage, decided by the count-based bound (≤ 0.42 points) → documented limitation; T1 also label noise → S7; E3 decisive only under c3 (under reference / c1 it measures announcements) |
| 1.7d | 2026-10-27 | §6g effect result recorded: E3 under c3 −0.14 points, E2 ≤ −0.21 under all outcomes → documented limitation under v1.7c; tool decision field reflects the pre-amendment rule |
| 1.8 | 2026-10-28 | §6h: stage-2 result and scope decision (unchanged) recorded; S11 (c3 without BI-RADS 0 / retrieval markers, post-hoc, evaluation of existing scores) and BM (marker-only baseline) added; §2 test gates stage-2 summary, scope and BCR-3 condition 2 marked done |
| 1.8a | 2026-10-28 | BM added to the model table (§3, reference queue only) and S11 to the sensitivity table (§6f); timing of both fixed in §6h |
| 1.8b | 2026-10-28 | §6h: implementation and results of BM and S11 (official runs); no change to any rule |
| 1.8c | 2026-10-28 | §9: per-report scores are not exchanged between machines; paired comparisons across machines from bootstrap components (`tools/bootstrap_components.py`); multi-model steps on one designated machine with a reproduction check (task T15); no change to any model or result |
| 1.8c-cat | 2026-11-03 | §6j section-aware B3 (B3-sec), branch modelling-catarina: design, feature budget, adoption rule and where it runs, fixed before any code or run |
| 1.8d | 2026-11-03 | §6i: train-CV encoder diagnostic results recorded under the pre-specified rules; windows-pilot trigger met and primary fusion passes its train-CV rule; no rule changed |
| 1.8c-cat2 | 2026-11-04 | §6n capacity curves 1–20 %, NNR, lift, review share needed for 25 / 50 / 75 % recall, AUROC / AUPRC: reporting only, fixed before any curve was computed |
| 1.8c-behnia | 2026-11-05 | §6k WP0 (branch modelling-behnia): types of found and missed addenda as a diagnostic of the official out-of-fold scores, rule check by one reader (82.4 % agreement with rules v0.3, frozen), clarifications during the reading, results and limitations; no change to any model, selection or test rule |
| 1.8d-behnia | 2026-11-05 | §6l WP8 (branch modelling-behnia): candidates N1–N7, leakage rules, data check, pass rule and build fixed before any count |
| 1.8e-behnia | 2026-11-05 | §6l result of round 1 (no candidate passes, no build); §6l-b WP8 round 2: trigger-based candidates T1–T4, discovery (folds 0–1) and confirmation (folds 2–4) of up to three data-driven candidates, condition at the top of the B3 ranking, fixed before any count |
| 1.8c-cat3 | 2026-11-05 | §6n amendment: reproduction tolerance 0.05 points for a model rerun on another machine (B3 rerun reproduces within 0.04); fixed before any text-model curve |
| 1.8c-cat4 | 2026-11-05 | §6o WP6 audit of the queue's false positives: question, queue, groups, sample, blinding, labels, readers, analysis and privacy, fixed before any draw |
| 1.8c-cat5 | 2026-11-05 | §6m laterality flag X2 as a candidate input: ablation in B2 selected and GBM full by the rule of the specification §3.1, fixed before the run |
| 1.8f-behnia | 2026-11-06 | §6l-b result of round 2 (no candidate meets the rule; T3 signal, T1 / T4 lower the rate); §6l-c WP8 build: GBM+text with T1, T3, T4, adoption rule unchanged |
| 1.8g-behnia | 2026-11-06 | §6l-c result: GBM+text with T1, T3, T4 not adopted (differences within ±0.05 points at 3 %); conclusion of WP8 |
| 1.8h-behnia | 2026-11-07 | §6p cascade (re-ranking the top 20 %): zone, variants control / (a) / (a+) / (b), final ranking and adoption fixed before any code or run |
| 1.8i-behnia | 2026-11-08 | §6p result: no variant adopted (largest gain (a+) +0.50 / +0.44 / +0.70 points at 3 %, intervals above 0 but below the +1-point threshold); GBM+text stays the reference model |
| 1.8j | 2026-11-12 | merge of the branches modelling-behnia and modelling-catarina: the section letters clashed, so §6k capacity curves became §6n and §6l WP6 audit became §6o; no change to any content, rule or result |
| 1.8k | 2026-11-12 | merge of the branch afonso-tests: its encoder subsections were numbered 6j and 6k, which clashed with existing sections, so they became §6i-b (windowed scoring pilot) and §6i-c (repeated positives); no change to any content, rule or result |
| 1.8l | 2026-11-14 | §6i-c result recorded under the pre-specified rule: ENC with `--pos-repeat 2` meets the rule against both head+tail runs (recall at 3 %: +1.71 / +2.27 / +2.58 against the original run, +1.86 / +2.18 / +2.26 against the retrained run); it replaces ENC in the fusion recomputation and in the final refit; no rule changed |
| 1.8m | 2026-11-15 | §6q GBM+text with positive-class reweighting (`scale_pos_weight = 10`): design fixed before any run; amendment before the rerun (the first run stopped at 1 tree because early stopping used the unweighted log-loss; corrected to a weighted log-loss, official runs unchanged); result: rule not met (−0.04 / −0.04 / −0.26 points at 3 %, all intervals include 0), GBM+text kept |
| 1.8n | 2026-11-15 | merge of the branch afonso-tests (second): the GBM reweighting section, lettered 6l in that branch, became §6q because 6l is WP8; references updated; no rule changed |
| 1.8o | 2026-11-16 | §6i-c: fusion recomputed with the `--pos-repeat 2` encoder (rule 6i B met against B3: +1.51 / +2.22 / +2.15 at 3 %; tie with ENC alone at 3 %, reference: −0.27 [−0.65; 0.07]; ahead of ENC at 10 %); ENC against B3 and GBM+text recorded; no candidate added or dropped; no rule changed |
| 1.8p | 2026-11-16 | §6r stacked fusion of B3 and ENC: one variant, inputs, cross-fitting, comparison and decision fixed before any code or run |
| 1.8q | 2026-11-16 | §6r result: stacking meets the rule (Stacking − ENC at 3 %, reference, +0.54 [0.22; 0.82]; Stacking − Fusion 50/50 +0.81 [0.59; 1.05]); kept as the FUS candidate, replaces the 50/50 fusion as the reported fusion; train-CV result under the stated limitation, to be confirmed on validation; no rule changed |
| 1.8r | 2026-11-16 | §6s encoder with `--pos-repeat 3`: design, comparison against the `--pos-repeat 2` run, adoption rule, stop rule and time limit fixed before any run; amendment to §6r: if adopted, the stacked fusion is recomputed with the same frozen design |
| 1.8s | 2026-11-19 | §6s result recorded under the pre-specified rule: `--pos-repeat 3` minus `--pos-repeat 2` at recall at 3 % −0.04 / +0.01 / −0.03 points, all intervals include 0; not adopted, `--pos-repeat 2` stays as ENC, stacked fusion of 6r not recomputed; no rule changed |
| 1.8t | 2026-11-20 | §6t validation selection: P4 amended to recall at 10 % (reference) with a sequential tie rule B3 < GBM+text < ENC < Stacking (interval of the difference above 0); adoption rule at 3 % only reported; fairness guard (§5) at 10 %, binding in every round; 50/50 fusion descriptive only; paired differences of all pairs reported; calibration separate, on train out-of-fold scores; 6r read at 10 %; fixed before any validation label was read; tool `scripts/20_validation_evaluation.py` v0.1.0 |
| 1.8u | 2026-11-20 | §6u validation in logged rounds: budget of 3, `--reason` after round 1, replacement (not addition) of a candidate by amendment and train-CV acceptance, closure record, test rule (single run after closure; chosen model, B3 and pre-declared descriptive models); §2 and P10 reworded; no rule changed after seeing validation results |
| 1.8v | 2026-11-20 | §6t and §6u: validation round 1 run and recorded (decision log, `results/validation/validation_round1.json`): Stacking selected (provisional), guard passed, adoption check reported; validation stays open for a new encoder (R3); no rule changed |
| 1.8w | 2026-11-22 | §6v descriptive analyses of the selected model on validation (later on test), read at 10 % as the primary capacity (3 % and 5 % exploratory; P1, fairness and sensitivity analyses included): main table with B1, capacity curves, full fairness analysis of the specification §10, S5-A by period and modality, S6, S7, S11, S10 and a descriptive calibration; amendment to R5 (descriptive analyses of a logged round are allowed, never overwritten, select nothing); S5 itself not done for the draft; fixed before any of these analyses was run |
| 1.8x | 2026-11-23 | §6v: the design and the acceptance rule of a new encoder use no result of the descriptive analyses (R3 (c)), stated explicitly; P1 marked as read at 10 %, §6n marked as superseded for the selection capacity; no rule changed; recorded before the validation run of `scripts/21_validation_analyses.py` |
| 1.8y | 2026-11-26 | §6w replacement encoder under §6u R3: step 1 RadBERT-RoBERTa-4m (fixed revision) with the ENC recipe, its own tokenizer and truncation flag; decisive comparison Stacking' − Stacking at recall at 10 % (+1 point, CI above 0, 2 of 3 outcomes); step 2 long-context encoder declared, specified before its run; MIMIC-IV-pretrained encoders excluded; time limit; fixed before any run |
| 1.8z | 2026-11-29 | §6w result recorded under the pre-specified rule: Stacking (B3 + RadBERT) − Stacking (B3 + ENC) at recall at 10 % +1.25 / +1.50 / +1.81 points, CI above 0 in all three outcomes → RadBERT accepted and replaces ENC as the encoder in force; step 2 is compared with it; final fits and validation round 2 follow once step 2 is decided (§6u); no rule changed |
| 1.9 | 2026-11-30 | §6x before validation round 2: (A) stacking of B3, RadBERT and ENC (frozen design of 6r with a third input, RadBERT truncation flag) against Stacking (B3 + RadBERT), rule of 6w; (B) step 2 of 6w specified: BioClinical ModernBERT-base (fixed revision) at 2,048 tokens, exclusion of MIMIC-IV-pretrained encoders lifted with the supervisor's approval and a contamination disclosure, pilot with go / no-go, same rule against Stacking (B3 + RadBERT), time limit 2026-12-07; (C) one validation round 2 after both, other models descriptive; fixed before any run of either part |
| 1.9a | 2026-11-30 | §6x A result recorded under the pre-specified rule: Stacking (B3 + RadBERT + ENC) − Stacking (B3 + RadBERT) at recall at 10 % −0.07 / +0.12 / −0.10 points, all intervals include 0; not adopted, Stacking (B3 + RadBERT) stays in force; no rule changed |
| 1.9b | 2026-11-30 | §6x D after the pilot of B (micro-batch 2 fits; 412 s per 1,000 training items; about 109 h for five folds, about 6.8 days without night runs) and before the five-fold run: completion date 2026-12-08 23:59 (all of B by 2026-12-10); validation round 2 now with RadBERT and Stacking (B3 + RadBERT), round 3 only if ModernBERT is accepted (last round of the budget); night stops and crash resumes from checkpoints; memory fallback (`tools/encoder_memory_check.py`, `--split-above-tokens`, `--score-batch`; same loss, not in the settings); no rule changed after a result |
| 1.9c | 2026-12-03 | §6y before any of its runs: (A) term subgroups of B3 (F4, N5 and LAT-v1 patterns, fixed order) and S12 (Reiner triggers masked, built like S8); (B) stacking in force + exam rate (x_B1, out-of-fold, rank percentile, no truncation interaction), rule of §6w; (C) recall per WP0 type and the exploratory outcome error-type addenda (narrow), train CV and test; (D) threshold rule on test only; S5 design in its own amendment; no rule changed after a result |
| 1.9d | 2026-12-03 | §6z before any S5 run and before the test run: S5 design (early periods <= 2013 train, late periods >= 2014 test; B1, B3, encoder in force and stacking refitted on early train; size-matched B1 / B3; evaluation once after closure; fallback to B1 / B3); code for §6y C and D on test (scripts/21) and for §6y B final fit (scripts/19 --with-b1) |
| 1.9e | 2026-12-03 | §6x B result recorded under the pre-specified rule: Stacking (B3 + ModernBERT) − Stacking (B3 + RadBERT) at recall at 10 % +0.03 / +0.16 / +0.43 points, none reaches +1; not accepted, RadBERT stays the encoder in force, no ModernBERT final fit; §6x E recorded before its run (exploratory, after 6x B was seen, agreed with the supervisor): Stacking (B3 + RadBERT + ModernBERT) against Stacking (B3 + RadBERT), rule of 6w; `tools/fusion_stacking.py` v0.3.2; no rule changed |
| 1.9f | 2026-12-03 | §6x E result recorded under the pre-specified rule: +0.44 / +0.66 / +0.55 points at recall at 10 %, CI above 0 in all three outcomes, none reaches +1; not adopted, Stacking (B3 + RadBERT) stays in force; reported as a consistent gain below the threshold; no rule changed |
| 1.9g | 2026-12-03 | §6y B result recorded under the pre-specified rule: Stacking (B3 + RadBERT) + x_B1 − Stacking (B3 + RadBERT) at recall at 10 % −0.03 / +0.08 / +0.03 points, all intervals include 0; not adopted, Stacking (B3 + RadBERT) stays the model in force, no final fit with x_B1; no rule changed |
| 1.9h | 2026-12-04 | §6aa: validation round 2 with B3, GBM+text, RadBERT and Stacking (B3 + RadBERT) as candidates (ENC and Stacking (B3 + ENC) descriptive); one round 2, round 3 only for a technical incident, then closure; P12 deviation recorded as a limitation; scripts/20 v0.2.0 and scripts/21 v0.3.0; recorded before any round-2 label is read |
| 1.9i | 2026-12-13 | Clarification to §6v "Capacity roles" (paragraph kept unchanged): selection already at 10 % in 1.8t before validation round 1, with 10 % anchored in the literature in §6t; round 1 evaluated no B1 comparison and the descriptive analyses with B1 ran after the decision, so no result on which P1 is tested was known when P1 moved to 10 % (1.8w); P1 holds at 3, 5 and 10 % on test; no rule and no result changed |
