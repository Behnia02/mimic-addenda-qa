# MIMIC-IV Radiology Addenda — AI-Assisted Prioritization for Quality Review

Master's thesis (Nova SBE, AI in Healthcare). Research question: can the language and exam context of an
original MIMIC-IV radiology report prioritize reports for quality review better than random selection and a queue by examination type
under a fixed review budget, using linked addenda as the outcome?

> **Data rule:** MIMIC data never leaves your laptop. GitHub holds code and aggregate results only.
> This is required by the PhysioNet Data Use Agreement.

---

## Setup (once per person)

**Prerequisites:** your own PhysioNet credentialed access to MIMIC-IV-Note v2.2, plus Git and Python ≥ 3.10.

```bash
git clone <repo-url>
cd mimic-addenda-qa
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
# or with conda:  conda create -n mimic-thesis python=3.11  then  conda activate mimic-thesis
python tools/setup_dev.py
```

Then open `config.yaml` (created for you, never committed) and set your local paths.
**Data must live outside the repo folder**; the config loader refuses paths inside it.

`setup_dev.py` does four things:

1. installs the project and dev tools
2. registers the **nbstripout** git filter
3. installs the **pre-commit leak guard**
4. creates `config.yaml`

If you skip it, the guard will block your first notebook commit and tell you to run it.

---

## How the protection works

| Layer | What it does |
|---|---|
| Data outside the repo | Raw and processed MIMIC files are in folders git never sees (`config.yaml`) |
| `.gitignore` | Ignores data/model formats and folders, in case something lands inside the repo |
| nbstripout filter | Removes notebook outputs **from what git stores**. **Your local notebook keeps its outputs.** |
| Leak guard (`tools/guard.py`, pre-commit) | Checks the staged version of every file and blocks the commit on: data/model files, files > 1 MB, notebooks with outputs, report section headers, MIMIC de-id placeholders (`Dr. ___`), note IDs, long free-text cells in `results/` |
| GitHub Action | Re-runs the guard on every push/PR as a safety net |

**False positive?** For example, a parser that has to contain a section header string: add `guard:allow`
on that line (or in that notebook cell) and say why in the commit message.

**Never** use `git commit --no-verify`. If the guard blocks something you think is fine, ask the team first.

---

## Working rules

1. **Notebooks:** explore freely with full outputs locally. Teammates see the same outputs by pulling and
   re-running, because the pipeline is deterministic.
2. **Sharing results:** write them to `results/` (metrics JSON, aggregate CSV tables, figures) and commit those.
   Aggregates only; never text, never row-level data.
3. **Figures:** no plots that render report text (e.g. word clouds from raw snippets, text examples in plots).
4. **Discussing a case:** share the `note_id` in chat or a PR comment (not in a committed file). Everyone looks
   it up in their own local copy.
5. **AI tools:** never paste MIMIC text into ChatGPT, Claude, or other online LLM services (PhysioNet
   responsible-use policy). Be careful with coding assistants while notebook outputs with report text are visible.
6. **Models:** trained models/vectorizers stay local (`models/` is ignored); they can memorize report text.
7. **Small counts:** avoid reporting very small cell counts in tables.
8. **Scores and checkpoints:** per-report scores, checkpoints and embeddings stay on the machine that made them,
   also inside the team. To compare models run on different machines, exchange bootstrap components
   (`tools/bootstrap_components.py`; team only, never committed). See the decision log (task T15).

### If something leaks anyway

Stop, don't push more commits, and tell the team immediately. A pushed file stays in git history; removing it
requires a history rewrite (`git filter-repo`) and every clone must be re-cloned.

---

## Rebuild and check your local data

Everyone has their own processed folder (`config.yaml`). Its files are only as current as your last run of the pipeline.
After every `git pull` that touches `scripts/` or `src/addenda/`, run:

```bash
python tools/check_local_data.py
```

It reads only version columns, row counts and file dates (never report text), compares your files with the code and
the committed summaries in `results/`, marks each file OK / OUTDATED / MISSING and prints the scripts to re-run, in order.
The pipeline order is 01 → 02 → 03 (R1, then R2) → 04 → 08 (R1, R2, `--compare`) → 09 → 10 (R1, R2).
Afterwards copy `build_summary.json` and `split_summary.json` from the processed folder to `results/`;
`git diff --stat results/` must then be empty, which proves that your data equal the committed ones.

The data used by the models are frozen as the git tag `data-v1.0` (decision log).

---

## Thesis pipeline, in order

Script and file names are cited in the protocol and the decision log, so files are never renamed or moved.

**Data (thesis chapter 4):** 01 build → 02 audit and split → 03 clean text (R1, R2) → 04 cleaning QA → 06 privacy and fairness groups → 07 C1 evidence counts → 08 text features → 09 time features → 10 c3 outcome. There is no script 05.

**Models in cross-validation on the training set (chapters 5 and 6):** 11 baselines (B0–B3, BM, sensitivity analyses) → 12 GBM and GBM+text → 14 encoder fine-tuning (clinical encoder, RadBERT and ModernBERT via `--base-model`) → 15 combine the five folds of the clinical encoder (`results/models/encoder_finetuned_cv.json`) → `tools/fusion_stacking.py` (stacked combination).

**Final fits, validation and test:** 16 encoder final → 17 B3 final → 18 GBM+text final → 19 stacking final → 20 validation rounds → 21 validation and test analyses → 22 single test run. Further result tools: `tools/s5_temporal.py` (temporal validation S5), `tools/capacity_curves.py`, `tools/wp0_addendum_types.py` (addendum types), `tools/encoder_diagnostics.py`.

**Preliminary work, kept for the record:** `13_encoder_embeddings.py` (frozen encoder, Appendix A.10) and `14_encoder_finetune_speed_test.py`.

**Completed checks, kept for the record:** the remaining files in `tools/` (manual audits `audit_*`, section-extraction checks `c3_*`, `verify_*`, `leak_check_c1.py`, `laterality_check.py`, `wp8_*`, `gbm_text_posweight.py`, `encoder_windows.py`, `windows_pilot_analysis.py`, `encoder_memory_check.py`, `x2_ablation.py`, `run_overnight.ps1`). Each is described in the decision log.

---

## Notebooks

Notebooks were used for exploration; every thesis number comes from a script or notebook that writes a file in `results/`.

- **Exploratory analysis:** `03_eda_Combination.ipynb` is the reviewed version; `03_eda_.ipynb` and `03_eda_B.ipynb` are earlier versions (`03_eda_B` is still cited for the period bins). `03b_eda_thesis_values.ipynb` writes the values quoted in chapter 4 (`results/thesis/eda_thesis_values.json`).
- **Baselines and GBM:** `05_baselines_B0_B3.ipynb`, `06_gbm_structured.ipynb`, `07_gbm_text.ipynb`, `08_results_baselines.ipynb`; the two `05b_…` notebooks compare the B3 negative sample (10 % against 15 % and 20 %; decision log, "Share of negatives for B3").
- `notebooks/07_encoder_frozen_eval.ipynb` stays outside `exploration/` because the decision log cites this path.

---

## LLM demo (prototype, thesis Appendix A.13)

Setup and use: see `llm/README.md`.

- Runs only against a local Ollama server on 127.0.0.1. Set `OLLAMA_NO_CLOUD=1` before starting Ollama; the client refuses other hosts and cloud models. Never use an online LLM service with MIMIC text.
- Model: `gemma4:12b`, chosen over `qwen3.5:9b` (decision log, WP7). Neither model is trained or fine-tuned on MIMIC.
- `scripts/24_llm_training_sets.py` draws three sets of 40 reports from the **training split** to develop and choose the prompts. No model is trained on them; "training" refers to the split.
- MIMIC demo cases and all LLM outputs stay under `<processed>/demo/`, outside the repository. Never commit, zip or share them. The 100 MIMIC demo cases are test reports used for display only, never as a thesis result.
- The public demo uses Indiana University reports (Open-i, CC BY-NC-ND 4.0) with an **illustrative** ranking that is not a model result. It is shown only in the thesis presentation.

---

## Repository layout

```
mimic-addenda-qa/
├── config.example.yaml      # template; your config.yaml is gitignored
├── config/                  # modality_map.json (reviewed exam-name mapping)
├── src/addenda/             # reusable code: data build, text cleaning, outcomes, features, audits, addendum types, fairness groups; models/ (model code and settings); demo/ (LLM prompts)
├── scripts/                 # 01–22 thesis pipeline, 23–28 LLM demo (see "Thesis pipeline, in order")
├── tools/                   # setup_dev.py, guard.py, check_local_data.py; result tools and completed checks (see "Thesis pipeline, in order")
├── notebooks/               # exploration/ (outputs stripped on commit, kept locally) and 07_encoder_frozen_eval.ipynb
├── llm/                     # LLM demo app: app/, core/, pipeline/, tests/, docs/, examples/ (synthetic cases only); see llm/README.md
├── results/                 # aggregates only, never text or row-level data
│   ├── *.json               # data build, cleaning, features, audits and checks (thesis chapter 4)
│   ├── models/              # cross-validation results on the training set
│   ├── validation/          # validation rounds 1 and 2
│   ├── test/                # single test run and temporal validation S5
│   ├── logs/                # run logs
│   └── metrics/, tables/, figures/, thesis/   # thesis/: values quoted in chapter 4 (from 03b_eda_thesis_values.ipynb)
├── tests/                   # tests on synthetic data only
└── docs/                    # start with docs/document_map.md: which document says what and which one wins
```

Loading paths in code:

```python
from addenda.config import load_config
cfg = load_config()
radiology = cfg.mimic_note / "note" / "radiology.csv.gz"
```
