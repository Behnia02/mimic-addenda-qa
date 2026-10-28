# MIMIC-IV Radiology Addenda — AI-Assisted Prioritization for Quality Review

Master's thesis (Nova SBE, AI in Healthcare). Research question: can the language and exam context of an
original MIMIC-IV radiology report prioritize reports for quality review better than random selection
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

## Repository layout

```
mimic-addenda-qa/
├── config.example.yaml      # template; your config.yaml is gitignored
├── src/addenda/             # reusable code: config, text cleaning (text.py), outcome rules (outcomes.py), features F6/F7 (features.py), exam periods (periods.py), sections (sections.py), text features F2-F5 (text_features.py), relative length F1 (relative_length.py), small-cell helpers (small_cells.py), fairness groups of decision M4 (fairness_groups.py); audit stage 1 (audit_frame.py, audit_analysis.py, audit_readers.py, audit_pilot.py) and stage 2 (audit_markers.py)
├── scripts/                 # pipeline: 01_build_dataset.py, 02_audit_and_split.py, 03_clean_text.py, 04_clean_qa.py, 06_privacy_fairness_checks.py, 07_c1_evidence_counts.py, 08_text_features.py, 09_time_features.py, 10_c3_outcome.py
├── notebooks/exploration/   # outputs stripped on commit, kept locally
├── results/
│   ├── metrics/             # JSON metrics per experiment
│   ├── tables/              # aggregate CSV tables only
│   └── figures/             # PNG/SVG figures
├── tests/                   # tests on synthetic data only
├── tools/                   # setup_dev.py, guard.py; local checks (check_local_data.py, verify_bcr3.py, verify_f6_f7.py, c7_rule_counts.py); manual validation of the section extraction (c3_validation_sample.py, c3_validation_notes.py, c3_findings_cut_count.py, c3_weak_struct_check.py); audit stage 1 (audit_frame_counts.py, audit_draw_sample.py, audit_weight_check.py, audit_pilot.py, audit_split_readers.py, audit_stage1_analysis.py) and stage 2 (audit_stage2.py, audit_stage2_pilot.py); model comparison across machines (bootstrap_components.py)
├── config/                  # modality_map.json (reviewed exam-name mapping)
└── docs/                    # start with docs/document_map.md: which document says what and which one wins
```

Loading paths in code:

```python
from addenda.config import load_config
cfg = load_config()
radiology = cfg.mimic_note / "note" / "radiology.csv.gz"
```
