# Encoder fine-tuning: runbook for the long runs

Status: PROPOSED design (decision record to follow). Written 25 Oct 2026 by Constança, for the team member who runs the
fine-tuning on the NVIDIA PC. Read it once fully before starting. Questions to Constança or Catarina.

## What this run does

It fine-tunes Bio_ClinicalBERT (revision `d5892b39a4adaed74b92212a44081509db72f87b`) in our grouped 5-fold CV on the
train split. For each fold it trains on the other four folds and scores every report of the held-out fold. The design
is fixed in `scripts/14_encoder_finetune.py` and must not be changed during the run:

- same cohort, row order and folds as the baselines and notebook 07 (the script checks `FOLD_HASH` and `ORDER_HASH`
  and stops if they differ)
- training sample = the B3 sample: all reference positives + negatives with draw < 0.10 (seed `SEED + fold`),
  inverse-probability weights
- one model, three outputs (reference, c1, c3), weighted binary cross-entropy
- R1 text, first 128 + last 382 tokens (as script 13)
- 1 epoch, 16 reports per optimiser step, AdamW lr 2e-5, weight decay 0.01, 10 % linear warm-up then linear decay,
  gradient clipping 1.0, fp32, no tuning

The only free setting is `--micro-batch` (4, 8 or 16). It changes speed and GPU memory, not the design: the optimiser
step always uses the same 16 reports (tested: with dropout off, micro-batch 4 and 16 give the same scores up to
1e-8; with dropout on they differ only through the random dropout masks, like any rerun).

## Data protection (read first)

- You must have your own PhysioNet credentials and the signed DUA for MIMIC-IV v2.2 and MIMIC-IV-Note v2.2. Data
  never moves between laptops; you use your own `processed` folder (data-v1.1).
- Never share or commit report text, note_id, subject_id, per-report scores, embeddings, checkpoints or model weights.
- Everything the scripts write stays in your `processed` folder (outside the repo). Nothing from this run is committed.
- You may share: the console output of the scripts (checks, timings, rounded counts, mean loss), the
  `fold<k>_meta.json` files and the `fold<k>_components.npz` files (aggregate counts for the bootstrap). Share the
  components only inside the team, never publish them: they are not suppressed for counts below 10. The other models
  get components in the same scheme from `tools/bootstrap_components.py` (decision log, task T15).

## 0. Before you start

In your normal project environment, from the repository root:

```
python tools/check_local_data.py
```

It must pass. If it lists re-runs, do them first.

Get the code (branch `encoder`):

```
git fetch origin
git checkout encoder
git pull --ff-only
```

This brings `scripts/14_encoder_finetune.py`, `scripts/14_encoder_finetune_speed_test.py` and this runbook. Do not
edit them: the script records the git commit in every `fold<k>_meta.json`, so the results are tied to the exact
code. If something has to change, tell Constança; the change is committed and you pull it before the next fold.

## 1. A separate environment for torch

We agreed versions: Python 3.12, torch 2.14.1, transformers 5.20.2. Use `uv` (https://docs.astral.sh/uv/) so the
environment does not touch your project environment.

Create it (Linux; on Windows PowerShell the activation is `~\venvs\encoder\Scripts\activate`):

```
uv venv ~/venvs/encoder --python 3.12
source ~/venvs/encoder/bin/activate
```

Install torch 2.14.1 **with CUDA**: take the install command for version 2.14.1 from https://pytorch.org (Get
started, or Previous versions) for your system and CUDA driver, and run it with `uv pip install` instead of
`pip install`. On Windows the plain PyPI torch is CPU-only, so the PyTorch index URL is needed. Then:

```
uv pip install transformers==5.20.2 pandas pyarrow pyyaml
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected: `2.14.1+cuXXX 5.20.2 True <your GPU name>`.

Keep the PC awake for the whole run: Windows: Settings > System > Power > Screen and sleep > Never (plugged in);
Linux: start the long commands with `systemd-inhibit` in front.

## 2. Speed test (about 30 minutes; send the output to the team)

`scripts/14_encoder_finetune_speed_test.py` measures training speed and GPU memory. From the repository root, with
the encoder environment active:

```
python scripts/14_encoder_finetune_speed_test.py --mode synthetic
python scripts/14_encoder_finetune_speed_test.py --mode real --label-col has_addendum
```

The synthetic mode uses no data. The real mode reads a random sample of the training cohort and prints only
timings, memory, token-length medians, shares and large counts. Send both outputs. They tell us the time per fold
and which micro-batch to use: the one with the fewest seconds per 1,000 reports in the real mode that stays well
below the GPU memory.

For reference, Constança's MacBook Air (MPS): about 390 s per 1,000 reports with batch 4, so about 14 h of training
plus 3-5 h of scoring per fold.

## 3. Pilot (about 20 minutes; send the output)

```
python scripts/14_encoder_finetune.py --folds 0 --debug-frac 0.01 --micro-batch 8
```

(use the micro-batch chosen in step 2). Expected, in this order: `cohort OK: 1,604,666 train reports, fold hash
7b4d7ed69a978ca4, order hash 133ff4e0639e`, the run folder, training progress lines, `scoring about ... held-out
reports`, `debug run, evaluation components not computed`, `fold 0: done`.

If it stops with `FOLD_HASH differs`, `ORDER_HASH differs` or `does not have the expected number of reports`, your
processed data are not data-v1.1: stop and tell the team. If it stops with `Versions differ`, fix the environment.

## 4. Full run

```
python scripts/14_encoder_finetune.py --folds 0 1 2 3 4 --micro-batch 8
```

(or only the folds agreed with the team, and the micro-batch from step 2).

- Progress is printed every 250 micro-batches with the time left. A training checkpoint is saved every 2,000
  micro-batches and a scoring checkpoint every few minutes.
- If the run stops (crash, power cut, update), run **the same command** again: finished folds are skipped and the
  current fold resumes from its last checkpoint. Do not change `--micro-batch` or anything else in between.
- Do not run other heavy jobs on the GPU at the same time.
- Each finished fold leaves, in `<processed>/dev_checkpoints/encft_.../`, a `fold<k>_meta.json` and a
  `fold<k>_components.npz`, and in `<processed>/scores/` a parquet with the scores (local only).

## 5. When it is done

Send to the team: the console output, the five `fold<k>_meta.json` files and, to the person who combines the
results, the five `fold<k>_components.npz` files. The components let us compute recall, precision and lift at
3/5/10 % and the paired patient-level bootstrap against B3 (same draws as notebook 07) without moving any
per-report score. Keep the scores parquet files on your PC.

## 6. Replacement encoder (protocol 6w)

Same steps 0 to 5, with `--base-model radbert` on every command (speed test, pilot, full run). The run gets its own folder (the settings key includes the base model). Before the full run: the regression test of the default path passes, and the pilot prints the truncation share of the RadBERT tokenizer. A warning that the classification head is newly initialised is expected; a warning that encoder layers are newly initialised is not: stop and report.

## Troubleshooting

- `CUDA out of memory`: rerun with a smaller `--micro-batch` (same design). If a fold had already started with
  another micro-batch, tell Constança first.
- The run folder name contains a hash of the settings: a new folder means some setting changed.
- Anything printed that looks like report text or an identifier: stop and tell the team (it should never happen).
