#!/usr/bin/env python3
"""Fine-tune Bio_ClinicalBERT in the team's grouped 5-fold CV on the train split, one fold at a time, locally.

Same cohort, row order, folds, training sample and evaluation components as
notebooks/exploration/05_baselines_B0_B3.ipynb (B3) and notebooks/07_encoder_frozen_eval.ipynb.

Design (decision record, fixed before any fine-tuning result):
  - cohort: train split, rule R1, addendum-only reports excluded, df order of notebook 07 (checked by ORDER_HASH)
  - folds: sha256(FOLD_SALT|subject_id) % 5 (checked by FOLD_HASH)
  - training sample per fold = the B3 sample: all reference positives + negatives with
    default_rng(SEED + fold).random(len(df)) < 0.10, inverse-probability weights (10 for the sampled negatives)
  - model: emilyalsentzer/Bio_ClinicalBERT at a fixed revision, one linear head with three logits
    (has_addendum, has_unplanned_addendum, has_unannounced_unplanned_addendum), weighted binary cross-entropy
    averaged over the three outcomes
  - input: text_clean (R1), first 128 + last 382 tokens plus [CLS] and [SEP] (as scripts/13_encoder_embeddings.py)
  - training: 1 epoch, 16 reports per optimiser step (micro-batch 4 x accumulation 4; 8 x 2 or 16 x 1 on a large GPU), AdamW lr 2e-5, weight decay 0.01
    (not on biases and LayerNorm), linear warm-up over 10 % of the optimiser steps then linear decay to 0,
    gradient clipping at 1.0, fp32, no hyperparameter tuning
  - scoring: every report of the held-out fold (three logits)
  - outputs (local only, never committed):
      <processed>/scores/encoder_finetuned_..._fold<k>.parquet   note_id, fold, score_reference, score_c1, score_c3
      <processed>/dev_checkpoints/encft_.../fold<k>_components.npz
          tp, k, P, n at 3/5/10 % per outcome, for the point estimate and for the 1,000 patient-bootstrap draws of
          notebook 07 (same seed and patient order), so folds run on different laptops can be summed without moving
          per-report scores
  - resumable: a training checkpoint about every hour and a scoring checkpoint every few minutes; rerun the same
    command after an interruption.

Usage (repository root, encoder environment active; caffeinate keeps the Mac awake):
    caffeinate -i python scripts/14_encoder_finetune.py --folds 0 --debug-frac 0.01     # pilot (about 15 min)
    caffeinate -i python scripts/14_encoder_finetune.py --folds 0 1 2                   # full run
    python scripts/14_encoder_finetune.py --folds 0 1 2 3 4 --micro-batch 8              # NVIDIA GPU (keep the PC awake)
    python scripts/14_encoder_finetune.py --folds 0 --pos-repeat 2 --base-model modernbert --micro-batch 2 --debug-frac 0.01
        protocol 6x B: BioClinical ModernBERT-base, 2048 tokens (first 128 + last 1,918); --micro-batch 1 or 2 and
        --grad-checkpointing are for a small GPU and change memory and speed only

Privacy: no report text, note_id or subject_id is printed. Output: checks, progress, timings, rounded row counts and
the mean training loss.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from addenda.config import load_config  # noqa: E402
from addenda.text import RULES_VERSION  # noqa: E402

SCRIPT_VERSION = "0.4.1"
DESIGN_VERSION = "ENC-FT-v1"
BASE_MODELS = {   # protocol 6w; the default is ENC and keeps its settings and run key
    "bioclinicalbert": ("emilyalsentzer/Bio_ClinicalBERT", "d5892b39a4adaed74b92212a44081509db72f87b"),
    "radbert": ("UCSD-VA-health/RadBERT-RoBERTa-4m", "7162dace6aaa3fe2a51b95ab086d03b99b8c6aa7"),   # protocol 6w
    "modernbert": ("thomas-sounack/BioClinical-ModernBERT-base", "c3648aa87af95837c809e6f0c5f85d08160db437"),  # 6x B
}
MAX_LENGTHS = {"modernbert": 2048}   # protocol 6x B; every other base model keeps 512 (first 128 + last tokens)
DEFAULT_BASE = "bioclinicalbert"
BASE_MODEL = DEFAULT_BASE
MODEL_NAME, MODEL_REVISION = BASE_MODELS[DEFAULT_BASE]
EXPECTED_VERSIONS = {"torch": "2.14.1", "transformers": "5.20.2"}

# team protocol (notebooks 05 and 07)
FOLD_SALT = "mimic-radiology-addenda-cv-v1"
N_FOLDS = 5
SEED = 20261021
CAPACITIES = (0.03, 0.05, 0.10)
N_BOOT = 1000
OUTCOMES = ("has_addendum", "has_unplanned_addendum", "has_unannounced_unplanned_addendum")
LABELS = ("reference", "c1", "c3")
NEG_FRAC = 0.10                      # B3_NEG_FRAC
N_TRAIN_COHORT = 1_604_666
FOLD_HASH_PREFIX = "7b4d7ed69a978ca4"
ORDER_HASH_PREFIX = "133ff4e0639e"

# fine-tuning design
MAX_LENGTH = 512
HEAD_TOKENS = 128
EFFECTIVE_BATCH = 16                 # reports per optimiser step (fixed by the design)
MICRO_BATCH = 4                      # reports per forward pass; --micro-batch 8 or 16 on a large GPU gives the same
ACCUMULATION = 4                     # optimiser steps on the same reports (EFFECTIVE_BATCH = MICRO_BATCH x ACCUMULATION)
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_SHARE = 0.10
CLIP_NORM = 1.0
SCORE_BATCH = 32                     # reports per scoring forward pass; 8 for inputs longer than 512 (memory only)
TEXT_BATCH = 10_000
CKPT_EVERY = 2_000                   # micro-batches between training checkpoints; a multiple of every accumulation (1-16)
CKPT_EVERY_DEBUG = 100
SCORE_SAVE_EVERY = 5                 # text batches between scoring checkpoints
LOG_EVERY = 250

SETTINGS = {"design": DESIGN_VERSION, "model": MODEL_NAME, "revision": MODEL_REVISION, "seed": SEED,
            "fold_salt": FOLD_SALT, "n_folds": N_FOLDS, "neg_frac": NEG_FRAC, "outcomes": list(OUTCOMES),
            "max_length": MAX_LENGTH, "head_tokens": HEAD_TOKENS, "epochs": 1, "effective_batch": EFFECTIVE_BATCH,
            "micro_batch": MICRO_BATCH, "accumulation": ACCUMULATION, "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "warmup_share": WARMUP_SHARE, "clip_norm": CLIP_NORM, "dtype": "float32", "text": "text_clean (R1)",
            "n_boot": N_BOOT, "capacities": list(CAPACITIES)}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)), help="folds to run on this laptop")
    ap.add_argument("--debug-frac", type=float, default=None,
                    help="pilot: random fraction of the training sample and of the held-out fold (outputs get _debug)")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"],
                    help="auto = Apple GPU (MPS) or NVIDIA GPU (CUDA), whichever exists; cpu only for a code test")
    ap.add_argument("--micro-batch", type=int, default=4, choices=[1, 2, 4, 8, 16],
                    help="reports per forward pass; the optimiser step always uses 16 reports, so this only changes "
                         "speed and memory (1 or 2 for long inputs on a small GPU, 8 or 16 on a large GPU)")
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="recompute activations in the backward pass (same computation, less memory, slower); adds "
                         "grad_checkpointing to the settings, so the run gets its own folder (protocol 6x B)")
    ap.add_argument("--keep-weights", action="store_true",
                    help="keep fold<k>_model.pt after scoring (for later inference, e.g. the windows pilot); adds "
                         "keep_weights to the settings, so the run gets its own folder and score files")
    ap.add_argument("--pos-repeat", type=int, default=1, choices=[1, 2, 3],
                    help="each reference positive of the training sample is seen this many times per epoch, with its "
                         "weight divided by the same number (total positive weight unchanged); adds pos_repeat to "
                         "the settings, so the run gets its own folder and score files")
    ap.add_argument("--base-model", default=DEFAULT_BASE, choices=sorted(BASE_MODELS),
                    help="pretrained encoder (protocol 6w); any other than the default adds base_model, model and "
                         "revision to the settings, so the run gets its own folder and score files")
    ap.add_argument("--split-above-tokens", type=int, default=0,
                    help="memory fallback (protocol 6x B, 1.9b): a micro-batch whose padded size (longest report x "
                         "reports) exceeds this number is run one report at a time, with the gradients summed before "
                         "the optimiser step (the same loss); 0 = never. Not part of the settings: the run key and "
                         "folder do not change")
    ap.add_argument("--score-batch", type=int, default=None,
                    help="reports per scoring forward pass (memory only; not part of the settings)")
    ap.add_argument("--allow-other-versions", action="store_true",
                    help=f"run although torch/transformers differ from {EXPECTED_VERSIONS}")
    args = ap.parse_args()
    if any(f not in range(N_FOLDS) for f in args.folds):
        ap.error(f"folds must be between 0 and {N_FOLDS - 1}")
    if args.debug_frac is not None and not 0 < args.debug_frac < 1:
        ap.error("--debug-frac must be between 0 and 1")
    return args


def about(n: int) -> str:
    """Row counts are printed rounded to the nearest thousand."""
    return f"about {int(round(n, -3)):,}"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- cohort, folds, hashes (as notebooks 05 and 07)

def read(path: Path, columns: list[str]) -> pd.DataFrame:
    names = pq.ParquetFile(path).schema_arrow.names
    lacking = [c for c in columns if c not in names]
    if lacking:
        sys.exit(f"{path.name} lacks columns {lacking}")
    return pq.read_table(path, columns=columns).to_pandas()


def build_cohort(processed: Path) -> pd.DataFrame:
    ds = read(processed / "dataset.parquet", ["note_id", "subject_id", "has_addendum", "has_unplanned_addendum"])
    split = read(processed / "subject_split.parquet", ["subject_id", "split"])
    clean = read(processed / "text_clean.parquet", ["note_id", "addendum_only_report", "rules_version", "cleaning_rule"])
    c3 = read(processed / "outcome_c3_R1.parquet", ["note_id", "has_unannounced_unplanned_addendum"])
    for name, frame in (("dataset", ds), ("clean", clean), ("c3", c3)):
        if not frame["note_id"].is_unique or len(frame) != len(ds):
            sys.exit(f"{name}: duplicate note_id or a different number of reports than the dataset")
    if set(clean["rules_version"].astype(str)) != {RULES_VERSION} or set(clean["cleaning_rule"].astype(str)) != {"R1"}:
        sys.exit(f"text_clean.parquet is not {RULES_VERSION} / R1. Run tools/check_local_data.py.")
    ds["subject_id"] = ds["subject_id"].astype(str)
    split["subject_id"] = split["subject_id"].astype(str)
    df = ds.merge(split, on="subject_id", how="left", validate="many_to_one")
    if df["split"].isna().any():
        sys.exit("Some reports have no split.")
    df = df[df["split"] == "train"].drop(columns="split")
    ids = set(df["note_id"])
    df = df.merge(clean.loc[clean["note_id"].isin(ids), ["note_id", "addendum_only_report"]],
                  on="note_id", how="left", validate="one_to_one")
    df = df.merge(c3.loc[c3["note_id"].isin(ids), ["note_id", "has_unannounced_unplanned_addendum"]],
                  on="note_id", how="left", validate="one_to_one")
    del ds, split, clean, c3
    df = df[df["addendum_only_report"] == 0].drop(columns="addendum_only_report").reset_index(drop=True)
    for outcome in OUTCOMES:
        if not df[outcome].isin([0, 1]).all():
            sys.exit(f"{outcome} is not 0/1 in the train cohort.")
    return df


def fold_of(subject_id: str) -> int:
    digest = hashlib.sha256(f"{FOLD_SALT}|{subject_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % N_FOLDS


class Cohort:
    def __init__(self, processed: Path, debug: bool):
        df = build_cohort(processed)
        subjects = pd.DataFrame({"subject_id": df["subject_id"].unique()})
        subjects["fold"] = subjects["subject_id"].map(fold_of).astype("int8")
        s = subjects.sort_values("subject_id")
        self.fold_hash = sha("\n".join(s["subject_id"] + "|" + s["fold"].astype(str)))
        self.order_hash = sha("\n".join(df["note_id"].astype(str)))
        if len(df) != N_TRAIN_COHORT:
            sys.exit("The train cohort does not have the expected number of reports (data or rule differ).")
        if not self.fold_hash.startswith(FOLD_HASH_PREFIX):
            sys.exit("FOLD_HASH differs from the baselines: folds would not be the team's folds.")
        if not self.order_hash.startswith(ORDER_HASH_PREFIX):
            sys.exit("ORDER_HASH differs from notebook 07: the B3 training sample would not be reproduced.")
        self.n = len(df)
        self.note_id = df["note_id"].astype(str).to_numpy()
        self.fold = df["subject_id"].map(dict(zip(subjects["subject_id"], subjects["fold"]))).to_numpy(dtype=np.int8)
        self.y = df[list(OUTCOMES)].to_numpy(dtype=np.float32)
        self.y_ref = self.y[:, 0]
        code, labels = pd.factorize(df["subject_id"])
        self.subject_code = code.astype(np.int64)
        self.n_subjects = len(labels)
        self.subject_hash = sha("\n".join(map(str, labels)))
        self.position = pd.Series(np.arange(self.n), index=self.note_id)
        self.debug = debug
        del df


# ---------------------------------------------------------------- text and tokens

def truncate_head_tail(ids: list[int]) -> list[int]:
    """As scripts/13_encoder_embeddings.py v0.1.1."""
    budget = MAX_LENGTH - 2
    if len(ids) <= budget:
        return ids
    return ids[:HEAD_TOKENS] + ids[len(ids) - (budget - HEAD_TOKENS):]


def encode(tok, texts: list[str]) -> list[np.ndarray]:
    raw = tok(texts, add_special_tokens=False, truncation=False)["input_ids"]
    cls, sep = tok.cls_token_id, tok.sep_token_id
    return [np.asarray([cls] + truncate_head_tail(r) + [sep], dtype=np.int32) for r in raw]


def stream_tokens(processed: Path, cohort: Cohort, wanted: np.ndarray, tok, skip_before: int = 0):
    """Yield (batch number, df positions, token ids) for the wanted rows, file batch by file batch.
    Text is mapped to df rows by note_id (the file order of text_clean.parquet does not matter)."""
    pf = pq.ParquetFile(processed / "text_clean.parquet")
    for bi, batch in enumerate(pf.iter_batches(batch_size=TEXT_BATCH, columns=["note_id", "text_clean"])):
        if bi < skip_before:
            continue
        part = batch.to_pandas()
        pos = part["note_id"].astype(str).map(cohort.position)
        keep = pos.notna().to_numpy()
        p = pos[keep].to_numpy(dtype=np.int64)
        inside = wanted[p]
        if not inside.any():
            yield bi, np.empty(0, dtype=np.int64), []
            continue
        texts = part.loc[keep, "text_clean"].fillna("").to_numpy(dtype=object)[inside].tolist()
        yield bi, p[inside], encode(tok, texts)
        del part, texts


# ---------------------------------------------------------------- model

class Env:
    def __init__(self, device_name: str, allow_other_versions: bool):
        import torch
        import transformers
        self.torch = torch
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                         "python": platform.python_version()}
        other = {k: v for k, v in EXPECTED_VERSIONS.items() if self.versions[k].split("+")[0] != v}   # +cuXXX is fine
        if other and not allow_other_versions:
            sys.exit(f"Versions differ from the agreed ones {EXPECTED_VERSIONS}: {other}. "
                     "Install the agreed versions or rerun with --allow-other-versions (recorded in the meta file).")
        if device_name == "auto":
            device_name = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else ""
            if not device_name:
                sys.exit("No Apple (MPS) or NVIDIA (CUDA) GPU found. Use --device cpu only for a code test (very slow).")
        if device_name == "mps" and not torch.backends.mps.is_available():
            sys.exit("MPS is not available.")
        if device_name == "cuda" and not torch.cuda.is_available():
            sys.exit("CUDA is not available (is the CUDA build of torch installed?).")
        self.device = torch.device(device_name)
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
        if not self.tok.is_fast:
            sys.exit("A fast tokenizer is needed.")
        self.tok.model_max_length = 10**9
        if (self.tok.num_special_tokens_to_add(pair=False) != 2 or self.tok.pad_token_id is None
                or self.tok.cls_token_id is None or self.tok.sep_token_id is None):
            sys.exit("The tokenizer must add exactly one start and one end token and have a padding token.")

    def new_model(self, seed: int, check_loading: bool = False):
        from transformers import AutoModelForSequenceClassification
        self.torch.manual_seed(seed)
        if check_loading and BASE_MODEL != DEFAULT_BASE:
            model, info = AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME, revision=MODEL_REVISION, num_labels=len(OUTCOMES), output_loading_info=True)
            fresh = [k for k in info["missing_keys"] if not k.startswith("classifier.")]
            if fresh:
                sys.exit(f"{len(fresh)} encoder weights were newly initialised (not only the head): wrong checkpoint.")
            if model.config.max_position_embeddings < MAX_LENGTH:
                sys.exit("The model supports fewer positions than MAX_LENGTH.")
            print(f"model loaded: {type(model).__name__}, attention {getattr(model.config, '_attn_implementation', '?')}, "
                  f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters, max length {MAX_LENGTH}",
                  flush=True)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, revision=MODEL_REVISION,
                                                                       num_labels=len(OUTCOMES))
        if BASE_MODEL != DEFAULT_BASE:
            model = model.float()            # 32-bit precision as in the recipe, whatever dtype the checkpoint has
        return model.to(self.device)

    def sync(self):
        if self.device.type == "mps":
            self.torch.mps.synchronize()
        elif self.device.type == "cuda":
            self.torch.cuda.synchronize()

    def empty_cache(self):
        if self.device.type == "mps":
            self.torch.mps.empty_cache()
        elif self.device.type == "cuda":
            self.torch.cuda.empty_cache()

    def batch(self, arrays: list[np.ndarray]):
        padded = self.tok.pad({"input_ids": [a.tolist() for a in arrays]}, return_tensors="pt")
        return padded["input_ids"].to(self.device), padded["attention_mask"].to(self.device)


def optimiser_and_schedule(torch, model, n_opt_steps: int):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if name.endswith("bias") or "LayerNorm" in name else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                             {"params": no_decay, "weight_decay": 0.0}], lr=LEARNING_RATE)
    warmup = max(1, math.ceil(WARMUP_SHARE * n_opt_steps))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (n_opt_steps - step) / max(1, n_opt_steps - warmup))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


def save_atomic(torch, obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------- training, scoring, components

POS_REPEAT = 1                       # --pos-repeat; 1 = the design ENC-FT-v1 unchanged
GRAD_CHECKPOINTING = False           # --grad-checkpointing (protocol 6x B)
SPLIT_ABOVE_TOKENS = 0               # --split-above-tokens; 0 = never split a micro-batch (memory fallback, 1.9b)


def micro_parts(idx: np.ndarray, lengths: list, split_above: int) -> list:
    """The micro-batch itself, or one part per report if its padded size (longest x reports) exceeds split_above.
    The loss of the parts adds up to the loss of the whole micro-batch (it is a sum over reports / a fixed norm)."""
    if not split_above or len(idx) == 1 or max(lengths) * len(idx) <= split_above:
        return [idx]
    return [idx[i:i + 1] for i in range(len(idx))]


def training_items(sample: np.ndarray, y_ref: np.ndarray, repeat: int) -> np.ndarray:
    """Training sample with every reference positive listed ``repeat`` times (repeat 1: the sample itself)."""
    if repeat == 1:
        return sample
    positives = sample[y_ref[sample] == 1]
    return np.concatenate([sample] + [positives] * (repeat - 1))


def example_weights(y_ref: np.ndarray, repeat: int) -> np.ndarray:
    """Weight per appearance: sampled negatives 1 / NEG_FRAC, positives 1 / repeat (total positive weight 1)."""
    return np.where(y_ref == 1, 1.0 / repeat, 1.0 / NEG_FRAC).astype(np.float32)


def train_fold(fold: int, cohort: Cohort, env: Env, processed: Path, run_dir: Path, debug_frac) -> dict:
    torch = env.torch
    is_test = cohort.fold == fold
    draw = np.random.default_rng(SEED + fold).random(cohort.n)            # as b3_fold in notebook 05
    in_sample = ~is_test & ((cohort.y_ref == 1) | (draw < NEG_FRAC))
    weight = example_weights(cohort.y_ref, POS_REPEAT)
    sample = np.flatnonzero(in_sample)
    if debug_frac:
        sample = np.sort(np.random.default_rng(SEED + 500 + fold).choice(
            sample, size=max(ACCUMULATION, round(debug_frac * len(sample))), replace=False))
    items = training_items(sample, cohort.y_ref, POS_REPEAT)
    order = np.random.default_rng(SEED + 1000 + fold).permutation(items)
    n_micro = math.ceil(len(order) / MICRO_BATCH)
    n_opt = math.ceil(n_micro / ACCUMULATION)
    norm = float(MICRO_BATCH * weight[items].mean())
    ckpt_every = CKPT_EVERY_DEBUG if debug_frac else CKPT_EVERY
    print(f"fold {fold}: training sample {about(len(sample))} reports, {n_micro:,} micro-batches, "
          f"{n_opt:,} optimiser steps")

    wanted = np.zeros(cohort.n, dtype=bool)
    wanted[sample] = True
    tokens = np.empty(cohort.n, dtype=object)
    t0 = time.time()
    for _, pos, ids in stream_tokens(processed, cohort, wanted, env.tok):
        for p, a in zip(pos, ids):
            tokens[p] = a
    if any(tokens[i] is None for i in sample):
        sys.exit("Some reports of the training sample have no text row.")
    print(f"fold {fold}: training text tokenised in {(time.time() - t0) / 60:.1f} min")

    model = env.new_model(SEED + fold, check_loading=True)
    if GRAD_CHECKPOINTING:
        model.gradient_checkpointing_enable()
    opt, sched = optimiser_and_schedule(torch, model, n_opt)
    ckpt = run_dir / f"fold{fold}_train_ckpt.pt"
    start, loss_sum = 0, 0.0
    if ckpt.is_file():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state["n_micro"] != n_micro or state["settings"] != SETTINGS:
            sys.exit(f"{ckpt.name} was made with other settings; move it away to start this fold again.")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start, loss_sum = state["micro"], state["loss_sum"]
        torch.manual_seed(SEED + fold + start)
        print(f"fold {fold}: resuming training after {start:,} of {n_micro:,} micro-batches")
        del state
    model.train()
    opt.zero_grad(set_to_none=True)
    n_split = 0
    t0 = time.time()
    for m in range(start, n_micro):
        idx = order[m * MICRO_BATCH:(m + 1) * MICRO_BATCH]
        parts = micro_parts(idx, [len(tokens[i]) for i in idx], SPLIT_ABOVE_TOKENS)
        n_split += len(parts) > 1
        for part in parts:
            input_ids, mask = env.batch([tokens[i] for i in part])
            logits = model(input_ids=input_ids, attention_mask=mask).logits
            y = torch.from_numpy(cohort.y[part]).to(env.device)
            w = torch.from_numpy(weight[part]).to(env.device)
            per_report = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none").mean(dim=1)
            loss = (w * per_report).sum() / norm
            (loss / ACCUMULATION).backward()
            loss_sum += float(loss.item())
        if (m + 1) % ACCUMULATION == 0 or m + 1 == n_micro:
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        done = m + 1
        if done % LOG_EVERY == 0 or done == n_micro:
            rate = (time.time() - t0) / (done - start)
            print(f"  fold {fold}: {done:,}/{n_micro:,} micro-batches, mean loss {loss_sum / done:.4f}, "
                  f"{rate * 1000 / MICRO_BATCH:.0f} s per 1,000 reports, about {rate * (n_micro - done) / 3600:.1f} h left",
                  flush=True)
        if done % ckpt_every == 0 and done < n_micro:
            save_atomic(torch, {"settings": SETTINGS, "n_micro": n_micro, "micro": done, "loss_sum": loss_sum,
                                "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}, ckpt)
            print(f"  fold {fold}: checkpoint saved", flush=True)
    minutes = (time.time() - t0) / 60
    save_atomic(torch, model.state_dict(), run_dir / f"fold{fold}_model.pt")
    ckpt.unlink(missing_ok=True)
    del model, opt, sched, tokens
    env.empty_cache()
    if SPLIT_ABOVE_TOKENS:
        print(f"fold {fold}: {n_split:,} micro-batches run one report at a time this session "
              f"(padded size above {SPLIT_ABOVE_TOKENS:,} tokens)")
    return {"split_above_tokens": SPLIT_ABOVE_TOKENS, "micro_batches_split_this_session": int(n_split),
            "training_rows": int(len(sample)), "micro_batches": n_micro, "optimiser_steps": n_opt,
            "mean_training_loss": round(loss_sum / n_micro, 5), "training_minutes_this_session": round(minutes, 1)}


def score_fold(fold: int, cohort: Cohort, env: Env, processed: Path, run_dir: Path, debug_frac):
    torch = env.torch
    test_pos = np.flatnonzero(cohort.fold == fold)
    if debug_frac:
        test_pos = np.sort(np.random.default_rng(SEED + 600 + fold).choice(
            test_pos, size=max(SCORE_BATCH, round(debug_frac * len(test_pos))), replace=False))
    wanted = np.zeros(cohort.n, dtype=bool)
    wanted[test_pos] = True
    partial, progress = run_dir / f"fold{fold}_scores_partial.npy", run_dir / f"fold{fold}_scores_progress.json"
    scores = np.full((cohort.n, len(OUTCOMES)), np.nan, dtype=np.float32)
    next_batch = 0
    if partial.is_file() and progress.is_file():
        scores = np.load(partial)
        next_batch = json.loads(progress.read_text())["next_batch"]
        print(f"fold {fold}: resuming scoring at text batch {next_batch}")
    model = env.new_model(SEED + fold)
    model.load_state_dict(torch.load(run_dir / f"fold{fold}_model.pt", map_location="cpu", weights_only=True))
    model.eval()
    print(f"fold {fold}: scoring {about(len(test_pos))} held-out reports")
    t0 = time.time()
    with torch.inference_mode():
        for bi, pos, ids in stream_tokens(processed, cohort, wanted, env.tok, skip_before=next_batch):
            if len(pos):
                lengths = np.array([len(a) for a in ids])
                order = np.argsort(lengths, kind="stable")
                for s in range(0, len(order), SCORE_BATCH):
                    sel = order[s:s + SCORE_BATCH]
                    logits = model(*env.batch([ids[i] for i in sel])).logits
                    scores[pos[sel]] = logits.float().cpu().numpy()
            if (bi + 1) % SCORE_SAVE_EVERY == 0:
                np.save(partial, scores)
                progress.write_text(json.dumps({"next_batch": bi + 1}))
    env.sync()
    out = scores[test_pos]
    if np.isnan(out).any():
        sys.exit("Some held-out reports were not scored (no text row?).")
    if not np.isfinite(out).all():
        sys.exit("Non-finite scores.")
    print(f"fold {fold}: scored in {(time.time() - t0) / 60:.1f} min")
    del model
    return test_pos, out


def rank_order(score, seed):
    """As notebooks 05 and 07: descending score, random tie-break."""
    rng = np.random.default_rng(seed)
    return np.lexsort((rng.random(len(score)), -np.asarray(score, dtype=np.float64)))


def topk_counts(y_sorted, w_sorted):
    """As notebooks 05 and 07."""
    cum_n = np.cumsum(w_sorted, dtype=np.float64)
    cum_tp = np.cumsum(w_sorted * y_sorted, dtype=np.float64)
    n_total = cum_n[-1]
    tp, k = np.empty(len(CAPACITIES)), np.empty(len(CAPACITIES))
    for i, f in enumerate(CAPACITIES):
        k[i] = f * n_total
        j = int(np.searchsorted(cum_n, k[i], side="left"))
        before_n = cum_n[j - 1] if j > 0 else 0.0
        before_tp = cum_tp[j - 1] if j > 0 else 0.0
        tp[i] = before_tp + (k[i] - before_n) * y_sorted[j]
    return tp, k, cum_tp[-1], n_total


def components(fold: int, cohort: Cohort, test_pos: np.ndarray, scores: np.ndarray) -> dict:
    """Point and bootstrap components for this fold. The draws use the patient weights of notebook 07
    (default_rng(SEED), np.bincount(rng.integers(0, N, N))), so they line up across models and laptops."""
    orders = [test_pos[rank_order(scores[:, j], SEED + fold)] for j in range(len(OUTCOMES))]
    out = {"point_tp": np.empty((len(OUTCOMES), len(CAPACITIES))), "point_k": np.empty((len(OUTCOMES), len(CAPACITIES))),
           "point_P": np.empty(len(OUTCOMES)), "point_n": np.empty(len(OUTCOMES)),
           "boot_tp": np.empty((N_BOOT, len(OUTCOMES), len(CAPACITIES))),
           "boot_k": np.empty((N_BOOT, len(OUTCOMES), len(CAPACITIES))),
           "boot_P": np.empty((N_BOOT, len(OUTCOMES))), "boot_n": np.empty((N_BOOT, len(OUTCOMES)))}
    for j, order in enumerate(orders):
        tp, k, p, n = topk_counts(cohort.y[order, j].astype(np.float64), np.ones(len(order)))
        out["point_tp"][j], out["point_k"][j], out["point_P"][j], out["point_n"][j] = tp, k, p, n
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    for b in range(N_BOOT):
        weights = np.bincount(rng.integers(0, cohort.n_subjects, cohort.n_subjects), minlength=cohort.n_subjects)
        for j, order in enumerate(orders):
            tp, k, p, n = topk_counts(cohort.y[order, j].astype(np.float64),
                                      weights[cohort.subject_code[order]].astype(np.float64))
            out["boot_tp"][b, j], out["boot_k"][b, j], out["boot_P"][b, j], out["boot_n"][b, j] = tp, k, p, n
    print(f"fold {fold}: bootstrap components ({N_BOOT:,} draws) in {(time.time() - t0) / 60:.1f} min")
    return out


# ---------------------------------------------------------------- main

def apply_options(micro_batch: int = 4, pos_repeat: int = 1, keep_weights: bool = False,
                  base_model: str = DEFAULT_BASE, grad_checkpointing: bool = False) -> None:
    """Set the run options; without options the settings (and the run key) are those of ENC-FT-v1."""
    global MICRO_BATCH, ACCUMULATION, POS_REPEAT, BASE_MODEL, MODEL_NAME, MODEL_REVISION
    global MAX_LENGTH, SCORE_BATCH, GRAD_CHECKPOINTING
    MICRO_BATCH, ACCUMULATION = micro_batch, EFFECTIVE_BATCH // micro_batch
    SETTINGS.update({"micro_batch": MICRO_BATCH, "accumulation": ACCUMULATION})
    if pos_repeat > 1:
        POS_REPEAT = pos_repeat
        SETTINGS["pos_repeat"] = POS_REPEAT   # only when asked: runs without the flag keep their old run key
    if keep_weights:
        SETTINGS["keep_weights"] = True       # only when asked: runs without the flag keep their old run key
    if base_model != DEFAULT_BASE:
        name, revision = BASE_MODELS[base_model]
        if not revision:
            sys.exit(f"No fixed revision for {base_model}: enter the hub revision of protocol 6w in BASE_MODELS first.")
        BASE_MODEL, MODEL_NAME, MODEL_REVISION = base_model, name, revision
        SETTINGS.update({"base_model": base_model, "model": name, "revision": revision})
        if base_model in MAX_LENGTHS:        # only then: RadBERT keeps its settings and run key
            MAX_LENGTH = MAX_LENGTHS[base_model]
            SCORE_BATCH = 8
            SETTINGS["max_length"] = MAX_LENGTH
    if grad_checkpointing:
        GRAD_CHECKPOINTING = True
        SETTINGS["grad_checkpointing"] = True  # only when asked: runs without the flag keep their old run key


def run_key(debug_frac) -> tuple[dict, str]:
    settings = {**SETTINGS, "debug_frac": debug_frac}
    return settings, sha(json.dumps(settings, sort_keys=True))[:12]


def main() -> int:
    args = parse_args()
    apply_options(args.micro_batch, args.pos_repeat, args.keep_weights, args.base_model, args.grad_checkpointing)
    global SPLIT_ABOVE_TOKENS, SCORE_BATCH
    SPLIT_ABOVE_TOKENS = args.split_above_tokens       # memory only: not in the settings, the run key is unchanged
    if args.score_batch:
        SCORE_BATCH = args.score_batch
    debug = args.debug_frac is not None
    processed = Path(load_config().processed)
    cohort = Cohort(processed, debug)
    print(f"cohort OK: {cohort.n:,} train reports, fold hash {cohort.fold_hash[:16]}, order hash {cohort.order_hash[:12]}")
    env = Env(args.device, args.allow_other_versions)
    settings, key = run_key(args.debug_frac)
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    provenance = {"code_commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                  "script_committed_and_unchanged": git("ls-files", "scripts/14_encoder_finetune.py") != ""
                  and git("status", "--porcelain", "--", "scripts/14_encoder_finetune.py") == ""}
    if not provenance["script_committed_and_unchanged"] and not debug:
        print("Warning: scripts/14_encoder_finetune.py is not committed or has local changes; "
              "the meta files will say so.")
    tag = f"{cohort.fold_hash[:12]}_{cohort.order_hash[:12]}_{key}_{'debug' if debug else 'full'}"
    run_dir = processed / "dev_checkpoints" / f"encft_{tag}"
    scores_dir = processed / "scores"
    run_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)
    if args.keep_weights and any(run_dir.glob("fold*_meta.json")):
        print(f"Note: {run_dir.name} already has finished folds; they are skipped (their weights are kept).")
    print(f"run folder: {run_dir.name} | base model {BASE_MODEL} | folds here: {args.folds} | device {env.device.type} | "
          f"micro-batch {MICRO_BATCH} x accumulation {ACCUMULATION} | "
          f"torch {env.versions['torch']}, transformers {env.versions['transformers']}")

    for fold in args.folds:
        meta_path = run_dir / f"fold{fold}_meta.json"
        if meta_path.is_file():
            print(f"fold {fold}: already complete, skipped")
            continue
        t_fold = time.time()
        info = {}
        train_info = run_dir / f"fold{fold}_train_info.json"
        if not (run_dir / f"fold{fold}_model.pt").is_file():
            train_info.write_text(json.dumps(train_fold(fold, cohort, env, processed, run_dir, args.debug_frac)))
        info.update(json.loads(train_info.read_text()) if train_info.is_file() else {})
        test_pos, scores = score_fold(fold, cohort, env, processed, run_dir, args.debug_frac)

        table = pd.DataFrame({"note_id": cohort.note_id[test_pos], "fold": np.full(len(test_pos), fold, dtype=np.int8),
                              **{f"score_{label}": scores[:, j] for j, label in enumerate(LABELS)}})
        table.to_parquet(scores_dir / f"encoder_finetuned_{tag}_fold{fold}.parquet", index=False)
        del table
        if not debug:
            comp = components(fold, cohort, test_pos, scores)
            np.savez_compressed(run_dir / f"fold{fold}_components.npz", fold=fold, seed=SEED, n_boot=N_BOOT,
                                outcomes=np.array(LABELS), capacities=np.array(CAPACITIES),
                                fold_hash=cohort.fold_hash, order_hash=cohort.order_hash,
                                subject_hash=cohort.subject_hash, **comp)
        else:
            print(f"fold {fold}: debug run, evaluation components not computed")

        meta = {"script_version": SCRIPT_VERSION, **provenance, "settings": settings, **env.versions, "device": env.device.type,
                "fold": fold, "fold_hash": cohort.fold_hash, "order_hash": cohort.order_hash,
                "subject_hash": cohort.subject_hash, **info,
                "fold_minutes_this_session": round((time.time() - t_fold) / 60, 1),
                "score_batch_this_session": SCORE_BATCH,
                "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "local_only": "never commit; scores and components stay on this laptop unless agreed"}
        meta_path.write_text(json.dumps(meta, indent=2))
        temporary = [f"fold{fold}_scores_partial.npy", f"fold{fold}_scores_progress.json", f"fold{fold}_train_info.json"]
        if not args.keep_weights:
            temporary.append(f"fold{fold}_model.pt")
        for name in temporary:
            (run_dir / name).unlink(missing_ok=True)
        print(f"fold {fold}: done")
    print("Nothing about individual reports was printed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
