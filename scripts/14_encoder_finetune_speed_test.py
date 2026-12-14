#!/usr/bin/env python3
"""Fine-tuning speed test for Bio_ClinicalBERT on this laptop (local only; prints timings, memory and counts).

Run from the repository root with the encoder environment active (~/venvs/encoder). Works on Apple (MPS) and NVIDIA (CUDA) GPUs.

    python scripts/14_encoder_finetune_speed_test.py --mode synthetic
        Uses NO MIMIC data (random token ids). Times one training step (forward, backward, AdamW update)
        for batch sizes 4, 8 and 16 at padded lengths 128, 256, 384 and 512 tokens, and records MPS memory.
        Saves the timing table to ~/encoder_speedtest/synthetic_timings.json (timings only, outside the repo).

    python scripts/14_encoder_finetune_speed_test.py --mode real --label-col <outcome column>
        Reads the training cohort exactly as scripts/13_encoder_embeddings.py v0.1.1 does (rule R1,
        addendum-only reports excluded, split train) and the outcome column of dataset.parquet.
        Tokenises a random sample of positives and negatives with the same truncation (first 128 + last 382
        tokens, plus [CLS] and [SEP]), times one real training pass over 1,000 reports (500 positives,
        500 negatives, shuffled batches) for each batch size that fits, times inference, and estimates the
        time of one epoch per training fold for several sample designs.
        Without --label-col it prints only the column NAMES of dataset.parquet and stops.

Privacy: no report text, note_id or subject_id is printed or written. The output is timings, memory,
token-length medians, shares and counts of reports (all far above 10).
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_VERSION = "0.2.0"
DEFAULT_MODEL = "emilyalsentzer/Bio_ClinicalBERT"
RULE = "R1"
MAX_LENGTH = 512
HEAD_TOKENS = 128            # same as scripts/13_encoder_embeddings.py v0.1.1
CHUNK_ROWS = 20_000
SEED = 20261025
BATCH_SIZES = (4, 8, 16)
LENGTHS = (128, 256, 384, 512)
WARMUP_STEPS = 3
TIMED_STEPS = 10
LEARNING_RATE = 2e-5
N_LENGTH_SAMPLE = 2_000      # per class: token-length distributions used for the epoch estimates
N_TRAIN_SAMPLE = 500         # per class: timed real training pass (1,000 reports)
INFER_BATCH = 32
NEG_RATIOS = (1, 4, 9, 19)
TRAIN_FOLD_SHARE = 0.8       # 5-fold CV: each model trains on about 4/5 of the training split
OUT_DIR = Path.home() / "encoder_speedtest"
SYNTH_FILE = OUT_DIR / "synthetic_timings.json"


# ---------------------------------------------------------------- helpers

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", required=True, choices=["synthetic", "real"])
    ap.add_argument("--label-col", default=None, help="outcome column of dataset.parquet (real mode)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    return ap.parse_args()


def torch_and_device():
    import torch
    if torch.backends.mps.is_available():
        return torch, torch.device("mps")
    if torch.cuda.is_available():
        print(f"NVIDIA GPU: {torch.cuda.get_device_name(0)}, "
              f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        return torch, torch.device("cuda")
    print("Warning: no MPS or CUDA GPU; using the CPU (much slower).")
    return torch, torch.device("cpu")


def sync(torch, device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def mps_gb(torch, device) -> float:
    """GPU memory in use (MPS driver memory, or the CUDA peak reserved by PyTorch)."""
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    if device.type == "cuda":
        return torch.cuda.max_memory_reserved() / 1e9
    return float("nan")


def rss_peak_gb() -> float:
    try:
        import resource                      # not available on Windows
    except ImportError:
        return float("nan")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e9 if sys.platform == "darwin" else peak / 1e6   # bytes on macOS, KiB on Linux


def free_memory(torch, device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def is_oom(err: Exception) -> bool:
    return "out of memory" in str(err).lower()


def model_revision(model_name: str) -> str | None:
    """Commit hash of the hub snapshot in the local cache (as in script 13)."""
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(model_name, local_files_only=True)).name
    except Exception:
        return None


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    if not tok.is_fast:
        sys.exit("A fast tokenizer is needed.")
    tok.model_max_length = 10**9   # truncation is done here (head + tail), as in script 13
    return tok


def fresh_model(torch, model_name: str, device):
    """Classification head with one logit (binary outcome), training mode, AdamW."""
    from transformers import AutoModelForSequenceClassification
    torch.manual_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    return model, opt


def train_step(torch, model, opt, input_ids, attention_mask, labels) -> None:
    opt.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()
    opt.step()


def truncate_head_tail(ids: list[int], max_length: int) -> list[int]:
    """Copied from scripts/13_encoder_embeddings.py v0.1.1."""
    budget = max_length - 2
    if len(ids) <= budget:
        return ids
    return ids[:HEAD_TOKENS] + ids[len(ids) - (budget - HEAD_TOKENS):]


def versions(torch) -> dict:
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version()}


# ---------------------------------------------------------------- synthetic mode (no data)

def run_synthetic(args) -> int:
    torch, device = torch_and_device()
    tok = load_tokenizer(args.model)
    cls, sep, vocab = tok.cls_token_id, tok.sep_token_id, tok.vocab_size
    low = 1000                       # skip special and unused ids at the start of the BERT vocabulary
    gen = torch.Generator().manual_seed(SEED)
    results = []
    print(f"Synthetic speed test (random token ids, no data): model {args.model}, device {device.type}, "
          f"{WARMUP_STEPS} warm-up + {TIMED_STEPS} timed steps per setting")
    for bs in BATCH_SIZES:
        model, opt = fresh_model(torch, args.model, device)
        peak = 0.0
        for length in LENGTHS:
            ids = torch.randint(low, vocab, (bs, length), generator=gen)
            ids[:, 0], ids[:, -1] = cls, sep
            ids = ids.to(device)
            mask = torch.ones_like(ids)
            labels = torch.randint(0, 2, (bs,), generator=gen).float().to(device)
            try:
                for _ in range(WARMUP_STEPS):
                    train_step(torch, model, opt, ids, mask, labels)
                sync(torch, device)
                t0 = time.perf_counter()
                for _ in range(TIMED_STEPS):
                    train_step(torch, model, opt, ids, mask, labels)
                    sync(torch, device)
                    peak = max(peak, mps_gb(torch, device))
                s = (time.perf_counter() - t0) / TIMED_STEPS
            except RuntimeError as err:
                if not is_oom(err):
                    raise
                results.append({"batch_size": bs, "length": length, "oom": True})
                print(f"  batch {bs}, length {length:>3}: OUT OF MEMORY (longer lengths skipped)")
                del ids, mask, labels
                break
            results.append({"batch_size": bs, "length": length, "s_per_step": round(s, 4),
                            "mps_gb_max_so_far": round(peak, 2)})
            print(f"  batch {bs}, length {length:>3}: {s:.2f} s per step, {bs / s:.1f} reports/s, "
                  f"GPU memory up to {peak:.1f} GB")
            del ids, mask, labels
        del model, opt
        free_memory(torch, device)

    info = {"script_version": SCRIPT_VERSION, "model": args.model, "model_revision": model_revision(args.model),
            "device": device.type, **versions(torch), "learning_rate": LEARNING_RATE, "results": results}
    if device.type == "mps" and hasattr(torch.mps, "recommended_max_memory"):
        info["mps_recommended_max_gb"] = round(torch.mps.recommended_max_memory() / 1e9, 2)
        print(f"MPS recommended maximum memory: {info['mps_recommended_max_gb']:.1f} GB")
    print(f"Peak memory of the Python process: {rss_peak_gb():.1f} GB")
    print(f"Model revision: {info['model_revision']}; torch {info['torch']}, transformers {info['transformers']}, "
          f"Python {info['python']}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SYNTH_FILE.write_text(json.dumps(info, indent=2))
    print(f"Timing table saved to {SYNTH_FILE}")
    return 0


# ---------------------------------------------------------------- real mode (local data, aggregates only)

def load_repo():
    repo = Path.cwd()
    if not (repo / "src" / "addenda").is_dir():
        sys.exit("Run this from the repository root (the folder that contains src/addenda).")
    sys.path.insert(0, str(repo / "src"))
    from addenda.config import load_config
    from addenda.text import RULES_VERSION
    return load_config, RULES_VERSION


def train_cohort(processed: Path, label_col: str | None, rules_version: str):
    """Mask over the rows of text_clean.parquet (file order) and the outcome per row. Reads no text."""
    import pandas as pd
    import pyarrow.parquet as pq
    meta = pq.read_table(processed / "text_clean.parquet",
                         columns=["note_id", "addendum_only_report", "rules_version", "cleaning_rule"]).to_pandas()
    if set(meta["rules_version"].unique()) != {rules_version} or set(meta["cleaning_rule"].unique()) != {RULE}:
        sys.exit("text_clean.parquet is not the expected R1 version. Run tools/check_local_data.py.")
    if meta["note_id"].duplicated().any():
        sys.exit("Duplicate note_id in text_clean.parquet.")
    columns = pq.read_schema(processed / "dataset.parquet").names
    if label_col not in columns:
        print("Column names of dataset.parquet (names only, no values):")
        print("  " + ", ".join(columns))
        sys.exit("Run again with --label-col <name of the outcome column>.")
    dataset = pq.read_table(processed / "dataset.parquet",
                            columns=["note_id", "subject_id", label_col]).to_pandas()
    if dataset["note_id"].duplicated().any():
        sys.exit("Duplicate note_id in dataset.parquet.")
    manifest = pq.read_table(processed / "subject_split.parquet", columns=["subject_id", "split"]).to_pandas()
    if manifest["subject_id"].duplicated().any():
        sys.exit("Duplicate subject_id in the split manifest.")
    split_of_subject = dict(zip(manifest["subject_id"].astype(str), manifest["split"].astype(str)))
    note = dataset["note_id"].astype(str)
    split_of_note = dict(zip(note, dataset["subject_id"].astype(str).map(split_of_subject)))
    label_of_note = dict(zip(note, dataset[label_col]))
    del dataset, manifest
    ids = meta["note_id"].astype(str)
    splits = ids.map(split_of_note)
    if splits.isna().any():
        sys.exit("Some reports of text_clean.parquet have no split (dataset or split manifest out of date).")
    mask = meta["addendum_only_report"].eq(0).to_numpy() & splits.eq("train").to_numpy()
    try:
        y = pd.Series(ids.map(label_of_note)).astype(float).to_numpy()
    except (TypeError, ValueError):
        sys.exit("The outcome column is not numeric 0/1.")
    if np.isnan(y[mask]).any():
        sys.exit("Missing outcome values in the training cohort.")
    if not set(np.unique(y[mask])) <= {0.0, 1.0}:
        sys.exit("The outcome column is not binary 0/1.")
    return mask, y


def iter_texts(clean_path: Path, pick: np.ndarray):
    """Yield the texts of the picked rows, chunk by chunk, in file order. note_id is not read."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(clean_path)
    row = 0
    for batch in pf.iter_batches(batch_size=CHUNK_ROWS, columns=["text_clean"]):
        n = batch.num_rows
        keep = pick[row:row + n]
        row += n
        if keep.any():
            yield [t for t, k in zip(batch.column("text_clean").to_pylist(), keep) if k]
    if row != len(pick):
        sys.exit("text_clean.parquet changed while it was read.")


def run_real(args) -> int:
    if not SYNTH_FILE.exists():
        sys.exit("Run --mode synthetic first.")
    synth = json.loads(SYNTH_FILE.read_text())
    if synth["model"] != args.model:
        sys.exit("The synthetic timing table was made with another model. Run --mode synthetic again.")
    table = {}
    for bs in BATCH_SIZES:
        rows = [r for r in synth["results"] if r["batch_size"] == bs]
        if len(rows) == len(LENGTHS) and not any(r.get("oom") for r in rows):
            table[bs] = (np.array([r["length"] for r in rows]), np.array([r["s_per_step"] for r in rows]))
    if not table:
        sys.exit("No batch size fitted in memory in the synthetic test.")

    load_config, rules_version = load_repo()
    processed = Path(load_config().processed)
    mask, y = train_cohort(processed, args.label_col, rules_version)
    n_cohort = int(mask.sum())
    n_pos = int((mask & (y == 1)).sum())
    n_neg = n_cohort - n_pos
    print(f"Training cohort (rule {RULE}, addendum-only excluded): {n_cohort:,} reports, "
          f"{n_pos:,} positive ({n_pos / n_cohort:.2%})")

    rng = np.random.default_rng(SEED)
    pos_rows = np.flatnonzero(mask & (y == 1))
    neg_rows = np.flatnonzero(mask & (y == 0))
    k_pos, k_neg = min(N_LENGTH_SAMPLE, len(pos_rows)), min(N_LENGTH_SAMPLE, len(neg_rows))
    if min(k_pos, k_neg) < N_TRAIN_SAMPLE:
        sys.exit("Too few reports in one class for the sample.")
    pick = np.zeros(len(mask), dtype=bool)
    pick[rng.choice(pos_rows, k_pos, replace=False)] = True
    pick[rng.choice(neg_rows, k_neg, replace=False)] = True
    labels = y[np.flatnonzero(pick)]          # file order, same as iter_texts
    texts = [t for chunk in iter_texts(processed / "text_clean.parquet", pick) for t in chunk]
    del mask, y

    torch, device = torch_and_device()
    tok = load_tokenizer(args.model)
    cls, sep = tok.cls_token_id, tok.sep_token_id
    raw = tok(texts, add_special_tokens=False, truncation=False)["input_ids"]
    del texts
    ids = [[cls] + truncate_head_tail(r, MAX_LENGTH) + [sep] for r in raw]
    del raw
    lengths = np.array([len(x) for x in ids])
    is_pos = labels == 1
    print("Token length with [CLS] and [SEP], after head + tail truncation (random samples):")
    for name, sel in (("positives", is_pos), ("negatives", ~is_pos)):
        print(f"  {name}: {int(sel.sum()):,} reports, median {int(np.median(lengths[sel]))} tokens, "
              f"truncated {np.mean(lengths[sel] >= MAX_LENGTH):.1%}")

    train_idx = np.concatenate([rng.choice(np.flatnonzero(is_pos), N_TRAIN_SAMPLE, replace=False),
                                rng.choice(np.flatnonzero(~is_pos), N_TRAIN_SAMPLE, replace=False)])

    def to_device(idx):
        batch = tok.pad({"input_ids": [ids[i] for i in idx]}, return_tensors="pt")
        return batch["input_ids"].to(device), batch["attention_mask"].to(device)

    print(f"Real training pass over {len(train_idx):,} reports ({N_TRAIN_SAMPLE:,} positive, "
          f"{N_TRAIN_SAMPLE:,} negative), shuffled batches, device {device.type}:")
    factor = {}
    for bs, (ls, ts) in table.items():
        model, opt = fresh_model(torch, args.model, device)
        order = rng.permutation(train_idx)
        batches = [order[i:i + bs] for i in range(0, len(order), bs)]
        peak = 0.0
        try:
            for b in batches[:WARMUP_STEPS]:
                train_step(torch, model, opt, *to_device(b),
                           torch.tensor(labels[b], dtype=torch.float32, device=device))
            sync(torch, device)
            t0 = time.perf_counter()
            for b in batches:
                train_step(torch, model, opt, *to_device(b),
                           torch.tensor(labels[b], dtype=torch.float32, device=device))
                sync(torch, device)
                peak = max(peak, mps_gb(torch, device))
            measured = time.perf_counter() - t0
        except RuntimeError as err:
            if not is_oom(err):
                raise
            print(f"  batch {bs}: OUT OF MEMORY with real batches")
            del model, opt
            free_memory(torch, device)
            continue
        predicted = float(sum(np.interp(lengths[b].max(), ls, ts) for b in batches))
        factor[bs] = measured / predicted
        print(f"  batch {bs}: {measured:.0f} s ({measured / len(train_idx) * 1000:.0f} s per 1,000 reports), "
              f"synthetic table predicted {predicted:.0f} s (ratio {factor[bs]:.2f}), GPU memory up to {peak:.1f} GB")
        del model, opt
        free_memory(torch, device)
    if not factor:
        sys.exit("No batch size fitted in memory with real batches.")

    model, _ = fresh_model(torch, args.model, device)
    model.eval()
    order = train_idx[np.argsort(lengths[train_idx], kind="stable")]
    with torch.inference_mode():
        for b in [order[:INFER_BATCH]]:      # warm-up
            model(*to_device(b))
        sync(torch, device)
        t0 = time.perf_counter()
        for i in range(0, len(order), INFER_BATCH):
            model(*to_device(order[i:i + INFER_BATCH]))
        sync(torch, device)
    infer_per_1000 = (time.perf_counter() - t0) / len(order) * 1000
    del model
    free_memory(torch, device)
    print(f"Inference (scoring, batch {INFER_BATCH}, sorted by length): {infer_per_1000:.0f} s per 1,000 reports")

    pos_len, neg_len = lengths[is_pos], lengths[~is_pos]
    n_pos_fold, n_neg_fold = round(n_pos * TRAIN_FOLD_SHARE), round(n_neg * TRAIN_FOLD_SHARE)
    designs = [(f"all positives + negatives 1:{r}", n_pos_fold, min(r * n_pos_fold, n_neg_fold)) for r in NEG_RATIOS]
    designs.append(("whole training fold", n_pos_fold, n_neg_fold))

    def epoch_hours(bs: int, n_p: int, n_n: int) -> float:
        ls, ts = table[bs]
        sim = np.concatenate([rng.choice(pos_len, n_p), rng.choice(neg_len, n_n)])
        rng.shuffle(sim)
        sim = np.concatenate([sim, np.zeros((-len(sim)) % bs, dtype=sim.dtype)])
        return float(np.interp(sim.reshape(-1, bs).max(axis=1), ls, ts).sum() * factor[bs] / 3600)

    print(f"Estimated time of ONE epoch on one training fold (about {TRAIN_FOLD_SHARE:.0%} of the training split; "
          f"synthetic table x real-pass ratio):")
    for name, n_p, n_n in designs:
        cells = ", ".join(f"batch {bs}: {epoch_hours(bs, n_p, n_n):.1f} h" for bs in factor)
        print(f"  {name} ({n_p + n_n:,} reports): {cells}")
    held_out = n_cohort * (1 - TRAIN_FOLD_SHARE)
    print(f"Scoring one held-out fold (about {held_out:,.0f} reports): {infer_per_1000 * held_out / 1000 / 3600:.1f} h")
    print(f"Peak memory of the Python process: {rss_peak_gb():.1f} GB")
    v = versions(torch)
    print(f"Model revision: {model_revision(args.model)}; torch {v['torch']}, transformers {v['transformers']}, "
          f"Python {v['python']}")
    print("Nothing about individual reports was printed or written.")
    return 0


def main() -> int:
    args = parse_args()
    return run_synthetic(args) if args.mode == "synthetic" else run_real(args)


if __name__ == "__main__":
    sys.exit(main())
