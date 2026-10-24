#!/usr/bin/env python3
"""Frozen encoder embeddings of the cleaned report text (one vector per report), written locally only.

Stage: after 03_clean_text.py (R1) and 02_audit_and_split.py.

Input (local, processed folder of config.yaml):
    text_clean.parquet       note_id, text_clean, addendum_only_report, rules_version, cleaning_rule
    dataset.parquet          note_id, subject_id (only these two columns are read)
    subject_split.parquet    subject_id -> split

Output (local only, <processed>/embeddings/; never committed):
    encoder_<model>_R1[_<split>][_debug].npy             float32 matrix [reports x hidden size]
    encoder_<model>_R1[_<split>][_debug]_note_ids.parquet  note_id in the same row order
    encoder_<model>_R1[_<split>][_debug]_meta.json       model, revision, max length, truncation, pooling, rule, versions
    encoder_<model>_R1[_<split>][_debug]_progress.json   checkpoint; deleted when the run is complete

Method:
    - cohort: rule R1, addendum-only reports excluded, the chosen split(s), file order of text_clean.parquet
    - tokenisation without truncation; reports longer than max_length keep the first HEAD tokens and the last
      (max_length - 2 - HEAD) tokens (head + tail), plus [CLS] and [SEP]
    - mean pooling over the non-padding tokens of the last hidden layer; model in eval mode, no gradients
    - within each chunk the reports are sorted by length for batching (less padding); vectors are written back in
      file order, so row i of the matrix always belongs to row i of the note_id file
    - checkpoint after every chunk: an interrupted run continues with the same command (without --overwrite)

Privacy: report text is never printed, logged or written; only vectors, note_ids and counts.
Model weights are downloaded once from the Hugging Face hub (no report text is sent anywhere).

Usage (repository root, environment active):
    python scripts/13_encoder_embeddings.py --speed-test 1000
    python scripts/13_encoder_embeddings.py --debug-frac 0.01
    python scripts/13_encoder_embeddings.py
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from addenda.config import load_config  # noqa: E402
from addenda.text import RULES_VERSION  # noqa: E402

SCRIPT_VERSION = "0.1.1"
EMBEDDINGS_VERSION = "ENC-emb-v1"
RULE = "R1"
DEFAULT_MODEL = "emilyalsentzer/Bio_ClinicalBERT"
HEAD_TOKENS = 128          # head + tail truncation (first 128, last max_length - 2 - 128 tokens)
CHUNK_ROWS = 20_000        # rows of text_clean.parquet read per chunk (one checkpoint per chunk)
DEBUG_SEED = 20261024


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model name or local folder")
    ap.add_argument("--split", default="train", choices=["train", "validation", "test", "all"])
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--debug-frac", type=float, default=None, help="random fraction of the cohort (output names get _debug)")
    ap.add_argument("--speed-test", type=int, default=None, metavar="N",
                    help="encode N random reports of the cohort, print the time, write nothing")
    ap.add_argument("--overwrite", action="store_true", help="discard an existing or partial output and start again")
    args = ap.parse_args()
    if args.max_length <= HEAD_TOKENS + 2:
        ap.error(f"--max-length must be above {HEAD_TOKENS + 2}")
    if args.debug_frac is not None and not 0 < args.debug_frac < 1:
        ap.error("--debug-frac must be between 0 and 1")
    return args


def pick_device(name: str):
    import torch
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def cohort(processed: Path, split: str, debug_frac: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Boolean mask over the rows of text_clean.parquet (file order) and the selected note_ids. No text is read."""
    clean_path = processed / "text_clean.parquet"
    meta = pq.read_table(clean_path, columns=["note_id", "addendum_only_report", "rules_version",
                                              "cleaning_rule"]).to_pandas()
    rules = set(meta["rules_version"].unique())
    rule_values = set(meta["cleaning_rule"].unique())
    if rules != {RULES_VERSION} or rule_values != {RULE}:
        sys.exit(f"text_clean.parquet has rules {sorted(rules)} / rule {sorted(rule_values)}; expected "
                 f"{RULES_VERSION} / {RULE}. Run tools/check_local_data.py.")
    if meta["note_id"].duplicated().any():
        sys.exit("Duplicate note_id in text_clean.parquet.")
    dataset = pq.read_table(processed / "dataset.parquet", columns=["note_id", "subject_id"]).to_pandas()
    manifest = pq.read_table(processed / "subject_split.parquet", columns=["subject_id", "split"]).to_pandas()
    if manifest["subject_id"].duplicated().any():
        sys.exit("Duplicate subject_id in the split manifest.")
    split_of_subject = dict(zip(manifest["subject_id"].astype(str), manifest["split"].astype(str)))
    split_of_note = dict(zip(dataset["note_id"].astype(str),
                             dataset["subject_id"].astype(str).map(split_of_subject)))
    splits = meta["note_id"].astype(str).map(split_of_note)
    if splits.isna().any():
        sys.exit("Some reports of text_clean.parquet have no split (dataset or split manifest out of date).")
    mask = meta["addendum_only_report"].eq(0).to_numpy().copy()
    if split != "all":
        mask &= splits.eq(split).to_numpy()
    if debug_frac is not None:
        rng = np.random.default_rng(DEBUG_SEED)
        mask &= rng.random(len(mask)) < debug_frac
    return mask, meta["note_id"].astype(str).to_numpy()[mask]


def model_revision(model_name: str, config) -> str | None:
    """Commit hash of the hub snapshot that was loaded (folder name in the local cache); None for a local folder."""
    if Path(model_name).is_dir():
        return None
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(model_name, local_files_only=True)).name
    except Exception:
        return getattr(config, "_commit_hash", None)


def truncate_head_tail(ids: list[int], max_length: int) -> list[int]:
    budget = max_length - 2
    if len(ids) <= budget:
        return ids
    return ids[:HEAD_TOKENS] + ids[len(ids) - (budget - HEAD_TOKENS):]


class Encoder:
    def __init__(self, model_name: str, device, max_length: int):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if not self.tokenizer.is_fast:
            sys.exit("A fast tokenizer is needed.")
        self.tokenizer.model_max_length = 10**9   # no length warnings: truncation is done here (head + tail)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.device = device
        self.max_length = max_length
        self.dim = int(self.model.config.hidden_size)
        if self.max_length > int(getattr(self.model.config, "max_position_embeddings", self.max_length)):
            sys.exit("--max-length is above the model's max_position_embeddings.")
        self.revision = model_revision(model_name, self.model.config)

    def token_ids(self, texts: list[str]) -> list[list[int]]:
        raw = self.tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
        cls, sep = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
        return [[cls] + truncate_head_tail(ids, self.max_length) + [sep] for ids in raw]

    def embed(self, ids: list[list[int]], batch_size: int) -> np.ndarray:
        """Mean-pooled vectors in the order of ids; batches are formed by length to reduce padding."""
        torch = self.torch
        out = np.empty((len(ids), self.dim), dtype=np.float32)
        order = np.argsort([len(x) for x in ids], kind="stable")
        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                batch = self.tokenizer.pad({"input_ids": [ids[i] for i in idx]}, return_tensors="pt")
                input_ids = batch["input_ids"].to(self.device)
                mask = batch["attention_mask"].to(self.device)
                hidden = self.model(input_ids=input_ids, attention_mask=mask).last_hidden_state
                m = mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
                out[idx] = pooled.float().cpu().numpy()
        return out


def iter_selected(clean_path: Path, mask: np.ndarray):
    """Yield (note_ids, texts) of the selected rows, chunk by chunk, in file order."""
    pf = pq.ParquetFile(clean_path)
    row = 0
    for batch in pf.iter_batches(batch_size=CHUNK_ROWS, columns=["note_id", "text_clean"]):
        n = batch.num_rows
        keep = mask[row:row + n]
        row += n
        if not keep.any():
            continue
        note_ids = np.asarray(batch.column("note_id").to_pylist(), dtype=object)[keep]
        texts = [t for t, k in zip(batch.column("text_clean").to_pylist(), keep) if k]
        yield note_ids.astype(str), texts
    if row != len(mask):
        sys.exit("text_clean.parquet changed while it was read.")


def speed_test(args, processed: Path, mask: np.ndarray, n_cohort: int) -> None:
    rng = np.random.default_rng(DEBUG_SEED)
    positions = np.flatnonzero(mask)
    pick = np.zeros_like(mask)
    pick[rng.choice(positions, size=min(args.speed_test, len(positions)), replace=False)] = True
    texts = [t for _, chunk in iter_selected(processed / "text_clean.parquet", pick) for t in chunk]
    device = pick_device(args.device)
    enc = Encoder(args.model, device, args.max_length)
    enc.embed(enc.token_ids(texts[:min(64, len(texts))]), args.batch_size)   # warm-up, not timed
    t0 = time.perf_counter()
    ids = enc.token_ids(texts)
    t1 = time.perf_counter()
    enc.embed(ids, args.batch_size)
    if device.type == "mps":
        enc.torch.mps.synchronize()
    t2 = time.perf_counter()
    lengths = np.array([len(x) for x in ids])
    per_1000 = (t2 - t0) / len(texts) * 1000
    print(f"Speed test: {len(texts):,} random reports of the cohort ({args.split}), model {args.model}, "
          f"device {device.type}, batch size {args.batch_size}, max length {args.max_length}")
    print(f"  tokenising {t1 - t0:.1f} s, encoding {t2 - t1:.1f} s, total {per_1000:.1f} s per 1,000 reports")
    print(f"  share of reports truncated (head + tail): {np.mean(lengths >= args.max_length):.1%}; "
          f"median tokens {int(np.median(lengths))}")
    print(f"  cohort {n_cohort:,} reports: about {per_1000 * n_cohort / 1000 / 3600:.1f} hours, "
          f"{n_cohort * enc.dim * 4 / 1e9:.1f} GB on disk")
    print("Nothing was written.")


def main() -> int:
    args = parse_args()
    cfg = load_config()
    processed = Path(cfg.processed)
    mask, note_ids = cohort(processed, args.split, args.debug_frac)
    print(f"Cohort: rule {RULE} ({RULES_VERSION}), split {args.split}, addendum-only excluded"
          f"{', debug fraction ' + str(args.debug_frac) if args.debug_frac else ''}: {len(note_ids):,} reports")
    if len(note_ids) == 0:
        sys.exit("Empty cohort.")
    if args.speed_test:
        speed_test(args, processed, mask, len(note_ids))
        return 0

    slug = args.model.rstrip("/").split("/")[-1]
    stem = f"encoder_{slug}_{RULE}" + ("" if args.split == "train" else f"_{args.split}") + \
           ("_debug" if args.debug_frac else "")
    out_dir = processed / "embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: out_dir / f"{stem}{suffix}" for k, suffix in
             [("npy", ".npy"), ("ids", "_note_ids.parquet"), ("meta", "_meta.json"), ("progress", "_progress.json")]}

    if paths["meta"].exists() and not paths["progress"].exists() and not args.overwrite:
        sys.exit(f"{paths['meta'].name} exists and is complete. Use --overwrite to replace it.")
    if args.overwrite:
        for p in paths.values():
            p.unlink(missing_ok=True)

    device = pick_device(args.device)
    enc = Encoder(args.model, device, args.max_length)
    settings = {"model": args.model, "model_revision": enc.revision, "split": args.split,
                "max_length": args.max_length, "batch_size": args.batch_size, "debug_frac": args.debug_frac,
                "n_reports": int(len(note_ids)), "dim": enc.dim}

    done = 0
    if paths["progress"].exists():
        progress = json.loads(paths["progress"].read_text())
        if progress["settings"] != settings:
            sys.exit("A partial run with other settings exists. Use --overwrite to start again.")
        stored_ids = pq.read_table(paths["ids"]).column("note_id").to_pylist()
        if stored_ids != note_ids.tolist():
            sys.exit("The cohort changed since the partial run. Use --overwrite to start again.")
        done = int(progress["rows_done"])
        matrix = np.load(paths["npy"], mmap_mode="r+")
        print(f"Resuming after {done:,} of {len(note_ids):,} reports.")
    else:
        import pyarrow as pa
        pq.write_table(pa.table({"note_id": pa.array(note_ids.tolist(), pa.string())}), paths["ids"])
        matrix = np.lib.format.open_memmap(paths["npy"], mode="w+", dtype=np.float32,
                                           shape=(len(note_ids), enc.dim))
        paths["progress"].write_text(json.dumps({"settings": settings, "rows_done": 0}))

    t_start = time.perf_counter()
    offset = 0
    for chunk_ids, texts in iter_selected(processed / "text_clean.parquet", mask):
        n = len(chunk_ids)
        if offset + n <= done:
            offset += n
            continue
        if offset < done:
            sys.exit("Checkpoint does not fall on a chunk boundary. Use --overwrite to start again.")
        if chunk_ids.tolist() != note_ids[offset:offset + n].tolist():
            sys.exit("Row order differs from the note_id file. Use --overwrite to start again.")
        vectors = enc.embed(enc.token_ids(texts), args.batch_size)
        if not np.isfinite(vectors).all():
            sys.exit("Non-finite values in the embeddings; nothing more is written.")
        matrix[offset:offset + n] = vectors
        matrix.flush()
        offset += n
        paths["progress"].write_text(json.dumps({"settings": settings, "rows_done": offset}))
        rate = (offset - done) / (time.perf_counter() - t_start)
        print(f"  {offset:,} of {len(note_ids):,} reports; about {(len(note_ids) - offset) / rate / 3600:.1f} h left",
              flush=True)

    if offset != len(note_ids):
        sys.exit(f"Only {offset:,} of {len(note_ids):,} reports were encoded.")
    del matrix

    import torch
    import transformers
    meta = {"script_version": SCRIPT_VERSION, "embeddings_version": EMBEDDINGS_VERSION, **settings,
            "text_rule": RULE, "rules_version": RULES_VERSION, "input": "text_clean.parquet (text_clean)",
            "cohort": "addendum-only reports excluded; file order of text_clean.parquet",
            "truncation": f"head {HEAD_TOKENS} + tail {args.max_length - 2 - HEAD_TOKENS} tokens, plus [CLS] and [SEP]",
            "pooling": "mean over non-padding tokens of the last hidden layer (includes [CLS] and [SEP])",
            "dtype": "float32", "device": device.type, "torch": torch.__version__,
            "transformers": transformers.__version__, "python": platform.python_version(),
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "local_only": "never commit; vectors can carry information about report text"}
    paths["meta"].write_text(json.dumps(meta, indent=2))
    paths["progress"].unlink()
    print(f"Done: {paths['npy'].name} [{len(note_ids):,} x {enc.dim}], note_ids and meta in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
