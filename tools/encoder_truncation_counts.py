#!/usr/bin/env python3
"""How many reports does the encoder input cut, overall and by outcome? (train split, rule R1)

Why: the encoder sees at most 512 tokens (first 128 + last 382 plus [CLS] and [SEP], scripts/13_encoder_embeddings.py).
Positive reports are longer than negative ones, so the share that loses its middle part can differ by outcome. The
methods section needs this number; it was only estimated from a sample of 1,000 reports before.

Scope: the same cohort as the embeddings (train split, rule R1, addendum-only reports excluded), read with the cohort
function of scripts/13_encoder_embeddings.py, so both use exactly the same reports. Only the tokenizer is used (no model).
The report text is read in chunks and never printed or written.

Output: shares in percent and token-length quantiles per group. No counts are published for the outcome groups,
because the number of positives in this cohort together with the published split counts would reveal a small cell;
only the cohort size, which is already published, is written. A share is hidden when its group or the cut
reports in it number fewer than 10.

Usage (repository root, environment with transformers, model already in the local cache):
    HF_HUB_OFFLINE=1 python tools/encoder_truncation_counts.py            # prints the table
    HF_HUB_OFFLINE=1 python tools/encoder_truncation_counts.py --write    # also writes results/encoder_truncation_summary.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

TOOL_VERSION = "0.1.0"
MIN_CELL = 10
QUANTILES = (0.25, 0.5, 0.75, 0.9)
OUTCOMES = {"has_addendum": "reference", "has_unplanned_addendum": "c1", "has_unannounced_unplanned_addendum": "c3"}
OUTPUT = REPO_ROOT / "results" / "encoder_truncation_summary.json"


def group_stats(lengths: np.ndarray, budget: int) -> dict:
    """Share of reports longer than the token budget and length quantiles; hidden for small groups."""
    n = len(lengths)
    cut = int((lengths > budget).sum())
    if n < MIN_CELL:
        return {"share_cut_%": "<10", **{f"tokens_q{int(q * 100)}": "<10" for q in QUANTILES}}
    share = "<10" if 0 < cut < MIN_CELL or 0 < n - cut < MIN_CELL else round(100 * cut / n, 1)
    return {"share_cut_%": share, **{f"tokens_q{int(q * 100)}": int(np.quantile(lengths, q)) for q in QUANTILES}}


def summarise(lengths: np.ndarray, labels: dict[str, np.ndarray], budget: int) -> dict:
    """All reports, then each outcome split into positives and negatives. No counts except the cohort size."""
    out = {"all": group_stats(lengths, budget)}
    for column, name in OUTCOMES.items():
        y = labels[column]
        out[f"{name}_positive"] = group_stats(lengths[y == 1], budget)
        out[f"{name}_negative"] = group_stats(lengths[y == 0], budget)
    return out


def load_script13():
    spec = importlib.util.spec_from_file_location("encoder_embeddings", REPO_ROOT / "scripts" / "13_encoder_embeddings.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help=f"write {OUTPUT.relative_to(REPO_ROOT)}")
    ap.add_argument("--model", default=None, help="tokenizer (default: the model of scripts/13_encoder_embeddings.py)")
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from addenda.config import load_config

    enc = load_script13()
    processed = Path(load_config().processed)
    mask, note_ids = enc.cohort(processed, "train", None)
    print(f"Cohort: train, rule {enc.RULE} ({enc.RULES_VERSION}), addendum-only excluded: {len(note_ids):,} reports")

    model = args.model or enc.DEFAULT_MODEL
    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.model_max_length = 10**9
    revision = enc.model_revision(model, None)
    budget = 512 - 2

    lengths = np.empty(len(note_ids), dtype=np.int32)
    offset = 0
    for chunk_ids, texts in enc.iter_selected(processed / "text_clean.parquet", mask):
        if chunk_ids.tolist() != note_ids[offset:offset + len(chunk_ids)].tolist():
            sys.exit("Row order differs from the cohort.")
        ids = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
        lengths[offset:offset + len(ids)] = [len(x) for x in ids]
        offset += len(ids)
        print(f"  {offset:,} of {len(note_ids):,} reports tokenised", flush=True)
    if offset != len(note_ids):
        sys.exit("Not every report was tokenised.")

    dataset = pq.read_table(processed / "dataset.parquet",
                            columns=["note_id", "has_addendum", "has_unplanned_addendum"]).to_pandas()
    c3 = pq.read_table(processed / "outcome_c3_R1.parquet",
                       columns=["note_id", "has_unannounced_unplanned_addendum"]).to_pandas()
    labels_by_id = dataset.merge(c3, on="note_id", how="inner", validate="one_to_one").set_index("note_id")
    labels_frame = labels_by_id.reindex(note_ids)
    if labels_frame.isna().any().any():
        sys.exit("Some cohort reports have no outcome label.")
    labels = {c: labels_frame[c].to_numpy(dtype=int) for c in OUTCOMES}

    summary = summarise(lengths, labels, budget)
    print(f"\nShare of reports longer than {budget} tokens (cut to first {enc.HEAD_TOKENS} + last "
          f"{budget - enc.HEAD_TOKENS}), and token length quantiles:")
    print(f"{'group':<22}{'cut %':>8}{'q25':>7}{'median':>8}{'q75':>7}{'q90':>7}")
    for group, s in summary.items():
        print(f"{group:<22}{s['share_cut_%']!s:>8}{s['tokens_q25']!s:>7}{s['tokens_q50']!s:>8}"
              f"{s['tokens_q75']!s:>7}{s['tokens_q90']!s:>7}")

    if args.write:
        payload = {"note": "Aggregates only; shares in percent, token counts without [CLS] and [SEP]; no group counts.",
                   "tool_version": TOOL_VERSION, "scope": "train split, rule R1, addendum-only reports excluded",
                   "n_reports": int(len(note_ids)), "rules_version": enc.RULES_VERSION, "model": model,
                   "model_revision": revision, "max_length": 512, "token_budget": budget,
                   "truncation": f"first {enc.HEAD_TOKENS} + last {budget - enc.HEAD_TOKENS} tokens",
                   "groups": summary}
        OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWritten: {OUTPUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
