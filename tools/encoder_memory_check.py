#!/usr/bin/env python3
"""Worst-case GPU memory check for scripts/14_encoder_finetune.py (protocol 6x B, 1.9b). No data is read.

Runs, with the model, optimiser and settings of a real run: two optimiser steps on micro-batches of reports of the
maximum length (MAX_LENGTH tokens each), then one scoring pass of SCORE_BATCH reports of the maximum length. Inputs
are never longer than MAX_LENGTH, so if this fits, no micro-batch of the real run runs out of memory because of its
length. Prints the peak memory and the dropout settings of the model.

Usage (repository root, encoder environment, nothing else on the GPU):
    python tools/encoder_memory_check.py --base-model modernbert --micro-batch 2
    python tools/encoder_memory_check.py --base-model modernbert --micro-batch 1 --score-batch 4
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def load_ft():
    spec = importlib.util.spec_from_file_location("enc14", REPO_ROOT / "scripts" / "14_encoder_finetune.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-model", default="modernbert")
    ap.add_argument("--micro-batch", type=int, default=2, choices=[1, 2, 4, 8, 16])
    ap.add_argument("--score-batch", type=int, default=None)
    ap.add_argument("--grad-checkpointing", action="store_true")
    args = ap.parse_args()

    ft = load_ft()
    ft.apply_options(micro_batch=args.micro_batch, pos_repeat=2, base_model=args.base_model,
                     grad_checkpointing=args.grad_checkpointing)
    if args.score_batch:
        ft.SCORE_BATCH = args.score_batch
    env = ft.Env("cuda", allow_other_versions=False)
    torch = env.torch
    model = env.new_model(ft.SEED, check_loading=True)
    cfg = model.config
    print("dropout settings:", {k: getattr(cfg, k) for k in dir(cfg) if "dropout" in k and not k.startswith("_")
                                and isinstance(getattr(cfg, k), (int, float))})
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    rng = np.random.default_rng(0)
    longest = lambda: np.asarray([env.tok.cls_token_id] + rng.integers(1000, 20000, ft.MAX_LENGTH - 2).tolist()
                                 + [env.tok.sep_token_id], dtype=np.int32)
    gib = lambda b: f"{b / 2**30:.2f} GiB"
    total = torch.cuda.get_device_properties(0).total_memory
    try:
        opt, sched = ft.optimiser_and_schedule(torch, model, 10)
        model.train()
        for step in range(2):
            input_ids, mask = env.batch([longest() for _ in range(ft.MICRO_BATCH)])
            logits = model(input_ids=input_ids, attention_mask=mask).logits
            logits.float().sum().backward()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print(f"training: {ft.MICRO_BATCH} x {ft.MAX_LENGTH} tokens fits; peak {gib(torch.cuda.max_memory_allocated())}"
              f" of {gib(total)} (reserved {gib(torch.cuda.max_memory_reserved())})")
    except torch.cuda.OutOfMemoryError:
        print(f"training: OUT OF MEMORY with {ft.MICRO_BATCH} x {ft.MAX_LENGTH} tokens")
        return 1
    del opt, sched
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        model.eval()
        with torch.inference_mode():
            model(*env.batch([longest() for _ in range(ft.SCORE_BATCH)]))
        torch.cuda.synchronize()
        print(f"scoring: {ft.SCORE_BATCH} x {ft.MAX_LENGTH} tokens fits; peak {gib(torch.cuda.max_memory_allocated())}")
    except torch.cuda.OutOfMemoryError:
        print(f"scoring: OUT OF MEMORY with {ft.SCORE_BATCH} x {ft.MAX_LENGTH} tokens")
        return 2
    print("Worst case fits. No data was read.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
