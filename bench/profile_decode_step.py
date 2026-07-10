#!/usr/bin/env python3
"""torch.profiler breakdown of one eager decode step at target batch/max_len,
to confirm where time actually goes (attention vs MLP vs other) before
committing to a specific fix.
"""
from __future__ import annotations

import argparse

import torch
from torch.profiler import ProfilerActivity, profile

from nano_higgs.config import HiggsConfig
from nano_higgs.models.higgs.model import HiggsModel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, default=160)
    ap.add_argument("--max-len", type=int, default=896)
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    model = HiggsModel.from_pretrained(cfg)
    D = cfg.hidden_size
    B = args.batch
    dev = cfg.device
    dt = model._dtype
    T0 = 32
    embeds = torch.randn(B, T0, D, device=dev, dtype=dt)
    step_embed = torch.randn(B, 1, D, device=dev, dtype=dt)

    cache = model.new_static_cache(batch_size=B, max_cache_len=args.max_len)
    model.run_prefill_static(embeds, cache)
    pos = torch.tensor([T0], device=dev)
    # warm
    for _ in range(3):
        model.decode_step_static(step_embed, cache, pos)
        pos = pos + 1
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            model.decode_step_static(step_embed, cache, pos)
            pos = pos + 1
        torch.cuda.synchronize()

    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))


if __name__ == "__main__":
    main()
