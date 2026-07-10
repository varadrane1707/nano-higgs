#!/usr/bin/env python3
"""Does eager StaticCache decode step time scale with max_cache_len (the
padded attention window) or with the true current position? If attention is
computed over the full padded max_cache_len every step (a known HF SDPA+
StaticCache inefficiency), step time will scale with max_cache_len even though
only `cache_position` tokens are valid -- meaning right-sizing max_cache_len
close to the real max sequence length is a big, free win before writing any
custom attention kernel.
"""
from __future__ import annotations

import argparse
import time

import torch

from nano_higgs.config import HiggsConfig
from nano_higgs.models.higgs.model import HiggsModel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--max-lens", type=int, nargs="+", default=[128, 256, 512, 1200])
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

    for max_len in args.max_lens:
        compiled = torch.compile(model.decode_step_static, mode="reduce-overhead", fullgraph=True)
        cache = model.new_static_cache(batch_size=B, max_cache_len=max_len)
        model.run_prefill_static(embeds, cache)
        pos = torch.tensor([T0], device=dev)
        for _ in range(5):  # warm/compile
            compiled(step_embed, cache, pos)
            pos = pos + 1
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.steps):
            compiled(step_embed, cache, pos)
            pos = pos + 1
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / args.steps * 1000
        print(f"max_cache_len={max_len:5d}  compiled_step_ms={ms:.2f}")
        del cache, compiled
        torch._dynamo.reset()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
