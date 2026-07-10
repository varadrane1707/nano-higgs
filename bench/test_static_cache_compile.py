#!/usr/bin/env python3
"""Isolated test: does torch.compile(reduce-overhead) work on decode_step_static
with a StaticCache, and does it actually cut step time vs eager DynamicCache?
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
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--max-len", type=int, default=1200)
    ap.add_argument("--skip-compile", action="store_true")
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    model = HiggsModel.from_pretrained(cfg)
    D = cfg.hidden_size
    B = args.batch
    dev = cfg.device
    dt = model._dtype

    # fake prompt of length 32 for prefill
    T0 = 32
    embeds = torch.randn(B, T0, D, device=dev, dtype=dt)

    step_embed = torch.randn(B, 1, D, device=dev, dtype=dt)

    def bench(fn, cache_obj, n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pos = torch.tensor([T0], device=dev)
        for i in range(n):
            h = fn(step_embed, cache_obj, pos)
            pos = pos + 1
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1000

    def report_mem(tag):
        print(f"  [{tag}] mem_allocated={torch.cuda.memory_allocated()/1e9:.1f}GB "
              f"reserved={torch.cuda.memory_reserved()/1e9:.1f}GB")

    cache = model.new_static_cache(batch_size=B, max_cache_len=args.max_len)
    hidden = model.run_prefill_static(embeds, cache)
    print("prefill OK, hidden", tuple(hidden.shape))
    report_mem("after prefill (1 cache)")

    eager_ms = bench(model.decode_step_static, cache, args.steps)
    print(f"eager static-cache step_ms = {eager_ms:.2f}")

    del cache
    torch.cuda.empty_cache()
    report_mem("after freeing eager cache")

    try:
        compiled = torch.compile(model.decode_step_static, mode="reduce-overhead", fullgraph=True)
        cache3 = model.new_static_cache(batch_size=B, max_cache_len=args.max_len)
        model.run_prefill_static(embeds, cache3)
        report_mem("after prefill (compiled cache, pre-warm)")
        # warm/compile (several calls needed for cudagraph tree to stabilize)
        pos = torch.tensor([T0], device=dev)
        for i in range(5):
            h = compiled(step_embed, cache3, pos)
            pos = pos + 1
        torch.cuda.synchronize()
        report_mem("after warmup (compiled, cudagraph pool allocated)")
        compiled_ms = bench(compiled, cache3, args.steps)
        print(f"compiled reduce-overhead step_ms = {compiled_ms:.2f}")
        print(f"speedup = {eager_ms/compiled_ms:.2f}x")
    except Exception as e:
        print(f"COMPILE FAILED: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
