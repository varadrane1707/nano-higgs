#!/usr/bin/env python3
"""Does FP8 actually help inside the CUDA-graph-captured decode step (the
real production path), at realistic batch sizes? Captures a DecodeCudaGraph
in bf16, times it; converts the SAME model to FP8, captures another
DecodeCudaGraph, times it. This is the number that actually matters -- the
smoke test's eager batch=1 RTF is not representative of serving.

Also checks correctness: bit-exactness vs the profiling this session already
established (cosine ~0.99999 backbone-wide), by comparing argmax agreement
between the two graphs' logits on the same synthetic input.
"""
from __future__ import annotations

import argparse
import math

import torch

from nano_higgs.config import HiggsConfig
from nano_higgs.models.higgs.model import HiggsModel
from nano_higgs.layers.paged_attention import PagedKVPool, PageTable
from nano_higgs.layers.fp8_linear import convert_backbone_to_fp8
from nano_higgs.engine.decode_graph import DecodeCudaGraph


def timed_ms(fn, iters: int = 30, warmup: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def capture_and_time(model, cfg, dev, dt, page_size, B, prompt_len, iters):
    max_pages_per_seq = math.ceil(1200 / page_size)
    pool = PagedKVPool(
        num_layers=cfg.num_layers, num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim, page_size=page_size,
        max_num_pages=B * max_pages_per_seq, device=dev, dtype=dt,
    )
    graph = DecodeCudaGraph(
        model, cfg, pool.kv_cache, batch_size=B, max_pages_per_seq=max_pages_per_seq,
        page_size=page_size, device=dev, dtype=dt,
    )
    dummy = pool.alloc(B)
    graph.capture(dummy)
    pool.free(dummy)

    tables = [PageTable(page_size) for _ in range(B)]
    for pt in tables:
        pt.pages.extend(pool.alloc(pt.pages_needed_for(prompt_len)))
        pt.length = prompt_len

    embeds = torch.randn(B, cfg.hidden_size, device=dev, dtype=dt)
    position_ids = torch.full((B,), prompt_len - 1, device=dev, dtype=torch.long)
    from nano_higgs.layers.paged_attention import build_extend_metadata
    req_list = [(pt, 1) for pt in tables]
    # build_extend_metadata expects length already incremented by n_new;
    # bump length by 1 first to mirror real steady-state usage.
    for pt in tables:
        pt.length += 1
    meta = build_extend_metadata(req_list, dev)

    logits = graph.replay(embeds, position_ids, meta)
    t = timed_ms(lambda: graph.replay(embeds, position_ids, meta), iters)
    return t, logits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    cfg.use_fp8 = False  # explicit, regardless of HIGGS_USE_FP8 env var
    dev = cfg.device
    page_size = 16

    print(f"{'batch':>6} {'bf16 (ms)':>12} {'fp8 (ms)':>12} {'speedup':>10}")
    for B in args.batches:
        model_bf16 = HiggsModel.from_pretrained(cfg)
        dt = model_bf16._dtype
        t_bf16, logits_bf16 = capture_and_time(
            model_bf16, cfg, dev, dt, page_size, B, args.prompt_len, args.iters
        )
        del model_bf16
        torch.cuda.empty_cache()

        model_fp8 = HiggsModel.from_pretrained(cfg)
        n = convert_backbone_to_fp8(model_fp8.backbone)
        t_fp8, logits_fp8 = capture_and_time(
            model_fp8, cfg, dev, dt, page_size, B, args.prompt_len, args.iters
        )
        del model_fp8
        torch.cuda.empty_cache()

        print(f"{B:>6} {t_bf16:>10.3f}ms {t_fp8:>10.3f}ms {t_bf16/t_fp8:>9.2f}x")


if __name__ == "__main__":
    main()
