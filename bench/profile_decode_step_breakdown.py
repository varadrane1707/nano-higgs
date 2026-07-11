#!/usr/bin/env python3
"""CUDA-event breakdown of one steady-state GRAPHED continuous-batching
decode tick: backbone+head (DecodeCudaGraph.replay, what's actually captured)
vs sampler (batched_step_direct, which is NEVER captured -- it always runs
eagerly on the graph's output logits, every tick) vs host-side per-tick
bookkeeping (embed gather + metadata build, also always eager). Answers:
where would a fused Triton sampler kernel (IMPLEMENTATION_PLAN.md's
unstarted Phase 5) actually move the needle, at the batch sizes (32, 64)
relevant to the c=48/64 concurrency that 15 RPS implies.
"""
from __future__ import annotations

import argparse
import math

import torch

from nano_higgs.config import HiggsConfig
from nano_higgs.models.higgs.model import HiggsModel
from nano_higgs.models.higgs.sampler import HiggsBatchedSamplerState, batched_step_direct
from nano_higgs.layers.paged_attention import (
    PagedKVPool, PageTable, build_extend_metadata, build_position_ids,
)
from nano_higgs.engine.decode_graph import DecodeCudaGraph


def timed_ms(fn, iters: int, warmup: int = 10) -> float:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    model = HiggsModel.from_pretrained(cfg)
    dev = cfg.device
    dt = model._dtype
    N = cfg.num_codebooks
    page_size = 16

    print(f"{'batch':>6} {'bookkeeping':>14} {'graph(bb+head)':>16} {'sampler':>10} {'total':>10}")

    for B in args.batches:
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
            pt.pages.extend(pool.alloc(pt.pages_needed_for(args.prompt_len)))
            pt.length = args.prompt_len  # fixed -- steady state, not simulating real growth

        sampler_pool = HiggsBatchedSamplerState(B, N, device=dev)
        for i in range(B):
            sampler_pool.reset_row(i)
        active_t = torch.arange(B, device=dev)

        # -- phase 1a: TODAY's bookkeeping -- one `embed_codes` call PER
        # REQUEST in a Python loop (`_tick`'s actual current pattern).
        def bookkeeping_loop():
            req_list = []
            embeds_list = []
            for pt in tables:
                last = sampler_pool.last_codes[0:1]
                emb = model.embed_codes(last).to(dt)
                embeds_list.append(emb)
                req_list.append((pt, 1))
            embeds_flat = torch.cat(embeds_list, dim=0).to(dt)
            meta = build_extend_metadata(req_list, dev)
            position_ids = build_position_ids(req_list, dev)
            return embeds_flat, position_ids, meta

        # -- phase 1b: CANDIDATE fix -- gather all active slots' last_codes
        # in one indexing op, ONE batched `embed_codes` call for the whole
        # tick instead of B separate ones. Metadata construction unchanged.
        def bookkeeping_batched():
            last_batch = sampler_pool.last_codes[active_t]  # [B, N]
            emb_batch = model.embed_codes(last_batch).to(dt)  # [B, D]
            req_list = [(pt, 1) for pt in tables]
            meta = build_extend_metadata(req_list, dev)
            position_ids = build_position_ids(req_list, dev)
            return emb_batch, position_ids, meta

        t_bookkeeping_loop = timed_ms(bookkeeping_loop, args.iters)
        t_bookkeeping_batched = timed_ms(bookkeeping_batched, args.iters)
        embeds_flat, position_ids, meta = bookkeeping_batched()
        t_bookkeeping = t_bookkeeping_batched
        print(f"       [bookkeeping A/B] loop={t_bookkeeping_loop:.3f}ms  "
              f"batched={t_bookkeeping_batched:.3f}ms  "
              f"speedup={t_bookkeeping_loop/t_bookkeeping_batched:.2f}x")

        # -- phase 2: graph replay (backbone + head) -- what's ACTUALLY
        # inside the CUDA graph.
        t_graph = timed_ms(lambda: graph.replay(embeds_flat, position_ids, meta), args.iters)
        logits = graph.replay(embeds_flat, position_ids, meta)

        # -- phase 3: sampler -- NEVER captured, always eager, every tick.
        def sampler_step():
            batched_step_direct(
                logits, sampler_pool.delay_count[active_t], sampler_pool.eoc_countdown[active_t],
                sampler_pool.generation_done[active_t], sampler_pool.last_codes[active_t],
                temperature=sampler_pool.temperature[active_t], top_p=None,
                top_k_buf=sampler_pool.top_k[active_t],
            )
        t_sampler = timed_ms(sampler_step, args.iters)

        total = t_bookkeeping + t_graph + t_sampler
        print(f"{B:>6} {t_bookkeeping:>12.3f}ms {t_graph:>14.3f}ms {t_sampler:>8.3f}ms {total:>8.3f}ms")
        print(f"       ({100*t_bookkeeping/total:>5.1f}%)      ({100*t_graph/total:>5.1f}%)      "
              f"({100*t_sampler/total:>5.1f}%)")


if __name__ == "__main__":
    main()
