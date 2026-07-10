#!/usr/bin/env python3
"""torch.profiler breakdown of one steady-state continuous-batching decode
tick (ContinuousEngine._tick, eager forward_extend) at a target batch size,
to find where the extra cost vs the CUDA-graph'd dense path actually goes
before deciding what to kernel-optimize.
"""
from __future__ import annotations

import argparse
import math

import torch
from torch.profiler import ProfilerActivity, profile

from nano_higgs.config import HiggsConfig
from nano_higgs.models.higgs.model import HiggsModel
from nano_higgs.models.higgs.sampler import HiggsBatchedSamplerState, batched_step_direct
from nano_higgs.layers.paged_attention import (
    PagedKVPool, PageTable, build_extend_metadata, build_position_ids,
)

import flashinfer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--page-size", type=int, default=16)
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    model = HiggsModel.from_pretrained(cfg)
    dev = cfg.device
    dt = model._dtype
    B = args.batch
    N = cfg.num_codebooks
    page_size = args.page_size

    max_num_pages = math.ceil(B * 1200 / page_size) + B
    pool = PagedKVPool(
        num_layers=cfg.num_layers, num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim, page_size=page_size, max_num_pages=max_num_pages,
        device=dev, dtype=dt,
    )
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD")
    sm_scale = 1.0 / math.sqrt(cfg.head_dim)

    sampler_pool = HiggsBatchedSamplerState(B, N, device=dev)
    tables = [PageTable(page_size) for _ in range(B)]

    # Fake-prefill every slot to `prompt_len` tokens so we're purely
    # measuring steady-state single-token decode ticks (the common case
    # under sustained load), not the one-off prefill cost.
    for pt in tables:
        pt.pages.extend(pool.alloc(pt.pages_needed_for(args.prompt_len)))
        pt.length = args.prompt_len
    for i in range(B):
        sampler_pool.reset_row(i)

    def run_tick():
        req_list = []
        embeds_list = []
        for i, pt in enumerate(tables):
            last = sampler_pool.last_codes[i : i + 1]
            emb = model.embed_codes(last).to(dt)
            embeds_list.append(emb)
            n_pages = pt.pages_needed_for(pt.length + 1)
            pt.pages.extend(pool.alloc(n_pages))
            pt.length += 1
            req_list.append((pt, 1))

        embeds_flat = torch.cat(embeds_list, dim=0).to(dt)
        meta = build_extend_metadata(req_list, dev)
        position_ids = build_position_ids(req_list, dev)
        wrapper.plan(
            meta["qo_indptr"], meta["kv_indptr"], meta["kv_indices"], meta["kv_last_page_len"],
            cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, page_size,
            causal=True, sm_scale=sm_scale, q_data_type=dt,
        )
        hidden_flat = model.forward_extend(embeds_flat, position_ids, wrapper, pool.kv_cache, meta)
        last_idx = meta["qo_indptr"][1:] - 1
        hidden_last = hidden_flat[last_idx]
        logits = model.head(hidden_last)

        active_t = torch.arange(B, device=dev)
        p = sampler_pool
        frame, new_delay, new_eoc, new_done, new_last = batched_step_direct(
            logits, p.delay_count[active_t], p.eoc_countdown[active_t],
            p.generation_done[active_t], p.last_codes[active_t],
            temperature=p.temperature[active_t], top_p=None, top_k_buf=p.top_k[active_t],
        )
        p.delay_count[active_t] = new_delay.to(p.delay_count.dtype)
        p.eoc_countdown[active_t] = new_eoc.to(p.eoc_countdown.dtype)
        p.generation_done[active_t] = new_done
        p.last_codes[active_t] = new_last.to(p.last_codes.dtype)

    # warmup
    for _ in range(5):
        run_tick()
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(10):
            run_tick()
        torch.cuda.synchronize()

    print(f"=== batch={B} prompt_len={args.prompt_len} steady-state decode tick ===")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
    print()
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))

    events = prof.key_averages()
    total_cuda = sum(e.cuda_time_total for e in events if e.cuda_time_total > 0)
    total_cpu = sum(e.self_cpu_time_total for e in events)
    print(f"\nSum cuda_time_total across ops (10 ticks): {total_cuda/1000:.2f} ms  -> {total_cuda/10/1000:.3f} ms/tick")
    print(f"Sum self_cpu_time_total across ops (10 ticks): {total_cpu/1000:.2f} ms -> {total_cpu/10/1000:.3f} ms/tick")


if __name__ == "__main__":
    main()
