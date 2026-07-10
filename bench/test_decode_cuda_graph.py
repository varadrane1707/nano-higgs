#!/usr/bin/env python3
"""Correctness + speedup check for DecodeCudaGraph vs eager forward_extend.

Runs the SAME sequence of decode ticks (growing per-request length) through
two independent, identically-seeded PagedKVPool/PageTable sets -- one driven
eagerly (today's ContinuousEngine._tick path), one driven through
DecodeCudaGraph.replay() -- and checks the logits match at every tick.
"""
from __future__ import annotations

import argparse
import math
import time

import torch
import flashinfer

from nano_higgs.config import HiggsConfig
from nano_higgs.models.higgs.model import HiggsModel
from nano_higgs.layers.paged_attention import (
    PagedKVPool, PageTable, build_extend_metadata, build_position_ids,
)
from nano_higgs.engine.decode_graph import DecodeCudaGraph


def make_pool(cfg, max_num_pages, device, dtype):
    return PagedKVPool(
        num_layers=cfg.num_layers, num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim, page_size=16, max_num_pages=max_num_pages,
        device=device, dtype=dtype,
    )


def eager_tick(model, cfg, pool, tables, embeds_by_slot, wrapper, sm_scale, dt, dev):
    req_list = []
    embeds_list = []
    for i, pt in enumerate(tables):
        emb = embeds_by_slot[i]
        n_pages = pt.pages_needed_for(pt.length + 1)
        pt.pages.extend(pool.alloc(n_pages))
        pt.length += 1
        req_list.append((pt, 1))
        embeds_list.append(emb)
    embeds_flat = torch.cat(embeds_list, dim=0).to(dt)
    meta = build_extend_metadata(req_list, dev)
    position_ids = build_position_ids(req_list, dev)
    wrapper.plan(
        meta["qo_indptr"], meta["kv_indptr"], meta["kv_indices"], meta["kv_last_page_len"],
        cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, 16,
        causal=True, sm_scale=sm_scale, q_data_type=dt,
    )
    hidden_flat = model.forward_extend(embeds_flat, position_ids, wrapper, pool.kv_cache, meta)
    last_idx = meta["qo_indptr"][1:] - 1
    logits = model.head(hidden_flat[last_idx])
    return logits, meta, position_ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--ticks", type=int, default=20)
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    model = HiggsModel.from_pretrained(cfg)
    dev = cfg.device
    dt = model._dtype
    B = args.batch
    page_size = 16
    max_pages_per_seq = math.ceil(1200 / page_size)
    sm_scale = 1.0 / math.sqrt(cfg.head_dim)

    torch.manual_seed(0)

    # -- eager reference path --
    pool_e = make_pool(cfg, B * max_pages_per_seq, dev, dt)
    tables_e = [PageTable(page_size) for _ in range(B)]
    for pt in tables_e:
        pt.pages.extend(pool_e.alloc(pt.pages_needed_for(args.prompt_len)))
        pt.length = args.prompt_len
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper_e = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD")

    # -- graph path --
    pool_g = make_pool(cfg, B * max_pages_per_seq, dev, dt)
    graph = DecodeCudaGraph(
        model, cfg, pool_g.kv_cache, batch_size=B, max_pages_per_seq=max_pages_per_seq,
        page_size=page_size, device=dev, dtype=dt,
    )
    print("Capturing CUDA graph...", flush=True)
    dummy_pages = pool_g.alloc(B)  # scratch, freed right after capture
    graph.capture(dummy_pages)
    pool_g.free(dummy_pages)
    print("Captured.", flush=True)

    # Real prefill allocation happens AFTER capture/free, so it can reuse
    # those same freed scratch pages -- capture must never leave state that
    # a real request's page allocation could collide with.
    tables_g = [PageTable(page_size) for _ in range(B)]
    for pt in tables_g:
        pt.pages.extend(pool_g.alloc(pt.pages_needed_for(args.prompt_len)))
        pt.length = args.prompt_len

    max_abs_diff = 0.0
    max_rel_diff = 0.0
    total_argmax_mismatches = 0
    total_argmax = 0
    eager_times = []
    graph_times = []

    for t in range(args.ticks):
        # SAME random embeds fed into both paths this tick (simulates the
        # same sampled last_codes token embedding across both runs).
        fake_embeds = [
            torch.randn(1, cfg.hidden_size, device=dev, dtype=dt) for _ in range(B)
        ]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits_eager, meta_e, _ = eager_tick(
            model, cfg, pool_e, tables_e, fake_embeds, wrapper_e, sm_scale, dt, dev
        )
        torch.cuda.synchronize()
        eager_times.append(time.perf_counter() - t0)

        # Mirror the SAME page allocation onto the graph-path tables so both
        # sides have identical page layouts (deterministic LIFO allocator ->
        # this is redundant given identical alloc order, but explicit builds
        # confidence rather than assuming it).
        req_list_g = []
        embeds_list_g = []
        for i, pt in enumerate(tables_g):
            n_pages = pt.pages_needed_for(pt.length + 1)
            pt.pages.extend(pool_g.alloc(n_pages))
            pt.length += 1
            req_list_g.append((pt, 1))
            embeds_list_g.append(fake_embeds[i])
        embeds_flat_g = torch.cat(embeds_list_g, dim=0).to(dt)
        meta_g = build_extend_metadata(req_list_g, dev)
        position_ids_g = build_position_ids(req_list_g, dev)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits_graph = graph.replay(embeds_flat_g, position_ids_g, meta_g)
        torch.cuda.synchronize()
        graph_times.append(time.perf_counter() - t0)

        diff = (logits_eager.float() - logits_graph.float()).abs()
        abs_diff = diff.max().item()
        rel_diff = (diff / (logits_eager.float().abs() + 1e-6)).max().item()
        max_abs_diff = max(max_abs_diff, abs_diff)
        max_rel_diff = max(max_rel_diff, rel_diff)
        argmax_e = logits_eager.float().argmax(dim=-1)
        argmax_g = logits_graph.float().argmax(dim=-1)
        mism = (argmax_e != argmax_g).sum().item()
        total_argmax_mismatches += mism
        total_argmax += argmax_e.numel()
        print(f"tick {t}: max_abs_diff={abs_diff:.6f} max_rel_diff={rel_diff:.6f} "
              f"argmax_mismatch={mism}/{argmax_e.numel()} "
              f"eager={eager_times[-1]*1000:.2f}ms graph={graph_times[-1]*1000:.2f}ms")

    print()
    print(f"Overall max_abs_diff={max_abs_diff:.6f} max_rel_diff={max_rel_diff:.6f}")
    print(f"Argmax mismatches: {total_argmax_mismatches}/{total_argmax} "
          f"({100*total_argmax_mismatches/total_argmax:.2f}%)")
    print(f"Eager avg (last {args.ticks-3}): {sum(eager_times[3:])/len(eager_times[3:])*1000:.3f}ms")
    print(f"Graph avg (last {args.ticks-3}): {sum(graph_times[3:])/len(graph_times[3:])*1000:.3f}ms")
    print(f"Speedup: {sum(eager_times[3:])/sum(graph_times[3:]):.2f}x")


if __name__ == "__main__":
    main()
