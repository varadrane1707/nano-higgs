#!/usr/bin/env python3
"""Correctness check for PrefillCudaGraph at batch_size > 1 (a burst of
several simultaneous fresh admissions sharing one graph, now also sharing
the engine's single flashinfer workspace buffer across ALL captured graphs).

The single-admission case is covered by test_prefill_cuda_graph.py. This
checks the risk a burst introduces: that concatenating several DIFFERENT-
length real requests into one graph call doesn't cross-contaminate between
them, AND that sharing one workspace tensor across multiple captured graphs
(this test captures two: burst=1 and burst=3) doesn't corrupt either one.
Each burst member is compared against its OWN independent eager computation
on a fresh, isolated pool.
"""
from __future__ import annotations

import argparse
import math

import torch
import flashinfer

from nano_higgs.config import HiggsConfig
from nano_higgs.models.higgs.model import HiggsModel
from nano_higgs.models.higgs.text_tokenizer import HiggsTokenizerAdapter
from transformers import AutoTokenizer
from nano_higgs.layers.paged_attention import (
    PagedKVPool, PageTable, build_extend_metadata, build_position_ids,
)
from nano_higgs.engine.decode_graph import PrefillCudaGraph


TEXTS = {
    50: "नमस्ते जी, thank you for calling, कैसे मदद करूँ?",
    100: "नमस्ते जी, thank you for calling our support line today, मैं आपकी किस प्रकार सहायता कर सकता हूँ?",
    150: "नमस्ते जी, thank you for calling our customer support line today, मैं आपकी सहायता करने में बहुत खुशी होगी, please share your order number now.",
    200: "नमस्ते जी, thank you so much for calling our customer support line today, मुझे आपकी सहायता करने में बहुत ज़्यादा खुशी होगी, could you please share your order number with me right now अभी?",
}


def make_pool(cfg, max_num_pages, device, dtype):
    return PagedKVPool(
        num_layers=cfg.num_layers, num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim, page_size=16, max_num_pages=max_num_pages,
        device=device, dtype=dtype,
    )


def eager_hidden_last(model, cfg, dev, dt, page_size, sm_scale, workspace, ids):
    real_len = len(ids)
    pool_e = make_pool(cfg, 16, dev, dt)
    pt_e = PageTable(page_size)
    pt_e.pages.extend(pool_e.alloc(pt_e.pages_needed_for(real_len)))
    pt_e.length = real_len
    wrapper_e = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD")

    id_t = torch.tensor([ids], dtype=torch.long, device=dev)
    emb = model.embed_text(id_t).squeeze(0).to(dt)

    req_list_e = [(pt_e, real_len)]
    meta_e = build_extend_metadata(req_list_e, dev)
    position_ids_e = build_position_ids(req_list_e, dev)
    wrapper_e.plan(
        meta_e["qo_indptr"], meta_e["kv_indptr"], meta_e["kv_indices"], meta_e["kv_last_page_len"],
        cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, page_size,
        causal=True, sm_scale=sm_scale, q_data_type=dt,
    )
    hidden_flat_e = model.forward_extend(emb, position_ids_e, wrapper_e, pool_e.kv_cache, meta_e)
    return model.head(hidden_flat_e[real_len - 1 : real_len]), emb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bucket", type=int, default=96)
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    model = HiggsModel.from_pretrained(cfg)
    tok = HiggsTokenizerAdapter(AutoTokenizer.from_pretrained(args.model, trust_remote_code=True))
    dev = cfg.device
    dt = model._dtype
    page_size = 16
    sm_scale = 1.0 / math.sqrt(cfg.head_dim)
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)

    pool_g = make_pool(cfg, 64, dev, dt)

    # Capture TWO graphs (burst=1 and burst=3) sharing the SAME workspace,
    # exactly like ContinuousEngine does now -- the thing that changed.
    print("Capturing burst=1 graph...", flush=True)
    graph1 = PrefillCudaGraph(
        model, cfg, pool_g.kv_cache, batch_size=1, bucket_len=args.bucket,
        page_size=page_size, device=dev, dtype=dt, workspace=workspace,
    )
    dummy1 = pool_g.alloc(1 * graph1.P)
    graph1.capture(dummy1)
    pool_g.free(dummy1)

    print("Capturing burst=3 graph (shares workspace with burst=1)...", flush=True)
    graph3 = PrefillCudaGraph(
        model, cfg, pool_g.kv_cache, batch_size=3, bucket_len=args.bucket,
        page_size=page_size, device=dev, dtype=dt, workspace=workspace,
    )
    dummy3 = pool_g.alloc(3 * graph3.P)
    graph3.capture(dummy3)
    pool_g.free(dummy3)
    print("Captured both.", flush=True)

    total_mismatches = 0
    total_argmax = 0
    max_abs_diff = 0.0

    # -- burst=1 sanity check (shared workspace didn't break the simple case) --
    ids = tok.build_prompt(TEXTS[100])
    real_len = len(ids)
    logits_e, emb = eager_hidden_last(model, cfg, dev, dt, page_size, sm_scale, workspace, ids)
    L = graph1.L
    embeds_padded = torch.zeros(L, cfg.hidden_size, device=dev, dtype=dt)
    embeds_padded[:real_len] = emb
    pt_g = PageTable(page_size)
    n_pages = pt_g.pages_needed_for(L)
    pt_g.pages.extend(pool_g.alloc(n_pages))
    kv_indices = torch.tensor(pt_g.pages, device=dev, dtype=torch.int32)
    hidden_full = graph1.replay(embeds_padded, kv_indices)
    logits_g = model.head(hidden_full[real_len - 1 : real_len])
    diff = (logits_e.float() - logits_g.float()).abs()
    max_abs_diff = max(max_abs_diff, diff.max().item())
    mism = (logits_e.float().argmax(-1) != logits_g.float().argmax(-1)).sum().item()
    total_mismatches += mism
    total_argmax += 8
    pool_g.free(pt_g.pages)
    print(f"burst=1: max_abs_diff={diff.max().item():.6f} argmax_mismatch={mism}/8")

    # -- burst=3, three DIFFERENT-length real requests --
    burst_lengths = [50, 100, 150]
    burst_ids = [tok.build_prompt(TEXTS[k]) for k in burst_lengths]
    B = len(burst_ids)
    L = graph3.L
    embeds_padded = torch.zeros(B * L, cfg.hidden_size, device=dev, dtype=dt)
    kv_indices_parts = []
    real_lens = []
    eager_logits = []
    for i, ids in enumerate(burst_ids):
        real_len = len(ids)
        real_lens.append(real_len)
        logits_e, emb = eager_hidden_last(model, cfg, dev, dt, page_size, sm_scale, workspace, ids)
        eager_logits.append(logits_e)
        embeds_padded[i * L : i * L + real_len] = emb
        pt_g = PageTable(page_size)
        n_pages = pt_g.pages_needed_for(L)
        pt_g.pages.extend(pool_g.alloc(n_pages))
        kv_indices_parts.append(torch.tensor(pt_g.pages, device=dev, dtype=torch.int32))
    kv_indices_concat = torch.cat(kv_indices_parts, dim=0)
    hidden_full = graph3.replay(embeds_padded, kv_indices_concat)

    for i, real_len in enumerate(real_lens):
        hidden_last_g = hidden_full[i * L + real_len - 1 : i * L + real_len]
        logits_g = model.head(hidden_last_g)
        logits_e = eager_logits[i]
        diff = (logits_e.float() - logits_g.float()).abs()
        max_abs_diff = max(max_abs_diff, diff.max().item())
        mism = (logits_e.float().argmax(-1) != logits_g.float().argmax(-1)).sum().item()
        total_mismatches += mism
        total_argmax += 8
        print(f"burst=3 slot {i} (char_length={burst_lengths[i]} prompt_len={real_len}): "
              f"max_abs_diff={diff.max().item():.6f} argmax_mismatch={mism}/8")

    print()
    print(f"Overall max_abs_diff={max_abs_diff:.6f}")
    print(f"Argmax mismatches: {total_mismatches}/{total_argmax}")
    print("PASS" if total_mismatches == 0 else "FAIL")


if __name__ == "__main__":
    main()
