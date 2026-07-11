#!/usr/bin/env python3
"""Correctness check for PrefillCudaGraph vs eager forward_extend.

Runs the SAME real prompt through two independent, fresh PagedKVPool/
PageTable sets -- one driven eagerly (today's ContinuousEngine._tick prefill
branch, unpadded), one driven through PrefillCudaGraph.replay() (padded to a
bucket) -- and checks the hidden state / logits at the real last token match.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bucket", type=int, default=64)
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

    print("Capturing prefill CUDA graph...", flush=True)
    pool_g_cap = make_pool(cfg, 64, dev, dt)
    graph = PrefillCudaGraph(
        model, cfg, pool_g_cap.kv_cache, bucket_len=args.bucket,
        page_size=page_size, device=dev, dtype=dt,
    )
    dummy_pages = pool_g_cap.alloc(graph.P)
    graph.capture(dummy_pages)
    pool_g_cap.free(dummy_pages)
    print("Captured.", flush=True)

    # graph is keyed to pool_g_cap's kv_cache tensors (fixed addresses) -- reuse the SAME pool
    # for the real replay below (a fresh graph_test pool per text, sharing the captured kv_cache).
    max_abs_diff = 0.0
    total_argmax_mismatches = 0
    total_argmax = 0

    for length, text in TEXTS.items():
        ids = tok.build_prompt(text)
        real_len = len(ids)
        if real_len > args.bucket:
            print(f"char_length={length}: prompt_len={real_len} > bucket={args.bucket}, skipping")
            continue

        # -- eager reference path: fresh pool, unpadded --
        pool_e = make_pool(cfg, 16, dev, dt)
        pt_e = PageTable(page_size)
        pt_e.pages.extend(pool_e.alloc(pt_e.pages_needed_for(real_len)))
        pt_e.length = real_len
        wrapper_e = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD")

        id_t = torch.tensor([ids], dtype=torch.long, device=dev)
        emb = model.embed_text(id_t).squeeze(0).to(dt)  # [real_len, D]

        req_list_e = [(pt_e, real_len)]
        meta_e = build_extend_metadata(req_list_e, dev)
        position_ids_e = build_position_ids(req_list_e, dev)
        wrapper_e.plan(
            meta_e["qo_indptr"], meta_e["kv_indptr"], meta_e["kv_indices"], meta_e["kv_last_page_len"],
            cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, page_size,
            causal=True, sm_scale=sm_scale, q_data_type=dt,
        )
        hidden_flat_e = model.forward_extend(emb, position_ids_e, wrapper_e, pool_e.kv_cache, meta_e)
        logits_eager = model.head(hidden_flat_e[real_len - 1 : real_len])

        # -- graph path: fresh page table on the SAME pool the graph was captured against --
        pt_g = PageTable(page_size)
        pt_g.length = graph.L
        n_pages = pt_g.pages_needed_for(graph.L)
        pt_g.pages.extend(pool_g_cap.alloc(n_pages))
        kv_meta_g = build_extend_metadata([(pt_g, graph.L)], dev)

        embeds_padded = torch.zeros(graph.L, cfg.hidden_size, device=dev, dtype=dt)
        embeds_padded[:real_len] = emb
        hidden_full_g = graph.replay(embeds_padded, kv_meta_g)
        logits_graph = model.head(hidden_full_g[real_len - 1 : real_len].clone())
        pool_g_cap.free(pt_g.pages)

        diff = (logits_eager.float() - logits_graph.float()).abs()
        abs_diff = diff.max().item()
        max_abs_diff = max(max_abs_diff, abs_diff)
        argmax_e = logits_eager.float().argmax(dim=-1)
        argmax_g = logits_graph.float().argmax(dim=-1)
        mism = (argmax_e != argmax_g).sum().item()
        total_argmax_mismatches += mism
        total_argmax += argmax_e.numel()
        worst = diff.argmax()
        print(f"char_length={length} prompt_len={real_len} bucket={args.bucket}: "
              f"max_abs_diff={abs_diff:.6f} argmax_mismatch={mism}/{argmax_e.numel()} "
              f"logit_at_worst=(eager={logits_eager.float().flatten()[worst].item():.4f}, "
              f"graph={logits_graph.float().flatten()[worst].item():.4f}) "
              f"logit_range=({logits_eager.float().min().item():.2f},{logits_eager.float().max().item():.2f})")

    print()
    print(f"Overall max_abs_diff={max_abs_diff:.6f}")
    print(f"Argmax mismatches: {total_argmax_mismatches}/{total_argmax}")
    if total_argmax_mismatches == 0:
        print("PASS")
    else:
        print("FAIL")


if __name__ == "__main__":
    main()
