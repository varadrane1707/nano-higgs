#!/usr/bin/env python3
"""Verify HiggsModel.forward_extend (paged, flashinfer) matches the already-
validated dense path (run_prefill_static / decode_step_static) for both a
prefill call and a subsequent decode call, single request.
"""
from __future__ import annotations

import argparse
import math

import torch

import flashinfer
from nano_higgs.config import HiggsConfig
from nano_higgs.layers.paged_attention import PagedKVPool, PageTable, build_extend_metadata
from nano_higgs.models.higgs.model import HiggsModel
from nano_higgs.models.higgs.text_tokenizer import HiggsTokenizerAdapter
from transformers import AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    model = HiggsModel.from_pretrained(cfg)
    tok = HiggsTokenizerAdapter(AutoTokenizer.from_pretrained(args.model, trust_remote_code=True))
    dev = cfg.device
    dt = model._dtype
    H, KVH, Dh = cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim

    text = "Thank you for calling our support line today, how can I help you with your account?"
    ids = torch.tensor([tok.build_prompt(text)], dtype=torch.long, device=dev)
    T0 = ids.shape[1]
    embeds = model.embed_text(ids)  # [1, T0, D]

    # ---- dense reference (already validated correct) ----
    cache = model.new_static_cache(batch_size=1, max_cache_len=T0 + 8)
    hidden_dense_prefill = model.run_prefill_static(embeds, cache)  # [1, D]
    dummy_last = torch.zeros(1, cfg.num_codebooks, dtype=torch.long, device=dev)
    emb2 = model.embed_codes(dummy_last).unsqueeze(1).to(dt)
    cache_position = torch.tensor([T0], device=dev)
    hidden_dense_decode = model.decode_step_static(emb2, cache, cache_position)  # [1, D]

    # ---- paged path ----
    pool = PagedKVPool(
        num_layers=cfg.num_layers, num_kv_heads=KVH, head_dim=Dh,
        page_size=16, max_num_pages=8, device=dev, dtype=dt,
    )
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD")

    pt = PageTable(page_size=16)
    n_pages = pt.pages_needed_for(T0)
    pt.pages.extend(pool.alloc(n_pages))
    pt.length = T0
    meta = build_extend_metadata([(pt, T0)], dev)
    wrapper.plan(
        meta["qo_indptr"], meta["kv_indptr"], meta["kv_indices"], meta["kv_last_page_len"],
        H, KVH, Dh, 16, causal=True, sm_scale=1 / math.sqrt(Dh), q_data_type=dt,
    )
    position_ids = torch.arange(T0, device=dev, dtype=torch.long)
    hidden_flat = model.forward_extend(
        embeds.squeeze(0), position_ids, wrapper, pool.kv_cache, meta,
    )
    hidden_paged_prefill = hidden_flat[-1:]  # last token's hidden state, [1, D]

    diff_prefill = (hidden_dense_prefill.float() - hidden_paged_prefill.float()).abs()
    print(f"PREFILL  max_abs_diff={diff_prefill.max().item():.6f} mean={diff_prefill.mean().item():.6f}")

    # decode: one more token
    n_pages2 = pt.pages_needed_for(T0 + 1)
    pt.pages.extend(pool.alloc(n_pages2))
    pt.length = T0 + 1
    meta2 = build_extend_metadata([(pt, 1)], dev)
    wrapper.plan(
        meta2["qo_indptr"], meta2["kv_indptr"], meta2["kv_indices"], meta2["kv_last_page_len"],
        H, KVH, Dh, 16, causal=True, sm_scale=1 / math.sqrt(Dh), q_data_type=dt,
    )
    position_ids2 = torch.tensor([T0], device=dev, dtype=torch.long)
    hidden_flat2 = model.forward_extend(
        emb2.squeeze(1), position_ids2, wrapper, pool.kv_cache, meta2,
    )
    diff_decode = (hidden_dense_decode.float() - hidden_flat2.float()).abs()
    print(f"DECODE   max_abs_diff={diff_decode.max().item():.6f} mean={diff_decode.mean().item():.6f}")


if __name__ == "__main__":
    main()
