#!/usr/bin/env python3
"""Full-backbone (all 36 layers) teacher-forced cosine check: FP8 (W8A8)
vs bf16, on real prompts, via the SAME forward_extend path production
serving uses. Loads the model once in bf16, captures reference logits,
converts in-place to FP8, and compares logits on the identical input.

This is the accuracy gate before FP8 ever touches the CUDA-graph paths or
serving -- matches FlashRT's own validation methodology (teacher-forced
logits cosine similarity).
"""
from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F
import flashinfer

from nano_higgs.config import HiggsConfig
from nano_higgs.models.higgs.model import HiggsModel
from nano_higgs.models.higgs.text_tokenizer import HiggsTokenizerAdapter
from transformers import AutoTokenizer
from nano_higgs.layers.paged_attention import (
    PagedKVPool, PageTable, build_extend_metadata, build_position_ids,
)
from nano_higgs.layers.fp8_linear import convert_backbone_to_fp8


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


def forward_last_logits(model, cfg, dev, dt, page_size, sm_scale, ids):
    real_len = len(ids)
    pool = make_pool(cfg, 16, dev, dt)
    pt = PageTable(page_size)
    pt.pages.extend(pool.alloc(pt.pages_needed_for(real_len)))
    pt.length = real_len
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD")

    id_t = torch.tensor([ids], dtype=torch.long, device=dev)
    emb = model.embed_text(id_t).squeeze(0).to(dt)

    req_list = [(pt, real_len)]
    meta = build_extend_metadata(req_list, dev)
    position_ids = build_position_ids(req_list, dev)
    wrapper.plan(
        meta["qo_indptr"], meta["kv_indptr"], meta["kv_indices"], meta["kv_last_page_len"],
        cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, page_size,
        causal=True, sm_scale=sm_scale, q_data_type=dt,
    )
    hidden_flat = model.forward_extend(emb, position_ids, wrapper, pool.kv_cache, meta)
    return model.head(hidden_flat[real_len - 1 : real_len])  # [1, N, V]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    model = HiggsModel.from_pretrained(cfg)  # bf16 (cfg.use_fp8 not set here)
    tok = HiggsTokenizerAdapter(AutoTokenizer.from_pretrained(args.model, trust_remote_code=True))
    dev = cfg.device
    dt = model._dtype
    page_size = 16
    sm_scale = 1.0 / math.sqrt(cfg.head_dim)

    torch.manual_seed(0)
    ref_logits = {}
    for length, text in TEXTS.items():
        ids = tok.build_prompt(text)
        ref_logits[length] = forward_last_logits(model, cfg, dev, dt, page_size, sm_scale, ids).clone()

    print("Converting backbone to FP8...", flush=True)
    n = convert_backbone_to_fp8(model.backbone)
    print(f"Converted {n} layers.", flush=True)

    overall_min_cos = 1.0
    total_mismatches = 0
    total_argmax = 0
    for length, text in TEXTS.items():
        ids = tok.build_prompt(text)
        fp8_logits = forward_last_logits(model, cfg, dev, dt, page_size, sm_scale, ids)
        ref = ref_logits[length]

        cos = F.cosine_similarity(ref.float().flatten(), fp8_logits.float().flatten(), dim=0).item()
        argmax_ref = ref.float().argmax(dim=-1)
        argmax_fp8 = fp8_logits.float().argmax(dim=-1)
        mism = (argmax_ref != argmax_fp8).sum().item()
        n_codebooks = argmax_ref.numel()
        total_mismatches += mism
        total_argmax += n_codebooks
        overall_min_cos = min(overall_min_cos, cos)

        diff = (ref.float() - fp8_logits.float()).abs()
        print(f"char_length={length}: cosine={cos:.6f} argmax_mismatch={mism}/{n_codebooks} "
              f"max_abs_diff={diff.max().item():.3f} "
              f"ref_range=({ref.float().min().item():.1f},{ref.float().max().item():.1f})")

    print()
    print(f"Overall min cosine: {overall_min_cos:.6f}")
    print(f"Overall argmax mismatches: {total_mismatches}/{total_argmax}")
    # Bar: FlashRT reports ~1.0 teacher-forced cosine for their FP8 backbone;
    # 0.99+ with occasional argmax disagreement at near-tied logits is the
    # realistic bar for W8A8 (coarser per-tensor quantization than FlashRT's
    # likely per-channel/finer scheme) -- greedy decoding is inherently
    # chaotic under free-run regardless (see FlashRT's own writeup), so a
    # PERFECT argmax match isn't the right bar; high cosine is.
    if overall_min_cos >= 0.99:
        print("PASS (cosine >= 0.99)")
    else:
        print("FAIL (cosine < 0.99)")


if __name__ == "__main__":
    main()
