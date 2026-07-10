#!/usr/bin/env python3
"""End-to-end correctness check for the paged backbone: prefill + a full AR
decode loop driven entirely through forward_extend/flashinfer, sampled with
the same batched_step_direct sampler, vocoded, and checked for natural EOC +
valid speech metrics (same bar used throughout this project).
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch

import flashinfer
from nano_higgs.config import HiggsConfig
from nano_higgs.layers.paged_attention import PagedKVPool, PageTable, build_extend_metadata
from nano_higgs.models.higgs import sampler as S
from nano_higgs.models.higgs.sampler import K_MAX, batched_step_direct
from nano_higgs.models.higgs.model import HiggsModel
from nano_higgs.models.higgs.text_tokenizer import HiggsTokenizerAdapter
from nano_higgs.models.higgs.delay_pattern import get_or_load_codec, reverse_delay_pattern, resolve_checkpoint
from transformers import AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    model = HiggsModel.from_pretrained(cfg)
    ckpt = resolve_checkpoint(args.model)
    tok = HiggsTokenizerAdapter(AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True))
    codec = get_or_load_codec(ckpt, cfg.device, cfg.dtype)
    dev = cfg.device
    dt = model._dtype
    H, KVH, Dh, N = cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.num_codebooks

    torch.manual_seed(args.seed)
    text = "Thank you for calling our support line today, how can I help you with your account?"
    ids = torch.tensor([tok.build_prompt(text)], dtype=torch.long, device=dev)
    T0 = ids.shape[1]
    embeds = model.embed_text(ids).squeeze(0)  # [T0, D]

    page_size = 16
    max_pages = math.ceil((T0 + args.max_new_tokens) / page_size) + 2
    pool = PagedKVPool(num_layers=cfg.num_layers, num_kv_heads=KVH, head_dim=Dh,
                        page_size=page_size, max_num_pages=max_pages, device=dev, dtype=dt)
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD")

    pt = PageTable(page_size=page_size)
    pt.pages.extend(pool.alloc(pt.pages_needed_for(T0)))
    pt.length = T0
    meta = build_extend_metadata([(pt, T0)], dev)
    wrapper.plan(meta["qo_indptr"], meta["kv_indptr"], meta["kv_indices"], meta["kv_last_page_len"],
                 H, KVH, Dh, page_size, causal=True, sm_scale=1 / math.sqrt(Dh), q_data_type=dt)
    position_ids = torch.arange(T0, device=dev, dtype=torch.long)
    hidden = model.forward_extend(embeds, position_ids, wrapper, pool.kv_cache, meta)[-1:]
    logits = model.head(hidden)  # [1, N, V]

    temp_t = torch.full((1,), 0.75, device=dev)
    top_k_t = torch.full((1,), 50, dtype=torch.long, device=dev)
    delay = torch.zeros(1, dtype=torch.long, device=dev)
    eoc = torch.full((1,), -1, dtype=torch.long, device=dev)
    done = torch.zeros(1, dtype=torch.bool, device=dev)
    last = torch.zeros(1, N, dtype=torch.long, device=dev)
    frame, delay, eoc, done, last = batched_step_direct(
        logits, delay, eoc, done, last, temperature=temp_t, top_p=None, top_k_buf=top_k_t,
    )
    frames = [frame]
    cur_len = T0
    step = 0
    while not bool(done[0]) and step < args.max_new_tokens - 1:
        pt.pages.extend(pool.alloc(pt.pages_needed_for(cur_len + 1)))
        pt.length = cur_len + 1
        meta = build_extend_metadata([(pt, 1)], dev)
        wrapper.plan(meta["qo_indptr"], meta["kv_indptr"], meta["kv_indices"], meta["kv_last_page_len"],
                     H, KVH, Dh, page_size, causal=True, sm_scale=1 / math.sqrt(Dh), q_data_type=dt)
        emb = model.embed_codes(last).to(dt)  # [1, D]
        position_ids = torch.tensor([cur_len], device=dev, dtype=torch.long)
        hidden = model.forward_extend(emb, position_ids, wrapper, pool.kv_cache, meta)
        logits = model.head(hidden)
        frame, delay, eoc, done, last = batched_step_direct(
            logits, delay, eoc, done, last, temperature=temp_t, top_p=None, top_k_buf=top_k_t,
        )
        frames.append(frame)
        cur_len += 1
        step += 1

    delayed = torch.stack(frames, dim=0).squeeze(1).to(torch.long)  # [L, N]
    print(f"generated frames={delayed.shape[0]} (natural EOC={not bool(step>=args.max_new_tokens-2)})")

    codes_TN = reverse_delay_pattern(delayed.to(dev))
    vocab = cfg.codebook_size - 2
    bad = (codes_TN >= vocab) | (codes_TN < 0)
    codes_TN = torch.where(bad, torch.zeros_like(codes_TN), codes_TN)
    wav = codec.decode(codes_TN).detach().to(torch.float32).cpu().numpy()

    zcr = (np.abs(np.diff(np.sign(wav))) > 0).mean()
    rms = np.sqrt((wav ** 2).mean())
    print(f"audio={len(wav)/cfg.sample_rate:.2f}s rms={rms:.4f} zcr={zcr:.4f} nan={np.isnan(wav).any()}")


if __name__ == "__main__":
    main()
