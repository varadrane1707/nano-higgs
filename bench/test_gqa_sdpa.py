#!/usr/bin/env python3
"""Does SDPA enable_gqa=True (with the flash-attention backend explicitly
selected) avoid the repeat_kv materializing copy at our decode shapes
(B=160, Q_heads=32, KV_heads=8, head_dim=128, key_len=896, query_len=1)?
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

B, QH, KVH, D, L = 160, 32, 8, 128, 896
dev = "cuda"
dt = torch.bfloat16

q = torch.randn(B, QH, 1, D, device=dev, dtype=dt)
k = torch.randn(B, KVH, L, D, device=dev, dtype=dt)
v = torch.randn(B, KVH, L, D, device=dev, dtype=dt)


def repeat_kv(x, n_rep):
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def bench(fn, n=30):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


# baseline: manual repeat_kv + plain SDPA (mirrors current HF path)
def via_repeat_kv():
    kk = repeat_kv(k, QH // KVH)
    vv = repeat_kv(v, QH // KVH)
    return F.scaled_dot_product_attention(q, kk, vv, is_causal=False)


print(f"repeat_kv + SDPA (default backend): {bench(via_repeat_kv):.3f} ms")

for backend, name in [
    (SDPBackend.FLASH_ATTENTION, "FLASH_ATTENTION"),
    (SDPBackend.EFFICIENT_ATTENTION, "EFFICIENT_ATTENTION"),
    (SDPBackend.CUDNN_ATTENTION, "CUDNN_ATTENTION"),
    (SDPBackend.MATH, "MATH"),
]:
    def via_gqa():
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)

    try:
        ms = bench(via_gqa)
        print(f"enable_gqa=True, backend={name}: {ms:.3f} ms")
    except Exception as e:
        print(f"enable_gqa=True, backend={name}: FAILED ({type(e).__name__}: {e})")
