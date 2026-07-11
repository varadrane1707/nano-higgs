# SPDX-License-Identifier: Apache-2.0
"""Fused RMSNorm + FP8 row-wise quantization Triton kernel.

Why this exists: the naive FP8Linear (torch._scaled_mm per projection, with
its OWN separate amax-reduce + divide + cast every call) measured 0.83x --
a REGRESSION vs bf16 -- on the real CUDA-graph decode step
(bench/test_fp8_decode_graph_speed.py). Root cause: 252 projections/tick
(7 per layer * 36 layers), each paying ~4 kernel launches (RMSNorm's own
sub-kernels + amax/divide/cast) instead of bf16's 1 GEMM launch -- ~1000
kernel launches/tick instead of 252, and kernel-launch overhead (real even
inside a captured CUDA graph, just far cheaper than eager dispatch) ate the
bandwidth savings from halved weight bytes.

This kernel fuses input_layernorm/post_attention_layernorm's RMSNorm WITH
the per-row (per-token) FP8 quantization into ONE kernel launch, computed
ONCE and reused for all three of q/k/v_proj (or gate/up_proj) that read the
same normed input in Qwen3's architecture -- cutting quantization-kernel
launches from 7/layer down to 2 fused (input_layernorm, post_attention_
layernorm) + 2 standalone (o_proj's and down_proj's inputs aren't RMSNorm
outputs, so they still use plain quantize_fp8_rowwise below, itself a single
kernel instead of separate amax/divide/cast torch ops).

Per-row (per-token) activation scale + per-output-channel weight scale
(torch._scaled_mm's "RowWise" mode) is used throughout instead of a single
per-tensor scale -- it's the same or better accuracy (finer granularity)
and is what makes a single-pass fused kernel possible (no cross-row
reduction needed, each row's normalization + quantization is independent).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_fp8_kernel(
    x_ptr, weight_ptr, out_ptr, scale_ptr,
    n_cols, eps,
    stride_x_row, stride_out_row,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_SIZE)
    mask = col < n_cols

    x = tl.load(x_ptr + row * stride_x_row + col, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(variance + eps)
    w = tl.load(weight_ptr + col, mask=mask, other=0.0).to(tl.float32)
    normed = x * rstd * w

    amax = tl.max(tl.abs(normed), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-6)
    q = normed / scale

    tl.store(out_ptr + row * stride_out_row + col, q.to(tl.float8e4nv), mask=mask)
    tl.store(scale_ptr + row, scale)


@triton.jit
def _quantize_fp8_kernel(
    x_ptr, out_ptr, scale_ptr,
    n_cols,
    stride_x_row, stride_out_row,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_SIZE)
    mask = col < n_cols

    x = tl.load(x_ptr + row * stride_x_row + col, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-6)
    q = x / scale

    tl.store(out_ptr + row * stride_out_row + col, q.to(tl.float8e4nv), mask=mask)
    tl.store(scale_ptr + row, scale)


def rmsnorm_fp8_quant(
    x: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`x`: [M, D] bf16. Returns (x_fp8 [M, D] float8_e4m3fn, row_scale [M, 1] float32),
    equivalent to `to_fp8_rowwise(rmsnorm(x, weight, eps), dim=1)` but one kernel."""
    M, D = x.shape
    out = torch.empty(M, D, device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(M, 1, device=x.device, dtype=torch.float32)
    BLOCK_SIZE = triton.next_power_of_2(D)
    _rmsnorm_fp8_kernel[(M,)](
        x, weight, out, scale, D, eps,
        x.stride(0), out.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out, scale


def quantize_fp8_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`x`: [M, D] bf16. Returns (x_fp8 [M, D], row_scale [M, 1]), one kernel
    instead of separate amax/divide/cast torch ops."""
    M, D = x.shape
    out = torch.empty(M, D, device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(M, 1, device=x.device, dtype=torch.float32)
    BLOCK_SIZE = triton.next_power_of_2(D)
    _quantize_fp8_kernel[(M,)](
        x, out, scale, D,
        x.stride(0), out.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out, scale
