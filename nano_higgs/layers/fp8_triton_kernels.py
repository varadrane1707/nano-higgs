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


@triton.jit
def _add_rmsnorm_fp8_kernel(
    residual_ptr, sublayer_ptr, weight_ptr,
    out_h_ptr, out_fp8_ptr, scale_ptr,
    n_cols, eps,
    stride_residual_row, stride_sublayer_row, stride_out_row,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_SIZE)
    mask = col < n_cols

    residual = tl.load(residual_ptr + row * stride_residual_row + col, mask=mask, other=0.0).to(tl.float32)
    sub = tl.load(sublayer_ptr + row * stride_sublayer_row + col, mask=mask, other=0.0).to(tl.float32)
    h = residual + sub
    tl.store(out_h_ptr + row * stride_out_row + col, h.to(tl.bfloat16), mask=mask)

    variance = tl.sum(h * h, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(variance + eps)
    w = tl.load(weight_ptr + col, mask=mask, other=0.0).to(tl.float32)
    normed = h * rstd * w

    amax = tl.max(tl.abs(normed), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-6)
    q = normed / scale

    tl.store(out_fp8_ptr + row * stride_out_row + col, q.to(tl.float8e4nv), mask=mask)
    tl.store(scale_ptr + row, scale)


def add_rmsnorm_fp8_quant(
    residual: torch.Tensor, sublayer_out: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuses `h = residual + sublayer_out` (the per-layer residual add) with
    `rmsnorm_fp8_quant(h, weight, eps)` into ONE kernel launch instead of two
    (a separate elementwise add, then the norm+quant kernel) -- same
    back-to-back-ops fusion idea as `rmsnorm_fp8_quant` itself.

    `residual`/`sublayer_out`: [M, D] bf16. Returns (h [M, D] bf16 -- the new
    residual carry for the NEXT add, x_fp8 [M, D] float8_e4m3fn, row_scale
    [M, 1] float32).
    """
    M, D = residual.shape
    out_h = torch.empty(M, D, device=residual.device, dtype=torch.bfloat16)
    out_fp8 = torch.empty(M, D, device=residual.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(M, 1, device=residual.device, dtype=torch.float32)
    BLOCK_SIZE = triton.next_power_of_2(D)
    _add_rmsnorm_fp8_kernel[(M,)](
        residual, sublayer_out, weight,
        out_h, out_fp8, scale,
        D, eps,
        residual.stride(0), sublayer_out.stride(0), out_h.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out_h, out_fp8, scale


@triton.jit
def _silu_and_mul_kernel(
    gate_ptr, up_ptr, out_ptr,
    n_cols,
    stride_gate_row, stride_up_row, stride_out_row,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_SIZE)
    mask = col < n_cols

    gate = tl.load(gate_ptr + row * stride_gate_row + col, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + row * stride_up_row + col, mask=mask, other=0.0).to(tl.float32)
    silu = gate / (1.0 + tl.exp(-gate))
    out = silu * up
    tl.store(out_ptr + row * stride_out_row + col, out.to(tl.bfloat16), mask=mask)


def silu_and_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fuses `F.silu(gate) * up` (SwiGLU's activation) into ONE kernel launch
    instead of two (silu, then elementwise multiply). `gate`/`up`: [M, D] bf16."""
    M, D = gate.shape
    out = torch.empty(M, D, device=gate.device, dtype=torch.bfloat16)
    BLOCK_SIZE = triton.next_power_of_2(D)
    _silu_and_mul_kernel[(M,)](
        gate, up, out, D,
        gate.stride(0), up.stride(0), out.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out
