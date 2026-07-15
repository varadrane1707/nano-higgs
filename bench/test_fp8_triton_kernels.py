#!/usr/bin/env python3
"""Standalone correctness check for the fused RMSNorm+FP8 and standalone
quantize Triton kernels against a plain-torch reference, before touching
the model at all."""
from __future__ import annotations

import torch

from nano_higgs.layers.fp8_triton_kernels import (
    add_rmsnorm_fp8_quant, quantize_fp8_rowwise, rmsnorm_fp8_quant, silu_and_mul,
)


def ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    variance = xf.pow(2).mean(-1, keepdim=True)
    normed = xf * torch.rsqrt(variance + eps)
    return (weight.to(torch.float32) * normed)


def to_fp8_rowwise_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # fp32 intermediate, matching the Triton kernel's internal accumulation
    # precision -- comparing against a bf16-precision amax would be an unfair
    # (apples-to-oranges) reference, not a real correctness signal.
    xf = x.to(torch.float32)
    amax = xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-6)
    scale = (amax / 448.0).float()
    return (xf / scale).to(torch.float8_e4m3fn), scale


def main() -> None:
    dev = "cuda"
    torch.manual_seed(0)
    all_ok = True

    print("-- rmsnorm_fp8_quant --")
    for M, D in [(1, 2560), (32, 2560), (64, 2560), (57, 4096)]:
        x = torch.randn(M, D, device=dev, dtype=torch.bfloat16) * 3.0
        weight = torch.randn(D, device=dev, dtype=torch.bfloat16).abs()
        eps = 1e-6

        ref_normed = ref_rmsnorm(x, weight, eps)
        ref_fp8, ref_scale = to_fp8_rowwise_ref(ref_normed)
        ref_dequant = ref_fp8.float() * ref_scale

        got_fp8, got_scale = rmsnorm_fp8_quant(x, weight, eps)
        got_dequant = got_fp8.float() * got_scale

        diff = (ref_dequant - got_dequant).abs()
        rel = (diff / (ref_dequant.abs() + 1e-3)).mean().item()
        max_abs = diff.max().item()
        has_nan = torch.isnan(got_dequant).any().item()
        print(f"  M={M:3d} D={D}: max_abs_diff={max_abs:.4f} mean_rel={rel:.4f} has_nan={has_nan}")
        if has_nan or rel > 0.05:
            all_ok = False

    print("-- quantize_fp8_rowwise --")
    for M, D in [(1, 2560), (32, 2560), (64, 9728)]:
        x = torch.randn(M, D, device=dev, dtype=torch.bfloat16) * 5.0
        ref_fp8, ref_scale = to_fp8_rowwise_ref(x)
        ref_dequant = ref_fp8.float() * ref_scale

        got_fp8, got_scale = quantize_fp8_rowwise(x)
        got_dequant = got_fp8.float() * got_scale

        diff = (ref_dequant - got_dequant).abs()
        rel = (diff / (ref_dequant.abs() + 1e-3)).mean().item()
        max_abs = diff.max().item()
        has_nan = torch.isnan(got_dequant).any().item()
        print(f"  M={M:3d} D={D}: max_abs_diff={max_abs:.4f} mean_rel={rel:.4f} has_nan={has_nan}")
        if has_nan or rel > 0.05:
            all_ok = False

    print("-- add_rmsnorm_fp8_quant --")
    for M, D in [(1, 2560), (32, 2560), (64, 2560), (57, 4096)]:
        residual = torch.randn(M, D, device=dev, dtype=torch.bfloat16) * 2.0
        sublayer = torch.randn(M, D, device=dev, dtype=torch.bfloat16) * 2.0
        weight = torch.randn(D, device=dev, dtype=torch.bfloat16).abs()
        eps = 1e-6

        ref_h = (residual.to(torch.float32) + sublayer.to(torch.float32)).to(torch.bfloat16)
        ref_normed = ref_rmsnorm(ref_h, weight, eps)
        ref_fp8, ref_scale = to_fp8_rowwise_ref(ref_normed)
        ref_dequant = ref_fp8.float() * ref_scale

        got_h, got_fp8, got_scale = add_rmsnorm_fp8_quant(residual, sublayer, weight, eps)
        got_dequant = got_fp8.float() * got_scale

        h_diff = (ref_h.float() - got_h.float()).abs().max().item()
        diff = (ref_dequant - got_dequant).abs()
        rel = (diff / (ref_dequant.abs() + 1e-3)).mean().item()
        max_abs = diff.max().item()
        has_nan = torch.isnan(got_dequant).any().item() or torch.isnan(got_h).any().item()
        print(f"  M={M:3d} D={D}: h_max_abs_diff={h_diff:.4f} max_abs_diff={max_abs:.4f} mean_rel={rel:.4f} has_nan={has_nan}")
        if has_nan or rel > 0.05 or h_diff > 0.05:
            all_ok = False

    print("-- silu_and_mul --")
    for M, D in [(1, 9728), (32, 9728), (64, 9728), (57, 9728)]:
        gate = torch.randn(M, D, device=dev, dtype=torch.bfloat16) * 3.0
        up = torch.randn(M, D, device=dev, dtype=torch.bfloat16) * 3.0

        ref_out = (torch.nn.functional.silu(gate.to(torch.float32)) * up.to(torch.float32)).to(torch.bfloat16)
        got_out = silu_and_mul(gate, up)

        diff = (ref_out.float() - got_out.float()).abs()
        rel = (diff / (ref_out.abs().float() + 1e-3)).mean().item()
        max_abs = diff.max().item()
        has_nan = torch.isnan(got_out).any().item()
        print(f"  M={M:3d} D={D}: max_abs_diff={max_abs:.4f} mean_rel={rel:.4f} has_nan={has_nan}")
        if has_nan or rel > 0.05:
            all_ok = False

    print()
    print("PASS" if all_ok else "FAIL")


if __name__ == "__main__":
    main()
