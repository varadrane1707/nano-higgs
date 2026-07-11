#!/usr/bin/env python3
"""Standalone correctness + speed check for torch._scaled_mm (native PyTorch
FP8 W8A8) against a REAL linear layer's weights from the loaded Higgs
backbone, before wiring FP8 into the model at all.

NOTE: flashinfer's mm_fp8 (trtllm_low_latency backend) was tried first and
rejected -- it fails at the CUTLASS runner level ("Error occurred when
running low latency TRTLLM-GEN GEMM!") even on flashinfer's own textbook
example shapes on this GPU. That kernel is almost certainly compiled/tuned
for datacenter Blackwell (sm_100), not workstation Blackwell (sm_120, this
RTX PRO 6000) -- a real environment gap, not a usage bug (verified by
reproducing the failure with the exact docstring example). torch._scaled_mm
is the standard, broadly-supported PyTorch FP8 path and works correctly here.
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from nano_higgs.config import HiggsConfig
from nano_higgs.models.higgs.model import HiggsModel


def to_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor dynamic quantization to float8_e4m3fn. Returns (x_fp8, scale)
    such that `x_fp8.to(f32) * scale ~= x` (torch._scaled_mm's convention:
    scale multiplies OUT, unlike flashinfer's inverse-scale convention)."""
    amax = x.abs().amax().clamp(min=1e-6)
    scale = (amax / 448.0).float()
    x_fp8 = (x / scale).to(torch.float8_e4m3fn)
    return x_fp8, scale


def timed_ms(fn, iters: int = 30, warmup: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--proj", default="mlp.gate_proj", help="dotted attr path under layers[i]")
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32, 64])
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    model = HiggsModel.from_pretrained(cfg)
    dev = cfg.device
    dt = model._dtype

    layer = model.backbone.layers[args.layer]
    mod = layer
    for attr in args.proj.split("."):
        mod = getattr(mod, attr)
    assert isinstance(mod, torch.nn.Linear), f"{args.proj} is not nn.Linear: {type(mod)}"

    w_bf16 = mod.weight.data  # [out_features, in_features]
    out_f, in_f = w_bf16.shape
    print(f"layer={args.layer} proj={args.proj} weight shape=({out_f},{in_f}) dtype={w_bf16.dtype}")

    w_fp8, w_scale = to_fp8(w_bf16)
    w_fp8_t = w_fp8.t()  # torch._scaled_mm wants b as [k, n]

    torch.manual_seed(0)
    for B in args.batch:
        # Realistic-scale activation: hidden states in this model run ~O(1-10)
        # in magnitude (matches typical post-RMSNorm activations); use randn
        # scaled similarly rather than assuming a specific distribution.
        x_bf16 = torch.randn(B, in_f, device=dev, dtype=dt) * 2.0

        ref = F.linear(x_bf16, w_bf16)  # [B, out_f], bf16 reference

        x_fp8, x_scale = to_fp8(x_bf16)
        out = torch._scaled_mm(
            x_fp8, w_fp8_t, scale_a=x_scale.reshape(1, 1), scale_b=w_scale.reshape(1, 1),
            out_dtype=dt,
        )

        diff = (ref.float() - out.float()).abs()
        rel_err = (diff / (ref.float().abs() + 1e-3)).mean().item()
        cos = F.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0).item()
        max_abs = diff.max().item()

        t_bf16 = timed_ms(lambda: F.linear(x_bf16, w_bf16))
        t_fp8 = timed_ms(lambda: torch._scaled_mm(
            x_fp8, w_fp8_t, scale_a=x_scale.reshape(1, 1), scale_b=w_scale.reshape(1, 1),
            out_dtype=dt,
        ))
        print(f"  B={B:3d}: mean_rel_err={rel_err:.4f} cosine={cos:.6f} max_abs_diff={max_abs:.4f} "
              f"ref_range=({ref.float().min().item():.2f},{ref.float().max().item():.2f}) "
              f"bf16={t_bf16:.4f}ms fp8={t_fp8:.4f}ms speedup={t_bf16/t_fp8:.2f}x")


if __name__ == "__main__":
    main()
