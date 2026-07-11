# SPDX-License-Identifier: Apache-2.0
"""FP8 (W8A8, e4m3) drop-in replacement for nn.Linear, using
`torch._scaled_mm` in RowWise mode: per-row (per-token) activation scale +
per-output-channel weight scale, computed via fused Triton kernels
(nano_higgs/layers/fp8_triton_kernels.py).

`flashinfer.mm_fp8` (trtllm_low_latency backend, explicitly documented as
"optimized for small M") was tried FIRST and rejected: it fails at the
CUTLASS runner level ("Error occurred when running low latency TRTLLM-GEN
GEMM!") even on flashinfer's own textbook example shapes on this GPU (RTX
PRO 6000, sm_120) -- likely tuned for datacenter Blackwell (sm_100), not
workstation Blackwell, confirmed by reproducing the failure with the
unmodified docstring example. `torch._scaled_mm` is the standard, broadly-
supported native PyTorch FP8 path and works correctly here.

HISTORY: the first version of this file used per-TENSOR scales and called
`.to_fp8()` (separate torch ops: amax-reduce, divide, cast) independently
per projection. Measured 0.83x -- a REGRESSION -- on the real CUDA-graph
decode step (bench/test_fp8_decode_graph_speed.py): 252 projections/tick (7
per layer * 36 layers), each paying ~4 kernel launches instead of bf16's 1
GEMM, cost more in kernel-launch overhead than the halved-weight-bytes
bandwidth saved. Fixed by fusing RMSNorm + quantization into one Triton
kernel (`rmsnorm_fp8_quant`), computed ONCE per layer and shared across
q/k/v_proj (or gate/up_proj) instead of once per projection -- see
nano_higgs/models/higgs/model.py's `forward_extend` for the dispatch.
Row-wise (not per-tensor) scaling is *required* for this fusion (a
per-tensor scale needs a cross-row reduction, incompatible with a
single-pass per-row kernel) and is equal-or-better accuracy anyway.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from nano_higgs.layers.fp8_triton_kernels import quantize_fp8_rowwise


class FP8Linear(nn.Module):
    """Weight quantized ONCE at construction (static, per-output-channel);
    activation quantized dynamically every forward call (per-row/per-token).
    Safe to call inside a captured CUDA graph: every op here is a plain
    tensor op (or a Triton kernel) on fixed-address buffers, the same class
    of op the rest of the decode step already captures.

    Operates on 2D `[nnz, in_features]` inputs only -- matches
    `forward_extend`'s flat (no batch dim) calling convention; this is not a
    general nn.Linear replacement.
    """

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        w = linear.weight.data.to(torch.float32)  # [out_features, in_features]
        w_amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-6)  # [out, 1]
        w_scale = w_amax / 448.0
        # Keep [out, in] contiguous and transpose (a cheap view) at call
        # time -- torch._scaled_mm's cuBLASLt backend requires B as a
        # transposed view of a contiguous tensor; calling .contiguous()
        # after .t() throws CUBLAS_STATUS_NOT_SUPPORTED at the heuristic-
        # search step for every shape tried (confirmed by isolating exactly
        # this difference against an otherwise-identical call).
        self.register_buffer("weight_fp8", (w / w_scale).to(torch.float8_e4m3fn).contiguous())
        self.register_buffer("weight_scale_row", w_scale.reshape(1, -1))  # [1, out], scale_b's RowWise shape
        self.out_features = linear.out_features
        self.in_features = linear.in_features
        self.bias = linear.bias  # None for every Qwen3 q/k/v/o/gate/up/down proj
        self.out_dtype = linear.weight.dtype

    def _mm(self, x_fp8: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        out = torch._scaled_mm(
            x_fp8, self.weight_fp8.t(),
            scale_a=x_scale, scale_b=self.weight_scale_row,
            out_dtype=self.out_dtype,
        )
        if self.bias is not None:
            out = out + self.bias
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`x`: `[nnz, in_features]`. Standalone path (o_proj, down_proj --
        their inputs aren't a shared RMSNorm output, so there's nothing to
        fuse the quantize into): quantizes `x` itself via one Triton kernel
        instead of separate amax/divide/cast torch ops."""
        x_fp8, x_scale = quantize_fp8_rowwise(x)
        return self._mm(x_fp8, x_scale)

    def forward_prequantized(self, x_fp8: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        """`x_fp8`/`x_scale` already computed upstream (fused with the
        preceding RMSNorm via `rmsnorm_fp8_quant`) and shared across sibling
        projections reading the identical normed input (q/k/v_proj, or
        gate/up_proj) -- see `forward_extend`."""
        return self._mm(x_fp8, x_scale)


def convert_backbone_to_fp8(backbone: nn.Module) -> int:
    """In-place replace the 7 per-layer projections (q/k/v/o/gate/up/down)
    across every decoder layer with FP8Linear. Returns layers converted.
    Leaves attention, RMSNorm, RoPE, embeddings, and the fused codebook head
    in bf16 -- see IMPLEMENTATION_PLAN for scope rationale."""
    count = 0
    for layer in backbone.layers:
        attn = layer.self_attn
        attn.q_proj = FP8Linear(attn.q_proj)
        attn.k_proj = FP8Linear(attn.k_proj)
        attn.v_proj = FP8Linear(attn.v_proj)
        attn.o_proj = FP8Linear(attn.o_proj)
        mlp = layer.mlp
        mlp.gate_proj = FP8Linear(mlp.gate_proj)
        mlp.up_proj = FP8Linear(mlp.up_proj)
        mlp.down_proj = FP8Linear(mlp.down_proj)
        count += 1
    torch.cuda.empty_cache()  # reclaim the now-unreferenced bf16 weights
    return count
