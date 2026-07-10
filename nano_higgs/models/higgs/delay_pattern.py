# SPDX-License-Identifier: Apache-2.0
"""Delay-pattern + codec/RoPE helpers for nano-higgs.

Ported from sglang-omni's higgs_tts.utils, trimmed to the pieces the engine
needs (delay pattern, bf16 RoPE truncation, checkpoint + codec cache). The
ref-audio ingestion helpers (path/url/bytes -> codes) are intentionally left
out here — voice cloning is added in models/higgs/reference.py once the
zero-shot path is proven.
"""

from __future__ import annotations

from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from nano_higgs.models.higgs.audio_codec import HiggsAudioCodec

# Codec-vocab specials (inside the [N*V] codebook space, NOT the text vocab).
BOC_ID = 1024
EOC_ID = 1025

# Shared between prefill ref-encode + streaming vocode; one load saves ~1 GB.
_CODEC_CACHE: dict[tuple[str, str, str], HiggsAudioCodec] = {}


def apply_delay_pattern(codes_TN: torch.Tensor) -> torch.Tensor:
    """``[T, N]`` raw codes → ``[T + N - 1, N]`` delayed, BOC/EOC padded."""
    if codes_TN.ndim != 2:
        raise ValueError(
            f"codes_TN must be 2-D [T, N], got shape {tuple(codes_TN.shape)}"
        )
    T, N = codes_TN.shape
    out = torch.full(
        (T + N - 1, N), EOC_ID, device=codes_TN.device, dtype=codes_TN.dtype
    )
    t_idx = torch.arange(T + N - 1, device=codes_TN.device)
    for c in range(N):
        out[t_idx < c, c] = BOC_ID
        out[c : c + T, c] = codes_TN[:, c]
    return out


def reverse_delay_pattern(delayed_LN: torch.Tensor) -> torch.Tensor:
    """``[L, N]`` delayed (L >= N) → ``[L - (N - 1), N]`` raw codes."""
    if delayed_LN.ndim != 2:
        raise ValueError(
            f"delayed_LN must be 2-D [L, N], got shape {tuple(delayed_LN.shape)}"
        )
    L, N = delayed_LN.shape
    T = L - (N - 1)
    if T <= 0:
        raise ValueError(
            f"delayed_LN has L={L}, N={N}; need L >= N so at least one "
            f"data row can be recovered."
        )
    out = torch.empty((T, N), device=delayed_LN.device, dtype=delayed_LN.dtype)
    for c in range(N):
        out[:, c] = delayed_LN[c : c + T, c]
    return out


def truncate_rope_to_bf16(model: torch.nn.Module) -> None:
    """bf16-truncate an fp32 ``cos_sin_cache`` in-place to match Higgs's
    bf16 training-time RoPE. Call after loading backbone weights."""
    for module in model.modules():
        if hasattr(module, "cos_sin_cache"):
            cache = module.cos_sin_cache
            cache.copy_(cache.to(torch.bfloat16).to(cache.dtype))


def resolve_checkpoint(checkpoint: str) -> str:
    """Local dir or HF repo id → local snapshot path."""
    if Path(checkpoint).is_dir():
        return checkpoint
    return snapshot_download(checkpoint)


def get_or_load_codec(path: str, device: str, dtype: str) -> HiggsAudioCodec:
    """Process-wide cached :class:`HiggsAudioCodec` per (path, device, dtype)."""
    key = (str(path), str(device), str(dtype))
    cached = _CODEC_CACHE.get(key)
    if cached is not None:
        return cached
    codec = HiggsAudioCodec.from_pretrained(
        path, device=device, dtype=getattr(torch, dtype)
    )
    _CODEC_CACHE[key] = codec
    return codec
