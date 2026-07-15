# SPDX-License-Identifier: Apache-2.0
"""Runtime configuration for the nano-higgs TTS engine."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class HiggsConfig:
    """Model + serving configuration.

    Defaults target Higgs Audio v3 TTS (Qwen3-4B backbone, 8-codebook discrete
    codec, delay pattern) on a single H100. The values that matter for the
    throughput SLO (see IMPLEMENTATION_PLAN.md) are ``max_num_seqs`` and the
    decode-loop design, NOT these knobs alone.
    """

    # --- Model ---
    model_path: str = os.environ.get(
        "HIGGS_MODEL_PATH", "bosonai/higgs-audio-v3-tts-4b"
    )
    dtype: str = "bfloat16"
    # FP8 (W8A8, e4m3) for the 7 per-layer linear projections (q/k/v/o/
    # gate/up/down); see nano_higgs/layers/fp8_linear.py. Off by default --
    # must be explicitly opted into after validating accuracy on your
    # checkpoint (bench/test_fp8_backbone_cosine.py).
    use_fp8: bool = os.environ.get("HIGGS_USE_FP8", "0") == "1"
    num_codebooks: int = 8
    codebook_size: int = 1026  # includes BOC(1024)/EOC(1025)
    # Qwen3-4B backbone dims (from config.json, cross-checked at load).
    hidden_size: int = 2560
    num_layers: int = 36
    num_q_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    rope_theta: float = 1_000_000.0
    text_vocab_size: int = 151936
    audio_token_id: int = -100  # placeholder position for ref-audio embeds

    # --- KV cache / paging ---
    block_size: int = 16
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 4096

    # --- Scheduling / batching ---
    # The SLO lever: sustained decode batch. On H100/80GB a ~780-token TTS
    # sequence uses ~0.23 GB KV, so 150+ concurrent fit easily. Keep this and
    # cuda_graph_max_bs equal (both size the sampler pool / CG shadow buffers).
    max_num_seqs: int = 160
    max_num_batched_tokens: int = 8192
    cuda_graph_max_bs: int = 160
    enforce_eager: bool = False  # False => capture decode CUDA graphs

    # --- Sampling ---
    # Static top-k cap: the batched sampler does topk(cap) then selects the
    # per-row kth. Small cap avoids a full-vocab sort each step (the sglang-omni
    # decode-throughput lesson). Must be >= the largest top_k any request uses.
    topk_cap: int = 64
    enable_top_p: bool = False  # skip the per-step nucleus sort if unused

    # --- Streaming / vocoder ---
    # First codec chunk after ~initial_codec_chunk_frames raw frames (low TTFA);
    # steady chunks every stream_stride frames.
    initial_codec_chunk_frames: int = 1
    stream_stride: int = 75
    stream_overlap_tokens: int = 8
    stream_holdback_tokens: int = 4
    # Decode vocoder frames off the AR-loop critical path (see plan Phase 3):
    # a dedicated CUDA stream + released-GIL torch ops, batched across streams.
    vocoder_batch_window_ms: float = 4.0

    # --- Server ---
    host: str = "0.0.0.0"
    # Overridable so nano_higgs.server.multi_gpu can give each single-GPU
    # worker process its own private port to listen on.
    port: int = int(os.environ.get("HIGGS_PORT", "8000"))
    sample_rate: int = 24000

    device: str = "cuda"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.cuda_graph_max_bs < self.max_num_seqs:
            # Pool / shadow buffers are sized to max_num_seqs; graphs may capture
            # fewer, but capturing above the pool size crashes (the sglang-omni
            # bug we hit). Keep them consistent.
            self.cuda_graph_max_bs = self.max_num_seqs
