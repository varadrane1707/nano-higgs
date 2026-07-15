# SPDX-License-Identifier: Apache-2.0
"""Higgs model: Qwen3-4B backbone + fused multi-codebook embedding/head.

Phase 1 (correctness-first, eager, small batch): the backbone is a HuggingFace
``Qwen3Model`` driven with ``inputs_embeds`` + a ``DynamicCache``. Phase 2
replaces it with a nano-vllm-style paged-KV + flash-attn + CUDA-graph backbone
for throughput (the SLO). The Higgs-specific pieces (fused embed/head, sampler,
delay pattern, codec) are backbone-agnostic and carry over unchanged.

Checkpoint layout (bosonai/higgs-audio-v3-tts-4b):
  body.*                                            -> Qwen3 backbone (QK-norm)
  tied.embedding.text_embedding.weight    [151936,2560] -> backbone embed_tokens
  tied.embedding.modality_embeddings.0.embedding.weight [8208,2560]
                                          -> fused 8-codebook embed (tied to head)
  tied.embedding.modality_embeddings.0.model.*      -> codec (see audio_codec.py)
"""

from __future__ import annotations

import json
import os

import flashinfer
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AttentionInterface, Qwen3Config, StaticCache
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model

# HF's built-in "sdpa" attention only takes the enable_gqa=True fast path when
# `attention_mask is None` (transformers.integrations.sdpa_attention.
# use_gqa_in_sdpa) -- but StaticCache decode always builds an explicit mask
# (to exclude the not-yet-written tail of the padded cache), so that fast path
# never fires and every layer pays a `repeat_kv` materializing copy instead
# (measured: 73% of decode GPU time at batch=160/max_len=896, ~3.3ms/layer).
# `enable_gqa=True` + an explicit mask + the CUDNN_ATTENTION backend measured
# ~0.2ms/layer (16x) with NO accuracy tradeoff -- it's the same math, just
# without HF's overly conservative gate. Registered as a real attention
# implementation (not a monkeypatch) so it composes cleanly with the rest of
# the model and doesn't affect other code importing sdpa_attention_forward.
_HIGGS_GQA_SDPA = "higgs_gqa_sdpa"


def _higgs_gqa_sdpa_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    if is_causal is None:
        is_causal = attention_mask is None and query.shape[2] > 1
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        attn_output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=dropout,
            scale=scaling,
            is_causal=is_causal,
            enable_gqa=True,
        )
    return attn_output.transpose(1, 2).contiguous(), None


AttentionInterface.register(_HIGGS_GQA_SDPA, _higgs_gqa_sdpa_attention_forward)

from nano_higgs.config import HiggsConfig
from nano_higgs.layers.fp8_linear import FP8Linear
from nano_higgs.layers.fp8_triton_kernels import add_rmsnorm_fp8_quant, rmsnorm_fp8_quant, silu_and_mul
from nano_higgs.models.higgs.delay_pattern import resolve_checkpoint, truncate_rope_to_bf16
from nano_higgs.models.higgs.fused_codebook import (
    HiggsFusedMultiTextEmbedding,
    HiggsFusedMultiTextHead,
)

_BODY_PREFIX = "body."
_TEXT_EMBED_KEY = "tied.embedding.text_embedding.weight"
_FUSED_EMBED_KEY = "tied.embedding.modality_embeddings.0.embedding.weight"


class HiggsModel(nn.Module):
    def __init__(self, cfg: HiggsConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self._dtype = getattr(torch, cfg.dtype)
        qcfg = Qwen3Config(
            hidden_size=cfg.hidden_size,
            num_hidden_layers=cfg.num_layers,
            num_attention_heads=cfg.num_q_heads,
            num_key_value_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            intermediate_size=9728,
            vocab_size=cfg.text_vocab_size,
            rms_norm_eps=1e-6,
            rope_theta=cfg.rope_theta,
            max_position_embeddings=32768,
            attention_bias=False,
            attention_dropout=0.0,
            tie_word_embeddings=True,
            hidden_act="silu",
            sliding_window=None,
            attn_implementation=_HIGGS_GQA_SDPA,
        )
        self.backbone = Qwen3Model(qcfg)
        self.fused_embed = HiggsFusedMultiTextEmbedding(
            cfg.num_codebooks, cfg.codebook_size, cfg.hidden_size
        )
        self.fused_head = HiggsFusedMultiTextHead(
            cfg.num_codebooks, cfg.codebook_size, cfg.hidden_size
        )

    # -- construction -----------------------------------------------------
    @classmethod
    def from_pretrained(cls, cfg: HiggsConfig) -> "HiggsModel":
        model = cls(cfg)
        model.load_weights(resolve_checkpoint(cfg.model_path))
        model = model.to(device=cfg.device, dtype=model._dtype).eval()
        truncate_rope_to_bf16(model.backbone)  # match Higgs bf16-trained RoPE
        if cfg.use_fp8:
            from nano_higgs.layers.fp8_linear import convert_backbone_to_fp8
            n = convert_backbone_to_fp8(model.backbone)
            import logging
            logging.getLogger(__name__).info(
                "HiggsModel: converted %d backbone layers to FP8 (W8A8)", n
            )
        return model

    @torch.no_grad()
    def load_weights(self, ckpt_dir: str) -> None:
        index_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
        weight_map = json.load(open(index_path))["weight_map"]
        want = {
            k
            for k in weight_map
            if k.startswith(_BODY_PREFIX) or k in (_TEXT_EMBED_KEY, _FUSED_EMBED_KEY)
        }
        # group by shard to open each file once
        by_file: dict[str, list[str]] = {}
        for k in want:
            by_file.setdefault(weight_map[k], []).append(k)

        bb_sd: dict[str, torch.Tensor] = {}
        fused_w: torch.Tensor | None = None
        for fname, keys in by_file.items():
            with safe_open(os.path.join(ckpt_dir, fname), framework="pt") as f:
                for k in keys:
                    t = f.get_tensor(k)
                    if k == _TEXT_EMBED_KEY:
                        bb_sd["embed_tokens.weight"] = t
                    elif k == _FUSED_EMBED_KEY:
                        fused_w = t
                    else:  # body.* -> backbone.*
                        bb_sd[k[len(_BODY_PREFIX) :]] = t

        missing, unexpected = self.backbone.load_state_dict(bb_sd, strict=False)
        # rotary_emb.inv_freq is a computed buffer; anything else missing is a bug.
        real_missing = [m for m in missing if "rotary_emb" not in m]
        if real_missing or unexpected:
            raise RuntimeError(
                f"backbone weight mismatch: missing={real_missing[:6]} "
                f"unexpected={list(unexpected)[:6]}"
            )
        if fused_w is None:
            raise RuntimeError(f"missing {_FUSED_EMBED_KEY} in checkpoint")
        self.fused_embed.weight.data.copy_(fused_w)
        self.fused_head.weight.data.copy_(fused_w)  # tie_word_embeddings

    # -- forward primitives (Phase 1: HF cache; Phase 2: paged KV) ---------
    def embed_text(self, ids: torch.Tensor) -> torch.Tensor:
        return self.backbone.embed_tokens(ids)

    def embed_codes(self, codes_N: torch.Tensor) -> torch.Tensor:
        """[N] delayed codes -> [D] fused embedding (sum over codebooks)."""
        return self.fused_embed(codes_N)

    @torch.no_grad()
    def run(self, inputs_embeds: torch.Tensor, past=None):
        """inputs_embeds [1, T, D] (+ optional cache) -> (last_hidden [1, D], cache).

        T>1 for prefill, T==1 for a decode step.
        """
        out = self.backbone(
            inputs_embeds=inputs_embeds,
            past_key_values=past,
            use_cache=True,
        )
        last_hidden = out.last_hidden_state[:, -1, :]
        return last_hidden, out.past_key_values

    @torch.no_grad()
    def head(self, hidden_1D: torch.Tensor) -> torch.Tensor:
        """[1, D] -> [1, N, V] codebook logits (fp32 for stable sampling)."""
        return self.fused_head.generate(hidden_1D).to(torch.float32)

    # -- static-cache decode step (compile/CUDA-graph target) --------------
    #
    # DynamicCache reallocates/repacks tensors every step (different storage
    # addresses each call), which is exactly what breaks torch.compile's
    # reduce-overhead (CUDA-graph) mode: "accessing tensor output of CUDAGraphs
    # that has been overwritten by a subsequent run". StaticCache preallocates
    # fixed [B, kv_heads, max_len, head_dim] buffers once and writes into them
    # in-place via `cache_position`, so addresses are stable across steps and
    # the whole decode step can be captured into one CUDA graph.

    def new_static_cache(self, batch_size: int, max_cache_len: int) -> StaticCache:
        return StaticCache(
            config=self.backbone.config,
            max_cache_len=max_cache_len,
            max_batch_size=batch_size,
            device=self.cfg.device,
            dtype=self._dtype,
        )

    def _static_causal_mask(
        self, cache_position: torch.Tensor, kv_len: int
    ) -> torch.Tensor:
        """Additive mask ``[1, 1, Lq, kv_len]``: 0 where key_idx <= query global
        position, ``-inf`` otherwise (causal AND excludes the unwritten
        StaticCache tail beyond the current position).

        Bare ``self.backbone(...)`` calls do NOT auto-build a mask for a
        StaticCache (unlike ``generate()``, which builds one via internal
        masking utils before calling the model) -- confirmed by instrumenting
        the attention call: it received ``attention_mask=None``. That's
        harmless for prefill by lucky coincidence (``is_causal=True`` with
        query_len==T naturally excludes columns >= T since query indices never
        reach that far), but decode's query_len==1 means ``is_causal`` is
        always False, so with no mask every layer did FULL unmasked attention
        over the entire padded buffer, including the zero-initialized
        not-yet-written tail -- corrupting every decode step from the first
        one. Always pass this explicitly.
        """
        q_pos = cache_position.view(-1, 1)  # [Lq, 1] global query positions
        k_idx = torch.arange(kv_len, device=cache_position.device).view(1, -1)
        allow = k_idx <= q_pos  # [Lq, kv_len]
        mask = torch.zeros(
            1, 1, cache_position.shape[0], kv_len,
            device=cache_position.device, dtype=self._dtype,
        )
        return mask.masked_fill(~allow.view(1, 1, *allow.shape), float("-inf"))

    @torch.no_grad()
    def run_prefill_static(
        self, inputs_embeds: torch.Tensor, cache: StaticCache
    ) -> torch.Tensor:
        """inputs_embeds [B, T, D] -> last_hidden [B, D]; writes cache[:, :, :T]."""
        B, T, _ = inputs_embeds.shape
        cache_position = torch.arange(T, device=inputs_embeds.device)
        kv_len = cache.layers[0].max_cache_len
        attn_mask = self._static_causal_mask(cache_position, kv_len)
        out = self.backbone(
            inputs_embeds=inputs_embeds,
            past_key_values=cache,
            cache_position=cache_position,
            attention_mask=attn_mask,
            use_cache=True,
        )
        return out.last_hidden_state[:, -1, :]

    @torch.no_grad()
    def decode_step_static(
        self,
        inputs_embeds_B1D: torch.Tensor,
        cache: StaticCache,
        cache_position: torch.Tensor,
    ) -> torch.Tensor:
        """One decode step against a StaticCache. This is the torch.compile
        target: fixed input/output shapes, no data-dependent control flow, all
        state lives in `cache`'s preallocated buffers -> CUDA-graph capturable.

        ``@torch.no_grad()`` is required, not optional: without it every step
        retains the full 36-layer autograd graph (all repeat_kv/QKV/MLP
        intermediates) and OOMs the H100 within a handful of decode steps even
        at modest batch size — this is what caused the first OOM here, not
        StaticCache sizing (which is only ~5.7GB at B=32/max_len=1200).
        """
        kv_len = cache.layers[0].max_cache_len
        attn_mask = self._static_causal_mask(cache_position, kv_len)
        out = self.backbone(
            inputs_embeds=inputs_embeds_B1D,
            past_key_values=cache,
            cache_position=cache_position,
            attention_mask=attn_mask,
            use_cache=True,
        )
        return out.last_hidden_state[:, -1, :]

    # -- paged-KV backbone (true continuous batching) -----------------------
    #
    # HF's dense Qwen3Model.forward can't express "request A at step 50,
    # request B freshly admitted at step 0, same call" -- see
    # layers/paged_attention.py's module docstring for why. This manually
    # drives each Qwen3DecoderLayer's EXISTING submodules (q_proj/k_norm/mlp/
    # norms -- weights are already loaded and correct, no reimplementation
    # risk there) but replaces the attention core with flashinfer's paged
    # "extend" primitive, which natively supports a mix of fresh-prefill and
    # single-token-decode requests in one batched call.

    @staticmethod
    def _rope_flat(rotary_emb, position_ids_flat: torch.Tensor, dtype: torch.dtype):
        """cos/sin per FLAT token position (ragged batch, no per-request
        batch/seq axes) -- `Qwen3RotaryEmbedding` only cares about position
        ids elementwise, so treat the whole ragged batch as one long sequence
        (batch=1) and drop that axis back out."""
        dummy = torch.zeros(1, device=position_ids_flat.device, dtype=dtype)
        cos, sin = rotary_emb(dummy, position_ids_flat.unsqueeze(0))
        return cos[0], sin[0]  # [nnz, head_dim] each

    @staticmethod
    def _apply_rope_flat(q, k, cos, sin):
        """q,k: [nnz, H, D]; cos,sin: [nnz, D]. Standard rotate-half RoPE,
        just without the dense [B,1,S,D] broadcast HF's apply_rotary_pos_emb
        assumes -- unsqueeze over the head axis (dim=1) instead."""
        def rotate_half(x):
            x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
            return torch.cat((-x2, x1), dim=-1)
        cos_, sin_ = cos.unsqueeze(1), sin.unsqueeze(1)
        return q * cos_ + rotate_half(q) * sin_, k * cos_ + rotate_half(k) * sin_

    @torch.no_grad()
    def forward_extend(
        self,
        inputs_embeds_flat: torch.Tensor,
        position_ids_flat: torch.Tensor,
        prefill_wrapper,
        kv_cache_at_layer: list[torch.Tensor],
        extend_meta: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """One "extend" step over a ragged (nnz-token) batch that may mix
        fresh prefill and single-token decode requests. Returns hidden states
        for every input token, shape ``[nnz, hidden]`` (caller selects
        `qo_indptr[1:]-1` per request for the next-token prediction).

        ``prefill_wrapper.plan(...)`` must already have been called by the
        caller with this step's ``extend_meta`` before this runs.
        """
        h = inputs_embeds_flat
        cos, sin = self._rope_flat(self.backbone.rotary_emb, position_ids_flat, h.dtype)
        batch_indices = extend_meta["batch_indices"]
        positions = extend_meta["positions"]
        kv_indices = extend_meta["kv_indices"]
        kv_indptr = extend_meta["kv_indptr"]
        kv_last_page_len = extend_meta["kv_last_page_len"]

        nnz = h.shape[0]
        for layer_idx, layer in enumerate(self.backbone.layers):
            residual = h
            attn = layer.self_attn

            # FP8 path: fuse input_layernorm's RMSNorm with the per-row FP8
            # quantize into ONE kernel, computed ONCE and reused for q/k/v_proj
            # (all three read the identical normed input) -- see
            # nano_higgs/layers/fp8_triton_kernels.py for why this is required
            # (a naive per-projection quantize measured as a REGRESSION, see
            # bench/test_fp8_decode_graph_speed.py).
            if isinstance(attn.q_proj, FP8Linear):
                hn_fp8, hn_scale = rmsnorm_fp8_quant(
                    h, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon,
                )
                q = attn.q_norm(attn.q_proj.forward_prequantized(hn_fp8, hn_scale).view(nnz, -1, attn.head_dim))
                k = attn.k_norm(attn.k_proj.forward_prequantized(hn_fp8, hn_scale).view(nnz, -1, attn.head_dim))
                v = attn.v_proj.forward_prequantized(hn_fp8, hn_scale).view(nnz, -1, attn.head_dim)
            else:
                hn = layer.input_layernorm(h)
                q = attn.q_norm(attn.q_proj(hn).view(nnz, -1, attn.head_dim))
                k = attn.k_norm(attn.k_proj(hn).view(nnz, -1, attn.head_dim))
                v = attn.v_proj(hn).view(nnz, -1, attn.head_dim)
            q, k = self._apply_rope_flat(q, k, cos, sin)

            kv_cache = kv_cache_at_layer[layer_idx]
            flashinfer.append_paged_kv_cache(
                k, v, batch_indices, positions, kv_cache,
                kv_indices, kv_indptr, kv_last_page_len,
            )
            attn_out = prefill_wrapper.run(q, kv_cache)  # [nnz, H, D]
            attn_out = attn_out.reshape(nnz, -1)
            attn_out = attn.o_proj(attn_out)  # FP8Linear.forward() quantizes its own input if converted

            mlp = layer.mlp
            if isinstance(mlp.gate_proj, FP8Linear):
                # Fuses `h = residual + attn_out` with post_attention_layernorm's
                # RMSNorm+FP8-quant into ONE kernel launch (was 2: a separate
                # elementwise add, then rmsnorm_fp8_quant) -- same
                # fuse-what-already-runs-back-to-back idea as rmsnorm_fp8_quant.
                h, hn2_fp8, hn2_scale = add_rmsnorm_fp8_quant(
                    residual, attn_out, layer.post_attention_layernorm.weight,
                    layer.post_attention_layernorm.variance_epsilon,
                )
                residual = h
                gate = mlp.gate_proj.forward_prequantized(hn2_fp8, hn2_scale)
                up = mlp.up_proj.forward_prequantized(hn2_fp8, hn2_scale)
                h2 = mlp.down_proj(silu_and_mul(gate, up))  # fused silu(gate)*up, was 2 kernels
            else:
                h = residual + attn_out
                residual = h
                h2 = mlp(layer.post_attention_layernorm(h))
            h = residual + h2

        return self.backbone.norm(h)
