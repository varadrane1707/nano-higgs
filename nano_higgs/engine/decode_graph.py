# SPDX-License-Identifier: Apache-2.0
"""CUDA-graph capture for the steady-state continuous-batching decode tick.

Profiling (`bench/profile_continuous_tick.py`) showed that at batch=32 the
actual GEMM/attention compute for one decode tick is only ~3.5ms, but eager
Python dispatch (~2000 individual kernel launches -- one manual layer loop in
`HiggsModel.forward_extend`, plus an unfused RMSNorm decomposed into 4
separate kernels per call) costs ~31.5ms/tick of CPU-side overhead. That
overhead is paid on every decode step of every request, which is why the
continuous engine's throughput trails the dense/CUDA-graph'd path.

This captures one CUDA graph per fixed batch size for the *pure decode* case
(every active slot contributes exactly one new token -- the common case under
sustained load; a tick that mixes in a fresh prefill still goes through the
eager `forward_extend` path in `ContinuousEngine._tick`).

Uses the SAME `BatchPrefillWithPagedKVCacheWrapper` (fa2 kernel) as the eager
continuous-batching path, not flashinfer's separate tensor-core
`BatchDecodeWithPagedKVCacheWrapper`. An earlier version tried the
decode-specific wrapper (purpose-built for 1 query token/request, and in
principle the natural choice); isolated single-layer tests matched a hand
reference closely (~0.004-0.008 abs diff), but a 40-tick, batch=32 test
through the real 36-layer model showed a **23% argmax mismatch rate** against
the fa2 path already trusted elsewhere -- small per-layer numerical
divergence between the two kernel implementations compounds coherently
through depth into materially different sampled tokens, not just harmless
rounding noise. Reusing the exact fa2 kernel already validated everywhere
else in this codebase avoids that risk entirely: decode is just the
qo_indptr=`[0,1,...,B]` special case of the same general extend call the
eager path already runs.

flashinfer's own cuda-graph contract (verified by reading `flashinfer/decode.py`
and `flashinfer/prefill.py`): `plan()` does host-side scheduling and copies
into the wrapper's *fixed* internal buffers -- it must run EAGERLY, outside
the captured region, every tick. Only `run()` (which just reads the
already-planned fixed buffers) is capture-safe. The same rule applies to our
own `kv_indices_buf`/`kv_indptr_buf`/`kv_last_page_len_buf`/`positions_buf`
buffers used by `append_paged_kv_cache` inside `forward_extend`'s layer loop
(that call runs INSIDE the graph): their *addresses* must stay fixed across
every capture/replay, with real per-tick values copied in via `.copy_()`
before each `replay()` -- the underlying kernels read those values (indptr,
page counts) at execution time without a host sync, so a fixed-capacity
buffer with real-length values inside it does the right (non-padded) amount
of work per replay.
"""

from __future__ import annotations

import math

import torch

import flashinfer


class DecodeCudaGraph:
    """One CUDA graph for a fixed batch size `B`, pure single-token decode."""

    def __init__(
        self,
        model,
        cfg,
        kv_cache_at_layer: list[torch.Tensor],
        *,
        batch_size: int,
        max_pages_per_seq: int,
        page_size: int,
        device: str,
        dtype: torch.dtype,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.kv_cache_at_layer = kv_cache_at_layer
        self.B = batch_size
        self.P = max_pages_per_seq
        self.page_size = page_size
        self.device = device
        self.dtype = dtype
        self.sm_scale = 1.0 / math.sqrt(cfg.head_dim)

        B, P = self.B, self.P
        self.embeds_buf = torch.zeros(B, cfg.hidden_size, device=device, dtype=dtype)
        self.position_ids_buf = torch.zeros(B, device=device, dtype=torch.long)
        # request i's appended token is always list-entry i for pure decode.
        self.batch_indices_buf = torch.arange(B, device=device, dtype=torch.int32)
        self.positions_buf = torch.zeros(B, device=device, dtype=torch.int32)
        self.kv_indices_buf = torch.zeros(B * P, device=device, dtype=torch.int32)
        self.kv_indptr_buf = torch.zeros(B + 1, device=device, dtype=torch.int32)
        self.kv_last_page_len_buf = torch.zeros(B, device=device, dtype=torch.int32)
        # decode: every request contributes exactly 1 query token -> constant.
        self.qo_indptr_buf = torch.arange(0, B + 1, device=device, dtype=torch.int32)

        self._extend_meta = {
            "batch_indices": self.batch_indices_buf,
            "positions": self.positions_buf,
            "kv_indices": self.kv_indices_buf,
            "kv_indptr": self.kv_indptr_buf,
            "kv_last_page_len": self.kv_last_page_len_buf,
        }

        self.workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        self.wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self.workspace, "NHD", use_cuda_graph=True,
            qo_indptr_buf=self.qo_indptr_buf,
            paged_kv_indptr_buf=self.kv_indptr_buf,
            paged_kv_indices_buf=self.kv_indices_buf,
            paged_kv_last_page_len_buf=self.kv_last_page_len_buf,
        )

        self._graph: torch.cuda.CUDAGraph | None = None
        self._static_logits: torch.Tensor | None = None
        self._captured = False

    def _plan(self) -> None:
        self.wrapper.plan(
            self.qo_indptr_buf, self.kv_indptr_buf, self.kv_indices_buf, self.kv_last_page_len_buf,
            self.cfg.num_q_heads, self.cfg.num_kv_heads, self.cfg.head_dim, self.page_size,
            causal=True, sm_scale=self.sm_scale, q_data_type=self.dtype,
        )

    def _forward_once(self) -> torch.Tensor:
        hidden = self.model.forward_extend(
            self.embeds_buf, self.position_ids_buf, self.wrapper,
            self.kv_cache_at_layer, self._extend_meta,
        )
        return self.model.head(hidden)

    @torch.no_grad()
    def capture(self, dummy_pages: list[int], warmup_iters: int = 3) -> None:
        """`dummy_pages`: B pages the caller has allocated from the SAME pool
        (via `pool.alloc(B)`) purely for capture/warmup scratch use, and will
        `pool.free()` again immediately after this returns. These must NOT be
        pages already in use by a real request -- `kv_cache_at_layer` is the
        pool's actual backing storage, so writing warmup garbage into a page
        a real request owns silently corrupts that request's KV cache.
        """
        assert len(dummy_pages) == self.B
        # Dummy-but-valid state (every request has exactly 1 real page, 1
        # token) so cuBLAS/flashinfer algo selection happens before capture,
        # as required by torch.cuda.graph.
        self.kv_indptr_buf.copy_(
            torch.arange(0, self.B + 1, device=self.device, dtype=torch.int32)
        )
        self.kv_indices_buf[: self.B].copy_(
            torch.tensor(dummy_pages, device=self.device, dtype=torch.int32)
        )
        self.kv_last_page_len_buf.fill_(1)
        self.positions_buf.zero_()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup_iters):
                self._plan()
                self._forward_once()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        self._plan()
        with torch.cuda.graph(self._graph):
            self._static_logits = self._forward_once()
        self._captured = True

    @torch.no_grad()
    def replay(self, embeds: torch.Tensor, position_ids: torch.Tensor, meta: dict) -> torch.Tensor:
        assert self._captured, "call capture() before replay()"
        self.embeds_buf.copy_(embeds)
        self.position_ids_buf.copy_(position_ids)
        self.positions_buf.copy_(meta["positions"])
        self.kv_indptr_buf.copy_(meta["kv_indptr"])
        self.kv_last_page_len_buf.copy_(meta["kv_last_page_len"])
        n = meta["kv_indices"].shape[0]
        self.kv_indices_buf[:n].copy_(meta["kv_indices"])
        self._plan()
        self._graph.replay()
        return self._static_logits.clone()
