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
        workspace: torch.Tensor | None = None,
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

        # Shared across every DecodeCudaGraph/PrefillCudaGraph instance (see
        # ContinuousEngine, which passes its own self.workspace here) -- this
        # is pure scratch space a captured graph reads/writes during ITS OWN
        # replay only, never preserved across calls, and only one graph ever
        # replays at a time (single-threaded engine loop, never concurrent).
        # A private 128MB workspace PER captured batch size was OOM-ing at
        # max_num_seqs=256 (256 decode graphs * 128MB = 32GB of pure
        # redundant scratch); sharing one buffer removes that waste entirely.
        self.workspace = (
            workspace if workspace is not None
            else torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        )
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


class PrefillCudaGraph:
    """One CUDA graph for a burst of `batch_size` SIMULTANEOUS fresh
    admissions, each prompt padded to a fixed bucket length `L` (qo_indptr=
    [0, L, 2L, ..., B*L] -- the batch_size=B generalization of the
    single-admission qo_indptr=[0, L] case; `DecodeCudaGraph` is the dual
    generalization, L=1 with B>1).

    HISTORY: this was tried, verified correct, and reverted once already
    this session (bench/test_prefill_burst_cuda_graph.py: 0 argmax
    mismatches across differently-sized requests in one burst) because a
    CLOSED-LOOP fixed-concurrency benchmark showed no win at c=48/64 -- but
    that benchmark's admission pattern is one giant synchronized burst
    (all N requests fire near-simultaneously), far bigger than any
    reasonably-captured burst size, so small-burst graphing could never
    have helped THAT pattern. Re-added after open-loop (genuine Poisson
    arrival) testing showed max_inflight staying far below the slot cap
    even after raising max_num_seqs 64->256 -- i.e. the bottleneck isn't
    slot capacity, it's that Poisson arrivals cluster (2-8 simultaneous
    admissions happening together is common even at moderate RPS), and
    each such cluster was forcing the slow eager multi-admission fallback.
    Small bursts are exactly what this scenario needs, unlike the
    closed-loop test's single 60+-request burst.

    Why padding is safe: with causal attention, request i's REAL last token
    (flat index ``i*L + real_len_i - 1``) only ever attends to keys within
    ITS OWN request at positions < real_len_i -- flashinfer's paged-KV
    attention never lets one request's query see another request's keys
    (that's the whole point of per-request kv_indptr), and within a request
    causal masking hides its own padding tail. So neither cross-request
    mixing nor a request's own padding can perturb the real hidden state,
    regardless of what (zero) embeddings the padding carries or what garbage
    KV it writes. Those padding positions DO get written into each request's
    own KV pages (pages are allocated for the full `L` upfront, see
    `ContinuousEngine`), but the caller resets each request's logical
    `page_table.length` back to its own `real_len` right after this call, so
    the next real decode step's append silently overwrites that padding KV in
    place before anything could ever read it. Net effect: bit-identical
    hidden state at every request's real last token, some wasted FLOPs on
    padding tails (bounded by `B * bucket_len`).

    Every one of `qo_indptr`, `kv_indptr`, `kv_last_page_len`, `positions`,
    and `batch_indices` is a FIXED, capture-time-only constant: every member
    of a burst is, by construction, a fresh admission writing exactly `L`
    tokens starting at KV position 0 -- so unlike `DecodeCudaGraph` (whose
    per-tick positions vary with how far each request has already generated),
    NOTHING about this graph's shape metadata changes across replays except
    the actual embeddings and which physical pages back each slot. `replay()`
    reflects that: it only ever copies `embeds_buf` and `kv_indices_buf`.
    """

    def __init__(
        self,
        model,
        cfg,
        kv_cache_at_layer: list[torch.Tensor],
        *,
        batch_size: int,
        bucket_len: int,
        page_size: int,
        device: str,
        dtype: torch.dtype,
        workspace: torch.Tensor | None = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.kv_cache_at_layer = kv_cache_at_layer
        self.B = batch_size
        self.L = bucket_len
        self.P = math.ceil(bucket_len / page_size)
        self.page_size = page_size
        self.device = device
        self.dtype = dtype
        self.sm_scale = 1.0 / math.sqrt(cfg.head_dim)

        B, L, P = self.B, self.L, self.P
        self.embeds_buf = torch.zeros(B * L, cfg.hidden_size, device=device, dtype=dtype)
        # ALL fixed for the lifetime of this graph -- see class docstring.
        self.position_ids_buf = torch.arange(L, device=device, dtype=torch.long).repeat(B)
        self.positions_buf = torch.arange(L, device=device, dtype=torch.int32).repeat(B)
        self.batch_indices_buf = torch.arange(
            B, device=device, dtype=torch.int32
        ).repeat_interleave(L)
        self.kv_indices_buf = torch.zeros(B * P, device=device, dtype=torch.int32)
        self.kv_indptr_buf = torch.arange(0, B * P + 1, P, device=device, dtype=torch.int32)
        self.kv_last_page_len_buf = torch.zeros(B, device=device, dtype=torch.int32)
        self.qo_indptr_buf = torch.arange(0, B * L + 1, L, device=device, dtype=torch.int32)

        self._extend_meta = {
            "batch_indices": self.batch_indices_buf,
            "positions": self.positions_buf,
            "kv_indices": self.kv_indices_buf,
            "kv_indptr": self.kv_indptr_buf,
            "kv_last_page_len": self.kv_last_page_len_buf,
        }

        # Shared workspace -- see DecodeCudaGraph's constructor comment.
        self.workspace = (
            workspace if workspace is not None
            else torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        )
        self.wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self.workspace, "NHD", use_cuda_graph=True,
            qo_indptr_buf=self.qo_indptr_buf,
            paged_kv_indptr_buf=self.kv_indptr_buf,
            paged_kv_indices_buf=self.kv_indices_buf,
            paged_kv_last_page_len_buf=self.kv_last_page_len_buf,
        )

        self._graph: torch.cuda.CUDAGraph | None = None
        self._static_hidden: torch.Tensor | None = None
        self._captured = False

    def _plan(self) -> None:
        self.wrapper.plan(
            self.qo_indptr_buf, self.kv_indptr_buf, self.kv_indices_buf, self.kv_last_page_len_buf,
            self.cfg.num_q_heads, self.cfg.num_kv_heads, self.cfg.head_dim, self.page_size,
            causal=True, sm_scale=self.sm_scale, q_data_type=self.dtype,
        )

    def _forward_once(self) -> torch.Tensor:
        return self.model.forward_extend(
            self.embeds_buf, self.position_ids_buf, self.wrapper,
            self.kv_cache_at_layer, self._extend_meta,
        )

    @torch.no_grad()
    def capture(self, dummy_pages: list[int], warmup_iters: int = 3) -> None:
        """`dummy_pages`: `self.B * self.P` pages allocated from the SAME
        pool purely for capture/warmup scratch, freed again immediately
        after. See `DecodeCudaGraph.capture` for why this must not touch a
        real request's pages."""
        assert len(dummy_pages) == self.B * self.P
        self.kv_indices_buf.copy_(torch.tensor(dummy_pages, device=self.device, dtype=torch.int32))
        last_page_len = ((self.L - 1) % self.page_size) + 1
        self.kv_last_page_len_buf.fill_(last_page_len)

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
            self._static_hidden = self._forward_once()
        self._captured = True

    @torch.no_grad()
    def replay(self, embeds_padded: torch.Tensor, kv_indices_concat: torch.Tensor) -> torch.Tensor:
        """`embeds_padded`: `[B*L, D]`, per-request padded embeds concatenated
        in slot order (real content in each request's first `real_len_i`
        rows, zeros after -- caller's job). `kv_indices_concat`: `[B*P]`,
        each request's OWN (exactly `P`) page ids concatenated in the SAME
        slot order, for pages already grown to cover the full `L`-token write
        per request (caller's job, via `PageTable.pages_needed_for(L)` +
        `pool.alloc`). Returns the FULL `[B*L, D]` hidden-state tensor --
        caller indexes `i*L + real_len_i - 1` per request `i`."""
        assert self._captured, "call capture() before replay()"
        self.embeds_buf.copy_(embeds_padded)
        self.kv_indices_buf.copy_(kv_indices_concat)
        self._plan()
        self._graph.replay()
        return self._static_hidden
