# SPDX-License-Identifier: Apache-2.0
"""True continuous batching: new requests slot into an already-running batch
as others finish, instead of waiting for the whole batch to complete.

Built on `layers/paged_attention.py` (flashinfer paged KV, verified against
the dense StaticCache path in bench/test_paged_backbone.py + an end-to-end
generation check in bench/test_paged_generate.py -- natural EOC, valid
speech). Reuses existing, already-validated pieces via the same gather/scatter
pattern the dense CUDA-graph path already used for its per-row state:
- `HiggsBatchedSamplerState` / `batched_step_direct` (sampler.py) -- per-slot
  delay/EOC/last-codes state, indexed by SLOT number (not batch position),
  exactly like the dense path indexed by row.
- `StreamingVocoder` (vocoder.py) -- already keyed by an arbitrary int ("row"
  there, "slot" here), no changes needed.

One background thread owns everything (GPU, page pool, sampler state,
vocoder); HTTP handlers only call `submit()` and read their own output queue.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import flashinfer
import torch

from nano_higgs.engine.decode_graph import DecodeCudaGraph
from nano_higgs.layers.paged_attention import (
    PagedKVPool,
    PageTable,
    build_extend_metadata,
    build_position_ids,
)
from nano_higgs.models.higgs import sampler as S
from nano_higgs.models.higgs.runner import HiggsRunner
from nano_higgs.models.higgs.sampler import K_MAX, HiggsBatchedSamplerState, batched_step_direct
from nano_higgs.models.higgs.vocoder import StreamingVocoder

logger = logging.getLogger(__name__)


@dataclass
class AdmissionRequest:
    request_id: str
    text: str
    max_new_tokens: int = 800
    temperature: float = 0.8
    top_k: int | None = 50
    top_p: float | None = None
    seed: int | None = None
    on_chunk: Callable[[torch.Tensor, bool], None] | None = None


@dataclass
class _Slot:
    page_table: PageTable
    active: bool = False
    request_id: str | None = None
    prompt_ids: list[int] | None = None
    prompt_len: int = 0
    needs_prefill: bool = False
    max_new_tokens: int = 800
    on_chunk: Callable[[torch.Tensor, bool], None] | None = None
    steps_done: int = 0


class ContinuousEngine:
    def __init__(
        self,
        runner: HiggsRunner,
        *,
        max_num_seqs: int = 64,
        page_size: int = 16,
        max_num_pages: int | None = None,
        initial_codec_chunk_frames: int = 1,
        stream_stride: int = 75,
        decode_graph_batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
    ) -> None:
        self.runner = runner
        self.model = runner.model
        self.cfg = runner.cfg
        self.N = runner.N
        self.dev = runner.device
        self.dt = self.model._dtype
        self.max_num_seqs = max_num_seqs
        self.page_size = page_size

        # Headroom: max_num_seqs concurrent sequences, each up to ~1200 tokens
        # (prompt + max_new_tokens), plus some slack.
        if max_num_pages is None:
            max_num_pages = math.ceil(max_num_seqs * 1200 / page_size) + max_num_seqs
        self.pool = PagedKVPool(
            num_layers=self.cfg.num_layers, num_kv_heads=self.cfg.num_kv_heads,
            head_dim=self.cfg.head_dim, page_size=page_size, max_num_pages=max_num_pages,
            device=self.dev, dtype=self.dt,
        )
        self.workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=self.dev)
        self.wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace, "NHD")
        self.sm_scale = 1.0 / math.sqrt(self.cfg.head_dim)

        self.sampler_pool = HiggsBatchedSamplerState(max_num_seqs, self.N, device=self.dev)
        self.slots: list[_Slot] = [_Slot(PageTable(page_size)) for _ in range(max_num_seqs)]
        self.free_slots: list[int] = list(range(max_num_seqs))

        self.vocoder = StreamingVocoder(
            runner.codec, num_codebooks=self.N, codebook_size=self.cfg.codebook_size,
            sample_rate=self.cfg.sample_rate,
            initial_codec_chunk_frames=initial_codec_chunk_frames,
            stream_stride=stream_stride,
        )

        # CUDA-graph-captured pure-decode tick (every active slot contributes
        # exactly 1 new token -- the steady-state common case). Verified
        # bit-exact vs eager forward_extend (bench/test_decode_cuda_graph.py:
        # 0/10240 argmax mismatches over 40 growing-length ticks at batch=32)
        # and ~2.5x faster per tick (eager Python/kernel-launch dispatch
        # overhead dominates at this batch size -- see
        # bench/profile_continuous_tick.py). One graph per fixed batch size;
        # a tick that doesn't exactly match a captured size, or mixes in a
        # fresh prefill, falls back to eager forward_extend (see _tick).
        max_pages_per_seq = math.ceil(1200 / page_size)
        self._decode_graphs: dict[int, DecodeCudaGraph] = {}
        for bs in sorted(set(decode_graph_batch_sizes)):
            if bs > max_num_seqs:
                continue
            graph = DecodeCudaGraph(
                self.model, self.cfg, self.pool.kv_cache, batch_size=bs,
                max_pages_per_seq=max_pages_per_seq, page_size=page_size,
                device=self.dev, dtype=self.dt,
            )
            dummy_pages = self.pool.alloc(bs)
            graph.capture(dummy_pages)
            self.pool.free(dummy_pages)
            self._decode_graphs[bs] = graph
            logger.info("ContinuousEngine: captured decode CUDA graph for batch_size=%d", bs)

        self.admission_queue: "queue.Queue[AdmissionRequest]" = queue.Queue()
        # Slots that have been flush()'ed (finishing) but whose tail chunk
        # hasn't resolved yet -- excluded from decode ticks; the NEXT poll()
        # result for one of these IS its final chunk (vocoder.stream executes
        # in launch order, and nothing new is ever launched for these slots).
        self._pending_final_slots: set[int] = set()
        self.ready_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, req: AdmissionRequest) -> None:
        self.admission_queue.put(req)

    # -- worker thread --------------------------------------------------

    def _run(self) -> None:
        self.ready_event.set()
        while True:
            try:
                self._admit_new()
                decode_slots = [
                    i for i, s in enumerate(self.slots)
                    if s.active and i not in self._pending_final_slots
                ]
                any_active = any(s.active for s in self.slots)
                if not decode_slots:
                    if not any_active:
                        req = self.admission_queue.get()  # block until something arrives
                        self._assign(req)
                        continue
                    # Only pending-final slots remain (awaiting their tail
                    # chunk) -- nothing to decode, just keep harvesting.
                    self._harvest()
                    time.sleep(0.001)
                    continue
                self._tick(decode_slots)
            except Exception:
                logger.exception("ContinuousEngine tick failed")

    def _admit_new(self) -> None:
        while self.free_slots:
            try:
                req = self.admission_queue.get_nowait()
            except queue.Empty:
                return
            self._assign(req)

    def _assign(self, req: AdmissionRequest) -> None:
        slot_idx = self.free_slots.pop()
        slot = self.slots[slot_idx]
        slot.page_table = PageTable(self.page_size)
        slot.active = True
        slot.request_id = req.request_id
        slot.prompt_ids = self.runner.tok.build_prompt(req.text)
        slot.prompt_len = len(slot.prompt_ids)
        slot.needs_prefill = True
        slot.max_new_tokens = req.max_new_tokens
        slot.on_chunk = req.on_chunk
        slot.steps_done = 0
        self._pending_final_slots.discard(slot_idx)  # defensive; should be a no-op

        self.sampler_pool.reset_row(slot_idx)
        tk = K_MAX if (req.top_k is None or req.top_k <= 0) else int(req.top_k)
        self.sampler_pool.temperature[slot_idx] = float(req.temperature)
        self.sampler_pool.top_p[slot_idx] = float(req.top_p) if req.top_p is not None else 1.0
        self.sampler_pool.top_k[slot_idx] = tk
        self.vocoder.reset([slot_idx])
        if req.seed is not None:
            torch.manual_seed(req.seed)

    def _free_slot(self, slot_idx: int) -> None:
        slot = self.slots[slot_idx]
        self.pool.free(slot.page_table.pages)
        slot.page_table = PageTable(self.page_size)
        slot.active = False
        slot.request_id = None
        slot.on_chunk = None
        self.free_slots.append(slot_idx)
        self.vocoder.clear(slot_idx)

    @torch.no_grad()
    def _tick(self, decode_slots: list[int]) -> None:
        graph = self._decode_graphs.get(len(decode_slots))
        # The captured graph assumes every request contributes exactly one
        # new token (built with qo_indptr=[0,1,...,B] fixed at capture time);
        # a slot still needing its (multi-token) prompt prefill breaks that
        # assumption, so any prefill in this tick forces the eager fallback.
        pure_decode = graph is not None and not any(
            self.slots[i].needs_prefill for i in decode_slots
        )

        embeds_list: list[torch.Tensor] = []
        req_list: list[tuple[PageTable, int]] = []
        for slot_idx in decode_slots:
            slot = self.slots[slot_idx]
            if slot.needs_prefill:
                ids = torch.tensor([slot.prompt_ids], dtype=torch.long, device=self.dev)
                emb = self.model.embed_text(ids).squeeze(0)  # [T0, D]
                n_new = emb.shape[0]
                slot.needs_prefill = False
            else:
                last = self.sampler_pool.last_codes[slot_idx : slot_idx + 1]
                emb = self.model.embed_codes(last).to(self.dt)  # [1, D]
                n_new = 1
            embeds_list.append(emb)
            n_pages = slot.page_table.pages_needed_for(slot.page_table.length + n_new)
            slot.page_table.pages.extend(self.pool.alloc(n_pages))
            slot.page_table.length += n_new
            req_list.append((slot.page_table, n_new))

        embeds_flat = torch.cat(embeds_list, dim=0).to(self.dt)
        meta = build_extend_metadata(req_list, self.dev)
        position_ids = build_position_ids(req_list, self.dev)

        if pure_decode:
            logits = graph.replay(embeds_flat, position_ids, meta)
        else:
            self.wrapper.plan(
                meta["qo_indptr"], meta["kv_indptr"], meta["kv_indices"], meta["kv_last_page_len"],
                self.cfg.num_q_heads, self.cfg.num_kv_heads, self.cfg.head_dim, self.page_size,
                causal=True, sm_scale=self.sm_scale, q_data_type=self.dt,
            )
            hidden_flat = self.model.forward_extend(
                embeds_flat, position_ids, self.wrapper, self.pool.kv_cache, meta,
            )
            last_idx = meta["qo_indptr"][1:] - 1
            hidden_last = hidden_flat[last_idx]
            logits = self.model.head(hidden_last)

        active_t = torch.tensor(decode_slots, dtype=torch.long, device=self.dev)
        pool = self.sampler_pool
        delay = pool.delay_count[active_t]
        eoc = pool.eoc_countdown[active_t]
        done = pool.generation_done[active_t]
        last = pool.last_codes[active_t]
        temp_t = pool.temperature[active_t]
        top_p_vals = pool.top_p[active_t]
        top_p_t = None if bool((top_p_vals >= 1.0).all()) else top_p_vals
        top_k_t = pool.top_k[active_t]

        frame, new_delay, new_eoc, new_done, new_last = batched_step_direct(
            logits, delay, eoc, done, last,
            temperature=temp_t, top_p=top_p_t, top_k_buf=top_k_t,
        )
        # batched_step_direct returns int64; the pool buffers are int32/bool/
        # long -- cast before scatter-write (matches the dense CUDA-graph
        # path's existing `.to(dtype)` pattern for the same reason).
        pool.delay_count[active_t] = new_delay.to(pool.delay_count.dtype)
        pool.eoc_countdown[active_t] = new_eoc.to(pool.eoc_countdown.dtype)
        pool.generation_done[active_t] = new_done
        pool.last_codes[active_t] = new_last.to(pool.last_codes.dtype)

        frame_full = torch.zeros(self.max_num_seqs, self.N, dtype=torch.long, device=self.dev)
        frame_full[active_t] = frame
        self.vocoder.on_new_frames(frame_full, decode_slots)

        new_done_cpu = new_done.tolist()  # ONE batched D2H sync, not per-row
        newly_done: list[int] = []
        for i, slot_idx in enumerate(decode_slots):
            slot = self.slots[slot_idx]
            slot.steps_done += 1
            hit_cap = slot.steps_done >= slot.max_new_tokens
            if new_done_cpu[i] or hit_cap:
                newly_done.append(slot_idx)
        if newly_done:
            self.vocoder.flush(newly_done)
            self._pending_final_slots.update(newly_done)

        self._harvest()

    def _harvest(self) -> None:
        """Non-blocking: dispatch any vocoder chunks that resolved since the
        last tick. A polled chunk for a slot in `_pending_final_slots` IS that
        slot's tail (nothing else is ever launched for it afterwards, and the
        vocoder's CUDA stream executes launches in order) -- free it here.
        """
        for slot_idx, wav in self.vocoder.poll().items():
            slot = self.slots[slot_idx]
            is_final = slot_idx in self._pending_final_slots
            if slot.on_chunk is not None:
                slot.on_chunk(wav, is_final)
            if is_final:
                self._pending_final_slots.discard(slot_idx)
                self._free_slot(slot_idx)
