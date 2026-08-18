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

from nano_higgs.engine.decode_graph import DecodeCudaGraph, PrefillCudaGraph
from nano_higgs.layers.paged_attention import (
    PagedKVPool,
    PageTable,
    build_extend_metadata,
    build_position_ids,
)
from nano_higgs.models.higgs import sampler as S
from nano_higgs.models.higgs.runner import HiggsRunner
from nano_higgs.models.higgs.sampler import K_MAX, HiggsBatchedSamplerState, batched_step_direct
from nano_higgs.models.higgs.text_tokenizer import AUDIO_PLACEHOLDER_ID
from nano_higgs.models.higgs.vocoder import StreamingVocoder

logger = logging.getLogger(__name__)


class QueueFullError(RuntimeError):
    """Raised by ``submit()`` when the admission queue is at capacity.

    Callers (the HTTP layer) should turn this into a 429 rather than let the
    caller block -- an unbounded queue just moves the overload from "reject
    now" to "everyone's latency degrades together later", which is worse for
    both the rejected and the already-admitted requests.
    """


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
    # Voice cloning: pre-computed delay-encoded codec codes `[T, N]` for the
    # reference clip, plus its transcript. Both come from a registered voice
    # profile (nano_higgs.voices), so admission does NO audio decoding and no
    # codec-encoder pass -- the expensive part happened at registration time.
    # None on both => zero-shot, i.e. byte-identical to the pre-voice path.
    ref_codes_delayed: torch.Tensor | None = None
    ref_text: str | None = None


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
    ref_codes_delayed: torch.Tensor | None = None


class ContinuousEngine:
    def __init__(
        self,
        runner: HiggsRunner,
        *,
        max_num_seqs: int = 64,
        max_queue_depth: int | None = None,
        page_size: int = 16,
        max_num_pages: int | None = None,
        initial_codec_chunk_frames: int = 1,
        stream_stride: int = 75,
        decode_graph_batch_sizes: tuple[int, ...] | None = None,
        prefill_graph_buckets: tuple[int, ...] = (32, 48, 64, 96, 128),
        prefill_graph_burst_sizes: tuple[int, ...] = (1, 2, 3, 4, 6, 8),
        warmup_batch_sizes: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 16, 24, 32, 48, 64, 96, 128),
        warmup_text: str = (
            "Thank you for calling our support line today, how can I help "
            "you with your account?"
        ),
    ) -> None:
        # Default to EVERY batch size 1..max_num_seqs, not just powers of two.
        # Under real continuous-batching churn (one request finishes, another
        # is admitted) the active count is almost never a power of two, so a
        # sparse {1,2,4,8,16,32,64} set means most steady-state ticks miss the
        # graph and fall back to eager `forward_extend` -- which is where the
        # RPS loss vs. the dense/CUDA-graph'd path actually comes from (see
        # decode_graph.py's own profiling: ~31.5ms eager dispatch/tick vs
        # ~3.5ms graphed at batch=32 -- an ~9x per-tick difference, paid on
        # every miss). Capturing every size is a one-time startup cost.
        if decode_graph_batch_sizes is None:
            decode_graph_batch_sizes = tuple(range(1, max_num_seqs + 1))
        self.runner = runner
        self.model = runner.model
        self.cfg = runner.cfg
        self.N = runner.N
        self.dev = runner.device
        self.dt = self.model._dtype
        self.max_num_seqs = max_num_seqs
        # Requests waiting for a free slot, on top of the max_num_seqs already
        # active -- not "total in-flight capacity". Defaults to max_num_seqs,
        # i.e. at most one full house of admitted work may additionally queue
        # before new requests are shed with a 429.
        self.max_queue_depth = max_queue_depth if max_queue_depth is not None else max_num_seqs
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
        # 256MiB (up from the original 128MiB) for headroom on the (1,2,3,4,6,8)
        # burst_sizes x (32,48,64,96,128) buckets set.
        self.workspace = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=self.dev)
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
                device=self.dev, dtype=self.dt, workspace=self.workspace,
            )
            dummy_pages = self.pool.alloc(bs)
            graph.capture(dummy_pages)
            self.pool.free(dummy_pages)
            self._decode_graphs[bs] = graph
            logger.info("ContinuousEngine: captured decode CUDA graph for batch_size=%d", bs)

        # CUDA-graph-captured prefill for a BURST of `B` simultaneous
        # new-admissions (B in `prefill_graph_burst_sizes`), each padded to a
        # bucket length (in `prefill_graph_buckets`, picked to cover typical
        # TTS prompt lengths: ~33 tokens for a 50-char Hindi/English prompt,
        # ~57 for 100-char, ~67 for 150-char, ~87 for 200-char). B=1 is the
        # single-admission case; small B>1 covers Poisson-arrival clustering
        # (2-8 simultaneous admissions is common even at moderate RPS -- see
        # `PrefillCudaGraph`'s docstring for why this was reverted once under
        # closed-loop testing and re-added after open-loop testing showed a
        # different picture). A burst larger than every captured size, or any
        # prompt longer than every bucket, falls back to eager `_tick`.
        self._prefill_graphs: dict[tuple[int, int], PrefillCudaGraph] = {}
        for burst in sorted(set(prefill_graph_burst_sizes)):
            if burst > max_num_seqs:
                continue
            for bucket in sorted(set(prefill_graph_buckets)):
                graph = PrefillCudaGraph(
                    self.model, self.cfg, self.pool.kv_cache,
                    batch_size=burst, bucket_len=bucket,
                    page_size=page_size, device=self.dev, dtype=self.dt,
                    workspace=self.workspace,
                )
                dummy_pages = self.pool.alloc(burst * graph.P)
                graph.capture(dummy_pages)
                self.pool.free(dummy_pages)
                self._prefill_graphs[(burst, bucket)] = graph
                logger.info(
                    "ContinuousEngine: captured prefill CUDA graph for "
                    "burst=%d bucket_len=%d", burst, bucket,
                )

        self.admission_queue: "queue.Queue[AdmissionRequest]" = queue.Queue(maxsize=self.max_queue_depth)
        # Slots that have been flush()'ed (finishing) but whose tail chunk
        # hasn't resolved yet -- excluded from decode ticks; the NEXT poll()
        # result for one of these IS its final chunk (vocoder.stream executes
        # in launch order, and nothing new is ever launched for these slots).
        self._pending_final_slots: set[int] = set()

        # Real-execution warmup: graph *capture* above only exercises the
        # backbone+head forward via dummy data fed straight into
        # `_forward_once` -- it never touches `embed_codes`, the sampler, or
        # the vocoder/codec. bench/profile_burst_admission.py measured a
        # single `aten::index_select` call costing ~48ms of CPU time (vs
        # ~6.5us of actual CUDA time) on the FIRST real batch=32 decode tick
        # in a fresh process -- a classic first-touch cost (CUDA caching
        # allocator seeing a new tensor byte-size, ATen dispatch-key setup
        # for a new shape) that graph capture's dummy-data warmup never pays
        # because it bypasses this code path entirely. Running real
        # admissions through the full pipeline once per batch size here pays
        # that cost at startup instead of on live traffic.
        self._warmup_real(list(warmup_batch_sizes), warmup_text)

        self.ready_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _warmup_real(
        self, batch_sizes: list[int], warm_text: str, warmup_ticks: int = 10,
    ) -> None:
        def _noop_chunk(wav: torch.Tensor, is_final: bool) -> None:
            pass

        for b in sorted(set(batch_sizes)):
            if b > len(self.free_slots):
                continue
            slot_indices = [
                self._assign(AdmissionRequest(
                    request_id=f"__warmup_{b}_{i}", text=warm_text,
                    max_new_tokens=warmup_ticks + 2, temperature=0.75,
                    top_k=50, on_chunk=_noop_chunk,
                ))
                for i in range(b)
            ]
            self._admit_and_prefill(slot_indices)
            for _ in range(warmup_ticks):
                active = [i for i in slot_indices if i not in self._pending_final_slots]
                if not active:
                    break
                self._tick(active)

            # Drain the vocoder's async stream so finished slots' final
            # chunks resolve and get freed via _harvest's normal path; force
            # -free any stragglers so a slow codec decode never leaks a slot.
            for _ in range(20):
                self._harvest()
                if all(not self.slots[i].active for i in slot_indices):
                    break
                time.sleep(0.01)
            for slot_idx in slot_indices:
                self._pending_final_slots.discard(slot_idx)
                if self.slots[slot_idx].active:
                    self._free_slot(slot_idx)

        logger.info("ContinuousEngine: real-execution warmup done for batch sizes %s", batch_sizes)

    def submit(self, req: AdmissionRequest) -> None:
        try:
            self.admission_queue.put_nowait(req)
        except queue.Full as e:
            raise QueueFullError(
                f"admission queue is at capacity ({self.max_queue_depth}); retry after backoff"
            ) from e

    # -- worker thread --------------------------------------------------

    def _run(self) -> None:
        self.ready_event.set()
        while True:
            try:
                # New admissions are prefilled in their OWN tick, isolated
                # from the steady-state batch: `_tick` forces the eager
                # (uncaptured) path whenever ANY slot it's given still needs
                # its (multi-token) prompt prefill (see `_tick`'s
                # `pure_decode` check). Merging a fresh admission into the
                # same tick as the rest of the running batch used to force
                # the WHOLE batch through that ~9x-slower eager path on every
                # tick that had an arrival -- at sustained load, most of them.
                # Ticking the new admission(s) alone pays that eager cost for
                # just the new request(s); by the next tick they no longer
                # need_prefill, so the (unrelated, already-running) batch
                # stays on the CUDA-graph decode path uninterrupted.
                new_slots = self._admit_new()
                if new_slots:
                    self._admit_and_prefill(new_slots)

                # Second, non-blocking check: `_admit_and_prefill` above can
                # take tens of ms under a large burst. A request arriving
                # DURING that window would otherwise sit unnoticed until the
                # NEXT full loop iteration -- after the upcoming decode tick
                # too -- inflating its admission-queueing delay by a full
                # tick on top of what it already waited (measured ~38.5ms of
                # a ~266ms TTFT via bench/latency_breakdown.py). Catching it
                # here means it waits out at most the prefill already in
                # flight, not prefill+tick.
                more_new_slots = self._admit_new()
                if more_new_slots:
                    self._admit_and_prefill(more_new_slots)
                    new_slots = new_slots + more_new_slots

                decode_slots = [
                    i for i, s in enumerate(self.slots)
                    if s.active and i not in self._pending_final_slots and i not in new_slots
                ]
                any_active = any(s.active for s in self.slots)
                if not decode_slots:
                    if not any_active:
                        req = self.admission_queue.get()  # block until something arrives
                        slot_idx = self._assign(req)
                        self._admit_and_prefill([slot_idx])
                        continue
                    # Only pending-final slots remain (awaiting their tail
                    # chunk) -- nothing to decode, just keep harvesting.
                    self._harvest()
                    time.sleep(0.001)
                    continue
                self._tick(decode_slots)
            except Exception:
                logger.exception("ContinuousEngine tick failed")

    def _admit_new(self) -> list[int]:
        new_slots: list[int] = []
        while self.free_slots:
            try:
                req = self.admission_queue.get_nowait()
            except queue.Empty:
                break
            new_slots.append(self._assign(req))
        return new_slots

    def _assign(self, req: AdmissionRequest) -> int:
        slot_idx = self.free_slots.pop()
        slot = self.slots[slot_idx]
        slot.page_table = PageTable(self.page_size)
        slot.active = True
        slot.request_id = req.request_id
        # A voice-cloned request's prompt carries `num_ref_tokens` placeholder
        # positions for the reference audio, so it is LONGER than the zero-shot
        # prompt for the same text -- prefill cost and KV footprint grow with the
        # reference clip's length, not just the input text.
        slot.ref_codes_delayed = req.ref_codes_delayed
        n_ref = 0 if req.ref_codes_delayed is None else int(req.ref_codes_delayed.shape[0])
        slot.prompt_ids = self.runner.tok.build_prompt(
            req.text, num_ref_tokens=n_ref, reference_text=req.ref_text
        )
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
        return slot_idx

    def _free_slot(self, slot_idx: int) -> None:
        slot = self.slots[slot_idx]
        self.pool.free(slot.page_table.pages)
        slot.page_table = PageTable(self.page_size)
        slot.active = False
        slot.request_id = None
        slot.on_chunk = None
        # Drop the reference-codes handle or a finished slot keeps the voice's
        # tensor alive until the slot is reused.
        slot.ref_codes_delayed = None
        self.free_slots.append(slot_idx)
        self.vocoder.clear(slot_idx)

    @torch.no_grad()
    def _embed_prompt(self, slot: _Slot) -> torch.Tensor:
        """Prompt ids -> embeddings ``[T, D]``, applying the reference overlay.

        `build_prompt(num_ref_tokens=k)` leaves `k` AUDIO_PLACEHOLDER_ID (-100)
        positions after `<|ref_audio|>`. -100 is not a valid embedding row, so
        the ids MUST be clamped before `embed_text` (raw ids would index out of
        bounds), and those rows are then overwritten with the reference clip's
        own delay-encoded codec embeddings. The model conditions on the voice
        through those positions during prefill and generates normally after.

        Same overlay as `HiggsRunner._build_reference_embeds` (the single-request
        path); this is the batched/paged equivalent. Zero-shot slots take the
        untouched `embed_text` path, so they are unaffected.
        """
        ids = torch.tensor([slot.prompt_ids], dtype=torch.long, device=self.dev)
        ref = slot.ref_codes_delayed
        if ref is None:
            return self.model.embed_text(ids).squeeze(0)
        mask = ids[0] == AUDIO_PLACEHOLDER_ID
        n_placeholders = int(mask.sum().item())
        if n_placeholders != int(ref.shape[0]):
            # Would silently corrupt conditioning; fail the request instead.
            raise RuntimeError(
                f"reference overlay mismatch: prompt has {n_placeholders} placeholder(s) "
                f"but ref_codes_delayed has {int(ref.shape[0])} row(s)"
            )
        emb = self.model.embed_text(ids.clamp(min=0)).squeeze(0)
        emb[mask] = self.model.embed_codes(ref.to(self.dev)).to(emb.dtype)
        return emb

    def _pick_prefill_graph(self, burst_size: int, max_prompt_len: int) -> PrefillCudaGraph | None:
        best: PrefillCudaGraph | None = None
        for (b, bucket), graph in self._prefill_graphs.items():
            if b == burst_size and max_prompt_len <= bucket:
                if best is None or bucket < best.L:
                    best = graph
        return best  # None -> burst size not captured, or longer than every bucket

    def _admit_and_prefill(self, new_slots: list[int]) -> None:
        """Dispatch newly-admitted slot(s) to the graphed burst-prefill path
        when possible (exact burst size captured AND every prompt in the
        burst fits some bucket), else the eager `_tick` fallback -- a burst
        larger than every captured size, or a prompt longer than every
        bucket. See `PrefillCudaGraph`/`_pick_prefill_graph`."""
        max_len = max(self.slots[i].prompt_len for i in new_slots)
        graph = self._pick_prefill_graph(len(new_slots), max_len)
        if graph is not None:
            self._prefill_burst_graphed(new_slots, graph)
        else:
            self._tick(new_slots)

    @torch.no_grad()
    def _prefill_burst_graphed(self, slot_indices: list[int], graph: PrefillCudaGraph) -> None:
        assert len(slot_indices) == graph.B
        L = graph.L
        embeds_padded = torch.zeros(graph.B * L, self.cfg.hidden_size, device=self.dev, dtype=self.dt)
        kv_indices_parts: list[torch.Tensor] = []
        real_lens: list[int] = []

        for i, slot_idx in enumerate(slot_indices):
            slot = self.slots[slot_idx]
            real_len = slot.prompt_len
            real_lens.append(real_len)
            emb = self._embed_prompt(slot).to(self.dt)  # [real_len, D]
            embeds_padded[i * L : i * L + real_len] = emb

            # Pages for the FULL bucket (`L` tokens, not just `real_len`) --
            # `PrefillCudaGraph`'s docstring explains why writing (then
            # discarding) padding KV is safe. Table starts empty (fresh
            # admission), so this allocates exactly `graph.P` pages.
            n_pages = slot.page_table.pages_needed_for(L)
            slot.page_table.pages.extend(self.pool.alloc(n_pages))
            kv_indices_parts.append(
                torch.tensor(slot.page_table.pages, device=self.dev, dtype=torch.int32)
            )

        kv_indices_concat = torch.cat(kv_indices_parts, dim=0)
        hidden_full = graph.replay(embeds_padded, kv_indices_concat)

        hidden_last = torch.cat(
            [hidden_full[i * L + real_lens[i] - 1 : i * L + real_lens[i]]
             for i in range(graph.B)],
            dim=0,
        )
        logits = self.model.head(hidden_last)

        for i, slot_idx in enumerate(slot_indices):
            slot = self.slots[slot_idx]
            # Real logical length -- the next real decode step overwrites
            # the [real_len, L) padding KV in place before anything reads it.
            slot.page_table.length = real_lens[i]
            slot.needs_prefill = False

        self._apply_step(slot_indices, logits)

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

        # Batch all decode-only slots' embed_codes gather into ONE call
        # instead of one per slot -- measured 5.2x faster on this phase alone
        # (bench/profile_decode_step_breakdown.py: 2.09ms->0.40ms at batch=32,
        # 3.62ms->0.69ms at batch=64), and the win grows with batch size (a
        # separate small embedding-lookup kernel launch per slot vs one
        # launch for the whole tick). This is the common case: `decode_slots`
        # here already excludes freshly-admitted slots (see
        # `_admit_and_prefill`), so a mixed prefill+decode tick is the rare
        # eager-fallback path, not steady state.
        decode_only_positions = [
            i for i, slot_idx in enumerate(decode_slots)
            if not self.slots[slot_idx].needs_prefill
        ]
        decode_only_embeds: torch.Tensor | None = None
        if decode_only_positions:
            decode_only_slot_idxs = torch.tensor(
                [decode_slots[i] for i in decode_only_positions],
                dtype=torch.long, device=self.dev,
            )
            last_batch = self.sampler_pool.last_codes[decode_only_slot_idxs]  # [K, N]
            decode_only_embeds = self.model.embed_codes(last_batch).to(self.dt)  # [K, D]

        embeds_list: list[torch.Tensor | None] = [None] * len(decode_slots)
        req_list: list[tuple[PageTable, int] | None] = [None] * len(decode_slots)
        decode_only_cursor = 0
        for i, slot_idx in enumerate(decode_slots):
            slot = self.slots[slot_idx]
            if slot.needs_prefill:
                emb = self._embed_prompt(slot)  # [T0, D]
                n_new = emb.shape[0]
                slot.needs_prefill = False
            else:
                emb = decode_only_embeds[decode_only_cursor : decode_only_cursor + 1]
                decode_only_cursor += 1
                n_new = 1
            embeds_list[i] = emb
            n_pages = slot.page_table.pages_needed_for(slot.page_table.length + n_new)
            slot.page_table.pages.extend(self.pool.alloc(n_pages))
            slot.page_table.length += n_new
            req_list[i] = (slot.page_table, n_new)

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

        self._apply_step(decode_slots, logits)

    @torch.no_grad()
    def _apply_step(self, decode_slots: list[int], logits: torch.Tensor) -> None:
        active_t = torch.tensor(decode_slots, dtype=torch.long, device=self.dev)
        pool = self.sampler_pool
        delay = pool.delay_count[active_t]
        eoc = pool.eoc_countdown[active_t]
        done = pool.generation_done[active_t]
        last = pool.last_codes[active_t]
        temp_t = pool.temperature[active_t]
        # cfg.enable_top_p is a static, host-side flag (set once at startup,
        # not per-request) -- checking it costs nothing. The previous
        # `bool((top_p_vals >= 1.0).all())` forced a device->host sync on
        # EVERY tick just to ask "is anyone using top_p right now", measured
        # as one of several avoidable syncs dominating decode-tick wall time
        # (bench/profile_burst_admission.py: ~11ms of ~19ms/tick was
        # cudaStreamSynchronize, not compute).
        top_p_t = pool.top_p[active_t] if self.cfg.enable_top_p else None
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
