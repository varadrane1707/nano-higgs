# SPDX-License-Identifier: Apache-2.0
"""Streaming vocoder — decodes finished delayed code-frames to audio without
blocking the AR decode loop.

This is the fix for the sglang-omni GIL/plumbing ceiling (docs/DIAGNOSIS.md):
sglang-omni ran the AR engine and the vocoder as threads in ONE OS process,
contending for the GIL (measured: vocoder thread ~9s of a 22s profiling
window, mostly the codec's ConvTranspose forward). nano-higgs is already a
single Python call stack (no IPC), so the fix here is narrower but still real:

- The codec decode runs on a DEDICATED CUDA STREAM. A CUDA kernel launch
  releases the GIL for its duration and, on a separate stream, executes
  concurrently with whatever the AR loop's default-stream kernels are doing —
  so a vocoder decode call does not serialize behind/in front of the next AR
  step's GPU work the way a same-stream call would.
- Streaming windowing (when to decode, how much) mirrors the design already
  validated in sglang-omni's HiggsStreamingVocoderScheduler (57 passing unit
  tests there): an `initial_codec_chunk_frames` fast path for low first-audio
  latency, then steady `stream_stride`-frame chunks with a small overlap
  window (re-decoded and trimmed) to avoid ConvTranspose boundary artifacts,
  plus a holdback so the tail isn't re-decoded on every step.
- Batching: only coalesce READY rows whose window is the SAME raw length
  (`decode_batch` requires equal length to actually stack into one call).
  Do NOT batch desynchronized windows — batching the sglang-omni streaming
  vocoder across differently-progressed requests measured ~2x WORSE TTFT
  (see docs/DIAGNOSIS.md "known pitfalls"): draining pending work and
  regrouping added Python overhead up front that delayed the first chunk more
  than the codec batching saved. Equal-length batching (this module) has no
  such cost — the rows are already at the same point by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from nano_higgs.models.higgs.audio_codec import HiggsAudioCodec
from nano_higgs.models.higgs.delay_pattern import reverse_delay_pattern


@dataclass
class _SeqStreamState:
    delayed_rows: list[torch.Tensor] = field(default_factory=list)
    emitted_raw_frames: int = 0
    next_decode_rows: int = 0
    has_emitted: bool = False


@dataclass
class _DecodePlan:
    row: int
    frames: list[torch.Tensor]
    window_start_raw: int
    emit_until_raw: int
    delayed_count: int
    use_initial_chunk: bool
    is_final: bool


@dataclass
class _Pending:
    plan: _DecodePlan
    audio_gpu: torch.Tensor  # NOT yet copied to host -- stays on self.stream
    event: torch.cuda.Event


class StreamingVocoder:
    def __init__(
        self,
        codec: HiggsAudioCodec,
        *,
        num_codebooks: int,
        codebook_size: int,
        sample_rate: int = 24000,
        initial_codec_chunk_frames: int = 1,
        stream_stride: int = 75,
        stream_overlap_tokens: int = 8,
        stream_holdback_tokens: int = 4,
    ) -> None:
        self.codec = codec
        self.N = num_codebooks
        self.codebook_size = codebook_size
        self.sample_rate = sample_rate
        self.initial_codec_chunk_frames = initial_codec_chunk_frames
        self.stream_stride = stream_stride
        self.stream_overlap_tokens = stream_overlap_tokens
        self.stream_holdback_tokens = stream_holdback_tokens
        self.stream = torch.cuda.Stream(device=codec.device)
        self._states: dict[int, _SeqStreamState] = {}
        self._samples_per_frame = self._resolve_samples_per_frame(codec)
        self._pending: list[_Pending] = []

    @staticmethod
    def _resolve_samples_per_frame(codec: HiggsAudioCodec) -> int | None:
        cfg = getattr(getattr(codec, "model", None), "config", None)
        hop = getattr(cfg, "hop_length", None)
        return int(hop) if hop else None

    def reset(self, rows: list[int]) -> None:
        """(Re)initialize per-row stream state for a fresh batch of requests."""
        for r in rows:
            self._states[r] = _SeqStreamState()

    def clear(self, row: int) -> None:
        self._states.pop(row, None)

    # -- windowing (plan / finalize split, mirrors sglang-omni) ------------

    def _plan(self, row: int, is_final: bool) -> _DecodePlan | None:
        state = self._states[row]
        N = self.N
        delayed_count = len(state.delayed_rows)
        if delayed_count < N:
            return None
        raw_total = delayed_count - N + 1

        steady_codec_frames = max(1, self.stream_stride - N + 1)
        use_initial_chunk = (
            0 < self.initial_codec_chunk_frames < steady_codec_frames
            and not state.has_emitted
        )
        first_decode_rows = max(N, self.initial_codec_chunk_frames + N - 1)
        next_decode_rows = state.next_decode_rows or (
            first_decode_rows
            if use_initial_chunk and not is_final
            else max(N, self.stream_stride)
        )
        if not is_final and delayed_count < next_decode_rows:
            state.next_decode_rows = next_decode_rows
            return None

        emit_until_raw = raw_total
        if use_initial_chunk and not is_final:
            emit_until_raw = min(raw_total, self.initial_codec_chunk_frames)
        elif not is_final and self.stream_holdback_tokens:
            emit_until_raw = max(0, raw_total - self.stream_holdback_tokens)
        if emit_until_raw < state.emitted_raw_frames or (
            emit_until_raw == state.emitted_raw_frames and not is_final
        ):
            state.next_decode_rows = delayed_count + self.stream_stride
            return None

        window_start_raw = max(0, state.emitted_raw_frames - self.stream_overlap_tokens)
        rows_end = emit_until_raw + N - 1
        frames = state.delayed_rows[window_start_raw:rows_end]
        return _DecodePlan(
            row=row, frames=frames, window_start_raw=window_start_raw,
            emit_until_raw=emit_until_raw, delayed_count=delayed_count,
            use_initial_chunk=use_initial_chunk, is_final=is_final,
        )

    def _finalize(self, plan: _DecodePlan, audio: torch.Tensor) -> torch.Tensor | None:
        state = self._states[plan.row]
        decoded_raw_frames = plan.emit_until_raw - plan.window_start_raw
        spf = self._samples_per_frame or max(
            int(audio.shape[-1]) // max(decoded_raw_frames, 1), 1
        )
        trim_frames = state.emitted_raw_frames - plan.window_start_raw
        trim_samples = min(int(trim_frames * spf), int(audio.shape[-1]))
        if not plan.is_final and self._samples_per_frame is not None:
            new_frames = plan.emit_until_raw - state.emitted_raw_frames
            emit_samples = int(new_frames * spf)
            delta = audio[trim_samples : trim_samples + emit_samples].contiguous()
        else:
            delta = audio[trim_samples:].contiguous()
        if delta.numel() == 0:
            state.next_decode_rows = plan.delayed_count + self.stream_stride
            return None
        state.emitted_raw_frames = plan.emit_until_raw
        state.next_decode_rows = (
            max(self.N, self.stream_stride) + self.stream_stride
            if plan.use_initial_chunk and not plan.is_final
            else plan.delayed_count + self.stream_stride
        )
        state.has_emitted = True
        return delta

    def _frames_to_codes(self, frames: list[torch.Tensor]) -> torch.Tensor:
        delayed_LN = torch.stack(frames, dim=0).to(torch.long)
        codes_TN = reverse_delay_pattern(delayed_LN)
        vocab = self.codebook_size - 2
        bad = (codes_TN >= vocab) | (codes_TN < 0)
        return torch.where(bad, torch.zeros_like(codes_TN), codes_TN)

    def _decode_gpu(self, codes_list: list[torch.Tensor]) -> list[torch.Tensor]:
        """Same math as ``HiggsAudioCodec.decode[_batch]`` but WITHOUT the
        blocking ``.cpu()`` they call internally -- that sync would stall the
        single Python thread driving the AR loop even though the kernels run
        on a separate stream (there's no second thread to keep issuing AR
        steps while this thread blocks). Stay on GPU; the caller copies to
        host only after an event confirms the work is actually done (`poll`).
        """
        model = self.codec.model
        if len(codes_list) == 1:
            codes_BNT = (
                codes_list[0].transpose(0, 1).unsqueeze(0)
                .to(device=self.codec.device, dtype=torch.long)
            )
            return [model.decode(codes_BNT).audio_values.squeeze(0).squeeze(0)]
        stacked = torch.stack(codes_list)
        codes_BNT = stacked.transpose(1, 2).to(device=self.codec.device, dtype=torch.long)
        audio = model.decode(codes_BNT).audio_values
        return [audio[j, 0] for j in range(len(codes_list))]

    # -- main entry point ---------------------------------------------------

    @torch.no_grad()
    def on_new_frames(self, frame_BN: torch.Tensor, active_rows: list[int]) -> None:
        """Append one new delayed frame per active row and LAUNCH (does not
        wait for) decoding of any windows that just became ready. Call
        ``poll()`` on subsequent steps to harvest finished audio -- this
        launch/resolve split is what actually keeps the vocoder off the AR
        loop's critical path (see module + ``_decode_gpu`` docstrings).
        """
        for row in active_rows:
            self._states[row].delayed_rows.append(frame_BN[row].detach())
        plans = [p for row in active_rows if (p := self._plan(row, is_final=False)) is not None]
        self._launch(plans)

    @torch.no_grad()
    def flush(self, rows: list[int]) -> None:
        """Launch the final decode for rows that just finished generating
        (tail chunk, including the overlap/holdback region steady-state
        emission withholds). Harvest via ``poll()``/``drain()``."""
        plans = [p for row in rows if (p := self._plan(row, is_final=True)) is not None]
        self._launch(plans)

    def _launch(self, plans: list[_DecodePlan]) -> None:
        if not plans:
            return
        # Group by equal raw window length -- only equal-length windows can be
        # stacked into one decode_batch call (see module docstring).
        groups: dict[int, list[_DecodePlan]] = {}
        for p in plans:
            groups.setdefault(len(p.frames), []).append(p)
        with torch.cuda.stream(self.stream):
            for group in groups.values():
                codes_list = [self._frames_to_codes(p.frames) for p in group]
                audios = self._decode_gpu(codes_list)
                for p, audio in zip(group, audios):
                    event = torch.cuda.Event()
                    event.record(self.stream)
                    self._pending.append(_Pending(plan=p, audio_gpu=audio, event=event))

    def poll(self) -> dict[int, torch.Tensor]:
        """Non-blocking: harvest audio for any pending decode whose CUDA
        event has already completed. Call every AR step; cheap when nothing
        is ready (just `event.query()` checks, no sync)."""
        if not self._pending:
            return {}
        out: dict[int, torch.Tensor] = {}
        still_pending: list[_Pending] = []
        for item in self._pending:
            if item.event.query():
                delta = self._finalize(item.plan, item.audio_gpu.detach().to(torch.float32))
                if delta is not None:
                    out[item.plan.row] = delta.cpu()
            else:
                still_pending.append(item)
        self._pending = still_pending
        return out

    def drain(self) -> dict[int, torch.Tensor]:
        """Blocking: wait for and harvest ALL pending decodes (call once
        after the AR loop finishes, to collect any tail chunks still in
        flight -- there's nothing left to overlap with at that point)."""
        if self._pending:
            self.stream.synchronize()
        out: dict[int, torch.Tensor] = {}
        for item in self._pending:
            delta = self._finalize(item.plan, item.audio_gpu.detach().to(torch.float32))
            if delta is not None:
                out[item.plan.row] = delta.cpu()
        self._pending = []
        return out
