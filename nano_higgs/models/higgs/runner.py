# SPDX-License-Identifier: Apache-2.0
"""HiggsRunner: batch=1 eager zero-shot generation (Phase 1, correctness-first).

Prefill the text prompt -> sample the first (delayed) codebook frame -> AR decode
feeding each frame's fused embedding back in, driven by the delay/EOC state
machine, until EOC wind-down completes or max_new_tokens. Returns delayed codes;
`vocode()` turns them into a 24kHz waveform.

Phase 2 replaces this with a batched, paged-KV, CUDA-graph runner; the sampler /
delay-pattern / codec calls are identical.
"""

from __future__ import annotations

import torch
from transformers import AutoTokenizer

from nano_higgs.config import HiggsConfig
from nano_higgs.models.higgs import sampler as S
from nano_higgs.models.higgs.sampler import K_MAX, batched_step_direct
from nano_higgs.models.higgs.audio_codec import HiggsAudioCodec
from nano_higgs.models.higgs.delay_pattern import (
    apply_delay_pattern,
    get_or_load_codec,
    resolve_checkpoint,
    reverse_delay_pattern,
)
from nano_higgs.models.higgs.model import HiggsModel
from nano_higgs.models.higgs.text_tokenizer import HiggsTokenizerAdapter
from nano_higgs.models.higgs.vocoder import StreamingVocoder


class HiggsRunner:
    def __init__(self, cfg: HiggsConfig) -> None:
        self.cfg = cfg
        ckpt = resolve_checkpoint(cfg.model_path)
        self.model = HiggsModel.from_pretrained(cfg)
        self.tok = HiggsTokenizerAdapter(
            AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
        )
        self.codec: HiggsAudioCodec = get_or_load_codec(ckpt, cfg.device, cfg.dtype)
        self.device = cfg.device
        self.N = cfg.num_codebooks
        self._compiled_decode_step = None  # lazily built (see generate_delayed_batch_fast)

    def _get_compiled_decode_step(self):
        """Compile ``model.decode_step_static`` once and reuse across calls.

        ``torch.compile`` recompiles per input shape internally (its own guard
        cache), so a single compiled callable safely serves multiple batch
        sizes / cache lengths across calls -- we only need to build it once.
        """
        if self._compiled_decode_step is None:
            self._compiled_decode_step = torch.compile(
                self.model.decode_step_static, mode="reduce-overhead", fullgraph=True
            )
        return self._compiled_decode_step

    @torch.no_grad()
    def generate_delayed(
        self,
        text: str,
        *,
        max_new_tokens: int = 1024,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = None,
        seed: int | None = 12345,
    ) -> torch.Tensor:
        """Zero-shot -> ``[L, N]`` delayed codes (BOC/EOC included)."""
        if seed is not None:
            torch.manual_seed(seed)
        prompt_ids = torch.tensor(
            [self.tok.build_prompt(text)], dtype=torch.long, device=self.device
        )

        # prefill
        embeds = self.model.embed_text(prompt_ids)  # [1, T, D]
        hidden, cache = self.model.run(embeds)
        logits = self.model.head(hidden)  # [1, N, V]

        state = S.HiggsSamplerState(num_codebooks=self.N)
        frame = S.step(
            logits[0], state, temperature=temperature, top_p=top_p, top_k=top_k
        )  # [N] delayed
        frames = [frame]

        # decode
        while not state.generation_done and len(frames) < max_new_tokens:
            emb = self.model.embed_codes(frame.to(self.device)).view(1, 1, -1)
            hidden, cache = self.model.run(emb.to(self.model._dtype), cache)
            logits = self.model.head(hidden)
            frame = S.step(
                logits[0], state, temperature=temperature, top_p=top_p, top_k=top_k
            )
            if state.generation_done and bool((frame == S.STOP_CODE).all()):
                break
            frames.append(frame)

        return torch.stack(frames, dim=0).to(torch.long)  # [L, N]

    def _load_reference_waveform(self, path: str) -> tuple[torch.Tensor, int]:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        wav = torch.from_numpy(data)
        if wav.ndim == 2:  # [L, C] -> mono
            wav = wav.mean(dim=-1)
        return wav, sr

    def _build_reference_embeds(
        self, prompt_ids_1L: torch.Tensor, ref_codes_delayed: torch.Tensor
    ) -> torch.Tensor:
        """Overlay the reference audio's fused codebook embeddings at the
        ``-100`` placeholder positions ``build_prompt(num_ref_tokens=...)``
        left in the prompt. ``ref_codes_delayed`` rows must match the
        placeholder count exactly (enforced by the caller)."""
        mask = prompt_ids_1L[0] == -100
        text_embeds = self.model.embed_text(prompt_ids_1L.clamp(min=0))  # [1, T, D]
        ref_embeds = self.model.embed_codes(ref_codes_delayed.to(self.device))  # [N, D]
        text_embeds[0, mask] = ref_embeds.to(text_embeds.dtype)
        return text_embeds

    @torch.no_grad()
    def generate_delayed_cloned(
        self,
        text: str,
        *,
        reference_audio_path: str,
        reference_text: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = None,
        seed: int | None = 12345,
    ) -> torch.Tensor:
        """Voice-cloned generation -> ``[L, N]`` delayed codes.

        Prompt layout: ``<|tts|> <|ref_text|> tok(ref_text) <|ref_audio|>
        [-100]xN <|text|> tok(text) <|audio|>`` (``HiggsTokenizerAdapter.
        build_prompt``). The N placeholder positions get the reference
        audio's own (delay-encoded) codec-embedding overlaid in place of the
        text embedding there -- the model conditions on the reference voice
        through those positions during prefill, then generates normally.
        """
        if seed is not None:
            torch.manual_seed(seed)
        wav, sr = self._load_reference_waveform(reference_audio_path)
        ref_codes = self.codec.encode_reference(wav, sample_rate=sr)  # [T_ref, N]
        ref_codes_delayed = apply_delay_pattern(ref_codes)
        num_ref_tokens = ref_codes_delayed.shape[0]

        prompt_ids = torch.tensor(
            [self.tok.build_prompt(text, num_ref_tokens=num_ref_tokens, reference_text=reference_text)],
            dtype=torch.long, device=self.device,
        )
        embeds = self._build_reference_embeds(prompt_ids, ref_codes_delayed)

        hidden, cache = self.model.run(embeds)
        logits = self.model.head(hidden)
        state = S.HiggsSamplerState(num_codebooks=self.N)
        frame = S.step(logits[0], state, temperature=temperature, top_p=top_p, top_k=top_k)
        frames = [frame]
        while not state.generation_done and len(frames) < max_new_tokens:
            emb = self.model.embed_codes(frame.to(self.device)).view(1, 1, -1)
            hidden, cache = self.model.run(emb.to(self.model._dtype), cache)
            logits = self.model.head(hidden)
            frame = S.step(logits[0], state, temperature=temperature, top_p=top_p, top_k=top_k)
            if state.generation_done and bool((frame == S.STOP_CODE).all()):
                break
            frames.append(frame)
        return torch.stack(frames, dim=0).to(torch.long)

    @torch.no_grad()
    def generate_delayed_batch(
        self,
        texts: list[str],
        *,
        max_new_tokens: int = 1024,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = None,
        seed: int | None = 12345,
        return_stats: bool = False,
    ):
        """Batched zero-shot generation (Phase 2 throughput core).

        Same-length prompts are assumed for the throughput measurement (real
        continuous batching / variable length lands with the paged engine).
        Runs one batched backbone forward + one batched multi-codebook sample
        (``batched_step_direct``) per step for the whole batch — the design that
        must show flat step-time vs batch (GPU-saturating) to beat sglang-omni.
        Returns a list of ``[L_i, N]`` delayed-code tensors (or (list, stats)).
        """
        import time

        if seed is not None:
            torch.manual_seed(seed)
        B = len(texts)
        N = self.N
        dev = self.device
        dt = self.model._dtype
        prompt_rows = [self.tok.build_prompt(t) for t in texts]
        Tset = {len(p) for p in prompt_rows}
        if len(Tset) != 1:
            raise NotImplementedError(
                "generate_delayed_batch assumes equal-length prompts (throughput "
                "bench); variable length needs the paged engine (Phase 2 full)."
            )
        ids = torch.tensor(prompt_rows, dtype=torch.long, device=dev)  # [B, T]

        temp_t = torch.full((B,), float(temperature), device=dev)
        top_p_t = None if (top_p is None or not self.cfg.enable_top_p) else torch.full((B,), float(top_p), device=dev)
        tk = K_MAX if (top_k is None or top_k <= 0) else int(top_k)
        top_k_t = torch.full((B,), tk, dtype=torch.long, device=dev)

        # prefill
        torch.cuda.synchronize()
        t_pref = time.perf_counter()
        embeds = self.model.embed_text(ids)  # [B, T, D]
        hidden, cache = self.model.run(embeds)  # hidden [B, D]
        logits = self.model.head(hidden)  # [B, N, V]
        delay = torch.zeros(B, dtype=torch.long, device=dev)
        eoc = torch.full((B,), -1, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        last = torch.zeros(B, N, dtype=torch.long, device=dev)
        frame, delay, eoc, done, last = batched_step_direct(
            logits, delay, eoc, done, last,
            temperature=temp_t, top_p=top_p_t, top_k_buf=top_k_t,
        )
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t_pref

        frames = [frame]  # each [B, N]
        alive_hist = [int((~done).sum())]
        t_dec = time.perf_counter()
        steps = 0
        while not bool(done.all()) and len(frames) < max_new_tokens:
            emb = self.model.embed_codes(last).unsqueeze(1).to(dt)  # [B,1,D]
            hidden, cache = self.model.run(emb, cache)
            logits = self.model.head(hidden)
            frame, delay, eoc, done, last = batched_step_direct(
                logits, delay, eoc, done, last,
                temperature=temp_t, top_p=top_p_t, top_k_buf=top_k_t,
            )
            frames.append(frame)
            steps += 1
            alive_hist.append(int((~done).sum()))
        torch.cuda.synchronize()
        decode_s = time.perf_counter() - t_dec

        stacked = torch.stack(frames, dim=0).to(torch.long)  # [L, B, N]
        # Per-seq trim: after a seq hits EOC the sampler emits STOP_CODE(-1) rows
        # (padding until the whole batch finishes). Cut each seq at its first
        # STOP row so downstream never sees -1.
        is_stop = (stacked == S.STOP_CODE).all(dim=-1)  # [L, B]
        out: list[torch.Tensor] = []
        for b in range(B):
            stop_rows = torch.nonzero(is_stop[:, b], as_tuple=False)
            L_b = int(stop_rows[0]) if stop_rows.numel() else stacked.shape[0]
            out.append(stacked[:L_b, b, :].cpu())
        if not return_stats:
            return out
        total_frames = sum(a for a in alive_hist)  # frames actually computed for live seqs
        stats = {
            "batch": B, "steps": steps + 1, "prefill_s": prefill_s,
            "decode_s": decode_s, "L": stacked.shape[0],
            "decode_frames_per_s": (B * (steps + 1)) / max(decode_s, 1e-9),
            "step_ms": decode_s / max(steps, 1) * 1000,
        }
        return out, stats

    @torch.no_grad()
    def generate_delayed_batch_fast(
        self,
        texts: list[str],
        *,
        max_new_tokens: int = 800,
        max_cache_len: int | None = None,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = None,
        seed: int | None = 12345,
        use_compile: bool = True,
        return_stats: bool = False,
    ):
        """Batched generation on the Phase-2 fast path: ``StaticCache`` +
        GQA-native attention (``model.py: higgs_gqa_sdpa``) + optional
        ``torch.compile(reduce-overhead)``.

        Validated at batch=160/max_cache_len=896 (~720-frame Hindi audio):
        11.77ms/step compiled = 13,594 frames/s (90.6% of the 15k target),
        vs. 67.3ms/step (2,376 fps) before the GQA fix -- see
        IMPLEMENTATION_PLAN.md Phase 2 and bench/test_static_cache_compile.py.

        ``max_cache_len`` matters a lot: attention cost scales with it, not
        the true sequence position, so size it close to the real max need
        (prompt length + max_new_tokens), not an oversized default.
        """
        import time

        if seed is not None:
            torch.manual_seed(seed)
        B = len(texts)
        N = self.N
        dev = self.device
        dt = self.model._dtype
        prompt_rows = [self.tok.build_prompt(t) for t in texts]
        Tset = {len(p) for p in prompt_rows}
        if len(Tset) != 1:
            raise NotImplementedError(
                "generate_delayed_batch_fast assumes equal-length prompts; "
                "variable length needs the paged/continuous-batching engine."
            )
        T0 = next(iter(Tset))
        if max_cache_len is None:
            max_cache_len = T0 + max_new_tokens
        ids = torch.tensor(prompt_rows, dtype=torch.long, device=dev)  # [B, T]

        temp_t = torch.full((B,), float(temperature), device=dev)
        top_p_t = None if (top_p is None or not self.cfg.enable_top_p) else torch.full((B,), float(top_p), device=dev)
        tk = K_MAX if (top_k is None or top_k <= 0) else int(top_k)
        top_k_t = torch.full((B,), tk, dtype=torch.long, device=dev)

        decode_step = self._get_compiled_decode_step() if use_compile else self.model.decode_step_static

        # prefill
        torch.cuda.synchronize()
        t_pref = time.perf_counter()
        cache = self.model.new_static_cache(batch_size=B, max_cache_len=max_cache_len)
        embeds = self.model.embed_text(ids)  # [B, T, D]
        hidden = self.model.run_prefill_static(embeds, cache)  # [B, D]
        logits = self.model.head(hidden)  # [B, N, V]
        delay = torch.zeros(B, dtype=torch.long, device=dev)
        eoc = torch.full((B,), -1, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        last = torch.zeros(B, N, dtype=torch.long, device=dev)
        frame, delay, eoc, done, last = batched_step_direct(
            logits, delay, eoc, done, last,
            temperature=temp_t, top_p=top_p_t, top_k_buf=top_k_t,
        )
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t_pref

        frames = [frame]  # each [B, N]
        t_dec = time.perf_counter()
        steps = 0
        cache_position = torch.tensor([T0], device=dev)
        max_decode_steps = min(max_new_tokens, max_cache_len - T0) - 1
        while not bool(done.all()) and steps < max_decode_steps:
            emb = self.model.embed_codes(last).unsqueeze(1).to(dt)  # [B,1,D]
            hidden = decode_step(emb, cache, cache_position)
            cache_position = cache_position + 1
            logits = self.model.head(hidden)
            frame, delay, eoc, done, last = batched_step_direct(
                logits, delay, eoc, done, last,
                temperature=temp_t, top_p=top_p_t, top_k_buf=top_k_t,
            )
            frames.append(frame)
            steps += 1
        torch.cuda.synchronize()
        decode_s = time.perf_counter() - t_dec

        stacked = torch.stack(frames, dim=0).to(torch.long)  # [L, B, N]
        is_stop = (stacked == S.STOP_CODE).all(dim=-1)  # [L, B]
        out: list[torch.Tensor] = []
        for b in range(B):
            stop_rows = torch.nonzero(is_stop[:, b], as_tuple=False)
            L_b = int(stop_rows[0]) if stop_rows.numel() else stacked.shape[0]
            out.append(stacked[:L_b, b, :].cpu())
        if not return_stats:
            return out
        stats = {
            "batch": B, "steps": steps + 1, "prefill_s": prefill_s,
            "decode_s": decode_s, "L": stacked.shape[0], "max_cache_len": max_cache_len,
            "decode_frames_per_s": (B * (steps + 1)) / max(decode_s, 1e-9),
            "step_ms": decode_s / max(steps, 1) * 1000,
        }
        return out, stats

    @torch.no_grad()
    def generate_and_stream_batch(
        self,
        texts: list[str],
        *,
        max_new_tokens: int = 800,
        max_cache_len: int | None = None,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = None,
        seed: int | None = 12345,
        use_compile: bool = True,
        initial_codec_chunk_frames: int = 1,
        stream_stride: int = 75,
        return_stats: bool = False,
        on_chunk=None,
    ):
        """Phase-3: the fast decode path (Phase 2) + a ``StreamingVocoder`` run
        off the critical path (launch-on-decode-stream / harvest-via-poll, see
        vocoder.py). Returns ``{row: [chunk_0, chunk_1, ...]}`` waveform
        chunks per sequence, in emission order (chunk_0 is the low-TTFA
        initial chunk when ``initial_codec_chunk_frames`` is set).

        ``on_chunk(row: int, wav: Tensor, is_final: bool)``, if given, is
        called synchronously the moment each chunk is harvested (i.e. as soon
        as `poll()`/`drain()` confirms it's ready) -- this is what lets a
        server push audio to an HTTP client as it's produced instead of
        waiting for the whole batch to finish (see server/app.py).
        """
        import time

        if seed is not None:
            torch.manual_seed(seed)
        B = len(texts)
        N = self.N
        dev = self.device
        dt = self.model._dtype
        prompt_rows = [self.tok.build_prompt(t) for t in texts]
        Tset = {len(p) for p in prompt_rows}
        if len(Tset) != 1:
            raise NotImplementedError("equal-length prompts only (see generate_delayed_batch_fast)")
        T0 = next(iter(Tset))
        if max_cache_len is None:
            max_cache_len = T0 + max_new_tokens
        ids = torch.tensor(prompt_rows, dtype=torch.long, device=dev)

        temp_t = torch.full((B,), float(temperature), device=dev)
        top_p_t = None if (top_p is None or not self.cfg.enable_top_p) else torch.full((B,), float(top_p), device=dev)
        tk = K_MAX if (top_k is None or top_k <= 0) else int(top_k)
        top_k_t = torch.full((B,), tk, dtype=torch.long, device=dev)
        decode_step = self._get_compiled_decode_step() if use_compile else self.model.decode_step_static

        vocoder = StreamingVocoder(
            self.codec, num_codebooks=N, codebook_size=self.cfg.codebook_size,
            sample_rate=self.cfg.sample_rate,
            initial_codec_chunk_frames=initial_codec_chunk_frames,
            stream_stride=stream_stride,
        )
        vocoder.reset(list(range(B)))
        chunks: dict[int, list[torch.Tensor]] = {b: [] for b in range(B)}
        first_chunk_step: dict[int, int] = {}
        pending_final_rows: set[int] = set()

        def _emit(row: int, wav: torch.Tensor, is_final: bool) -> None:
            chunks[row].append(wav)
            first_chunk_step.setdefault(row, step_ref[0])
            if on_chunk is not None:
                on_chunk(row, wav, is_final)

        step_ref = [0]  # mutable box so _emit sees the current step from the closure

        t0 = time.perf_counter()
        cache = self.model.new_static_cache(batch_size=B, max_cache_len=max_cache_len)
        embeds = self.model.embed_text(ids)
        hidden = self.model.run_prefill_static(embeds, cache)
        logits = self.model.head(hidden)
        delay = torch.zeros(B, dtype=torch.long, device=dev)
        eoc = torch.full((B,), -1, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        last = torch.zeros(B, N, dtype=torch.long, device=dev)
        frame, delay, eoc, done, last = batched_step_direct(
            logits, delay, eoc, done, last, temperature=temp_t, top_p=top_p_t, top_k_buf=top_k_t,
        )
        active_rows = list(range(B))
        vocoder.on_new_frames(frame, active_rows)
        for row, wav in vocoder.poll().items():
            _emit(row, wav, is_final=row in pending_final_rows)
            pending_final_rows.discard(row)

        cache_position = torch.tensor([T0], device=dev)
        max_decode_steps = min(max_new_tokens, max_cache_len - T0) - 1
        step = 0
        while not bool(done.all()) and step < max_decode_steps:
            emb = self.model.embed_codes(last).unsqueeze(1).to(dt)
            hidden = decode_step(emb, cache, cache_position)
            cache_position = cache_position + 1
            logits = self.model.head(hidden)
            was_done = done.clone()
            frame, delay, eoc, done, last = batched_step_direct(
                logits, delay, eoc, done, last, temperature=temp_t, top_p=top_p_t, top_k_buf=top_k_t,
            )
            step += 1
            step_ref[0] = step
            # Single batched D2H transfer per step, not B per-element `.item()`
            # syncs (that anti-pattern was the exact per-step host-overhead bug
            # diagnosed in sglang-omni -- see docs/DIAGNOSIS.md). Everything
            # else in this loop stays GPU-side.
            was_done_cpu = was_done.tolist()
            done_cpu = done.tolist()
            active_rows = [b for b in range(B) if not was_done_cpu[b]]
            newly_done_rows = [b for b in range(B) if (not was_done_cpu[b]) and done_cpu[b]]
            if active_rows:
                vocoder.on_new_frames(frame, active_rows)
            if newly_done_rows:
                vocoder.flush(newly_done_rows)
                pending_final_rows.update(newly_done_rows)
            for row, wav in vocoder.poll().items():
                _emit(row, wav, is_final=row in pending_final_rows)
                pending_final_rows.discard(row)
        # Rows that hit max_new_tokens without ever reaching EOC never went
        # through the newly_done_rows->flush() path above; without this they'd
        # silently lose their tail audio (never flushed, so drain() has
        # nothing pending for them).
        still_active = [b for b in range(B) if not bool(done[b])]
        if still_active:
            vocoder.flush(still_active)
        for row, wav in vocoder.drain().items():
            _emit(row, wav, is_final=True)
            pending_final_rows.discard(row)
        total_s = time.perf_counter() - t0

        if not return_stats:
            return chunks
        stats = {
            "batch": B, "steps": step + 1, "total_s": total_s,
            "ttfa_steps": first_chunk_step,
        }
        return chunks, stats

    @torch.no_grad()
    def vocode(self, delayed_LN: torch.Tensor) -> torch.Tensor:
        """``[L, N]`` delayed codes -> mono 24kHz float32 waveform ``[T_audio]``."""
        codes_TN = reverse_delay_pattern(delayed_LN.to(self.device))
        vocab = self.cfg.codebook_size - 2  # mask BOC(1024)/EOC(1025)/STOP(-1) -> 0
        bad = (codes_TN >= vocab) | (codes_TN < 0)
        codes_TN = torch.where(bad, torch.zeros_like(codes_TN), codes_TN)
        return self.codec.decode(codes_TN).detach().to(torch.float32).cpu()

    @torch.no_grad()
    def tts(self, text: str, **kw) -> torch.Tensor:
        return self.vocode(self.generate_delayed(text, **kw))
