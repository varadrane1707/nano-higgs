# nano-higgs implementation plan

Ordered, each phase independently testable. Target: **15 RPS Hindi (~720-frame
audio) @ <200ms TTFT p50 on one H100**. Current sglang-omni ceiling: ~10 RPS,
GPU 30–50% (architectural — see `docs/DIAGNOSIS.md`).

Env to run/validate anything (from `../scratch_prof/` lessons):
- conda env `higgs` (`/home/k8s-worker-node/anaconda3/envs/higgs/bin`): torch
  2.11+cu130, flash-attn-4, flashinfer, triton 3.6. `nvcc` 13.1 available.
- Model snapshot: `~k8s-worker-node/.cache/huggingface/hub/models--bosonai--higgs-audio-v3-tts-4b/snapshots/32e13878.../`
  (use the local path + `HF_HUB_OFFLINE=1`; repo-id resolution needs network).
- **Never put `sleep` in a Bash tool call** (sandbox kills it); poll instead.

---

## Phase 0 — reuse audit & harness (0.5d)
- [x] Port fused embed/head, sampler (delay/EOC SM), delay pattern, codec,
      tokenizer, vendored codec tokenizer into `models/higgs/`.
- [ ] Copy `../scratch_prof/openloop.py` to `bench/openloop.py`.
- [ ] Standalone micro-tests: delay round-trip (done inline), codec
      decode_batch latency (see `../scratch_prof/codec_micro.py`: ~4ms single,
      ~0.2ms/item batched at B=64), fused head shape `[B,2560]→[B,8,1026]`.

## Phase 1 — single-request zero-shot path — CORRECTNESS FIRST  ✅ DONE
Goal: one request in → correct waveform out. **ACHIEVED**: `bench/smoke_zero_shot.py`
generates 175 delayed frames → 6.72s audio, terminates on natural EOC; waveform
verified speech-like (DR 67.9dB, active-frac 0.73, ZCR 0.14, no NaN). Standalone,
no sglang. Implemented with a HF `Qwen3Model` backbone (eager, HF DynamicCache) —
throughput is Phase 2's job (RTF ~1.6 here: eager, batch 1, 175 serial steps).
Caveats for exact parity: HF RoPE is fp32 (Higgs trained bf16); seed is global
(sglang uses per-req) — intelligibility parity yes, bit-exact no. A/B vs the
sglang server is a nice-to-have.
- [x] `models/higgs/model.py`: HF Qwen3Model backbone + fused embed/head +
      checkpoint loader (body.*→backbone, text_embedding→embed_tokens,
      modality_embeddings.0.embedding→fused embed/head tied).
- [x] `models/higgs/runner.py`: batch=1 prefill→decode loop (sampler.step +
      delay pattern) + `vocode()`.
- [x] tokenizer prompt (`<|tts|> <|text|> tok(text) <|audio|>`), codec vocode.
- Original detailed sub-tasks (for the Phase-2 paged rewrite) kept below:
- [ ] `models/higgs/model.py`: Qwen3-4B backbone (adapt nano-vllm `qwen3.py`:
      GQA 32/8, head_dim 128, QK-norm, rope_theta 1e6; call `truncate_rope_to_bf16`
      after load) + `HiggsFusedMultiTextEmbedding` (input embeds) +
      `HiggsFusedMultiTextHead` (`[L,2560]→[L,8,1026]`, tied). Weight loader maps
      the checkpoint prefixes (see sglang-omni `weight_loader.py` `_BACKBONE_PREFIX_MAP`).
- [ ] `layers/attention.py`: `flash_attn_varlen_func` (prefill) +
      `flash_attn_with_kvcache` (decode); simple contiguous KV first (paging in P2).
- [ ] `models/higgs/runner.py` (eager, batch=1): prefill (overlay ref/-100
      placeholders — none for zero-shot), then AR loop: fused head → `sampler.step`/
      `batched_step_direct` (reuse `models/higgs/sampler.py`) → append delayed frame.
      Stop on EOC-countdown or max_new_tokens.
- [ ] `models/higgs/vocoder.py`: reverse delay → `codec.decode` → waveform.
- **Accept:** byte-comparable (or perceptually identical) audio vs sglang-omni
      for a fixed seed; TTFT ≈ 105ms warm at batch 1.

## Phase 2 — batched continuous engine + paged KV — THROUGHPUT (core fix DONE)
Goal: many concurrent requests, GPU-saturating, no per-frame IPC.

**KEY RESULT (2026-07-09):** at the real target shape (batch=160, max_cache_len=896,
matching ~720-frame Hindi audio), decode step time went from A NAIVE 67.3ms/step
(2,376 frames/s — worse than sglang-omni!) to **11.77ms/step = 13,594 frames/s
(90.6% of the 15k target)** via two fixes, no custom CUDA kernel required:
1. `@torch.no_grad()` on the decode step (its absence retained the full 36-layer
   autograd graph every step -> OOM at even modest batch).
2. **The real fix**: HF's `sdpa_attention_forward` only takes its `enable_gqa=True`
   fast path when `attention_mask is None`; `StaticCache` decode always builds an
   explicit mask (to exclude the unwritten cache tail), so every layer silently
   fell back to `repeat_kv` (materializing 8 KV-heads -> 32 Q-heads via an actual
   memory copy) — measured **73% of decode GPU time** via `torch.profiler`.
   Registered a custom `AttentionInterface` (`model.py: _higgs_gqa_sdpa_attention_forward`)
   that calls SDPA directly with `enable_gqa=True` + explicit mask under
   `sdpa_kernel(SDPBackend.CUDNN_ATTENTION)` (the only backend on this torch build
   that supports GQA-native + a mask together) — 16.7x per-layer speedup
   (3.28ms -> 0.196ms), mathematically identical output (verified: same 175-frame,
   6.72s output, same RTF path, as pre-fix). `torch.compile(mode="reduce-overhead")`
   on top of `StaticCache` adds a further ~2.2x (26.3ms eager -> 11.8ms compiled).
   See `bench/test_static_cache_compile.py`, `bench/test_gqa_sdpa.py`,
   `bench/profile_decode_step.py`, `bench/test_maxlen_scaling.py`.
**Lesson generalized**: whenever wiring a StaticCache/CUDA-graph decode path
   against any HF backbone, check `use_gqa_in_sdpa`-style gates — they're often
   written conservatively for the *eager/dynamic* case and silently regress once
   an explicit mask (StaticCache, packed batches, etc.) is introduced.

Remaining to close the ~10% gap to 15k and reach production: bucket/tune
`max_num_seqs` and `max_cache_len` together (Hindi ~720 frames + prompt ~30-50
tokens -> try 800/832/896 buckets), confirm the ~10% headroom isn't needed once
continuous batching (below) avoids running finished sequences to the max L, wire
this decode step into `HiggsEngine`/the batched runner for production, then
Phase 3 (vocoder off critical path) which is a separate, already-scoped risk.

Original detailed sub-tasks (still relevant for the full paged-KV rewrite):
- [ ] `engine/sequence.py`, `block_manager.py` (paged KV + prefix cache),
      `scheduler.py` (continuous batching + preemption; **no chunked prefill** —
      the multi-codebook SM has no rollback), `model_runner.py`, `llm_engine.py`.
      Port structure from nanovllm-voxcpm `engine/` (model-agnostic ~1:1).
- [ ] CUDA-graph the whole decode step (backbone + fused head + sampler) with
      shadow buffers; **size sampler pool == cuda_graph_max_bs == max_num_seqs**
      (the sglang-omni 64-vs-160 crash lesson). Params gathered on-GPU per row.
- [ ] Sampler: `topk_cap` (config) not full-vocab; skip top-p when disabled.
- **Accept:** decode gen throughput scales with batch (flat step-time), ≥15k
      frames/s at batch ~150; GPU >85%.

## Phase 3 — streaming vocoder off the critical path (core DONE, tuning open)
This is THE fix for the GIL/plumbing ceiling.

**DONE (2026-07-09):** `models/higgs/vocoder.py` `StreamingVocoder` — per-row
windowing state (ported/adapted from sglang-omni's validated plan/finalize
split); codec decode issued on a **dedicated `torch.cuda.Stream`** via an
explicit **launch/poll split** (`on_new_frames`/`flush` enqueue kernels +
record a `torch.cuda.Event`, WITHOUT calling `.cpu()` — `HiggsAudioCodec.decode`
does internally, which would re-block the single Python thread even on a
separate stream; `poll()` harvests only events that `query()==True` already,
non-blocking; `drain()` blocks once at the very end for whatever's left in
flight). Batches only EQUAL raw-window-length rows into one `decode_batch`
call (never batch desynced windows — see docs/DIAGNOSIS.md "known pitfalls").
Wired into `runner.generate_and_stream_batch`.

**Verified:**
- Correctness: streamed reconstruction (concatenated chunks) vs. full-batch
  `vocode()` on the same delayed codes — **0 sample length diff, correlation
  1.00000, 0.00101 max abs diff** (ConvTranspose boundary blending noise).
- Low TTFA: first chunk lands at **step 7** (right after the 8-frame
  `num_codebooks` delay window fills), confirmed streaming rather than
  buffer-then-vocode, at batch=32.
- Found+fixed a real per-step host-overhead bug while wiring this in:
  `[b for b in range(B) if bool(tensor[b])]` does B individual `.item()`-style
  D2H syncs/step (the exact anti-pattern diagnosed in sglang-omni) — fixed to
  one `.tolist()` per step.

**Open (measured, not yet closed):** attaching the vocoder still costs **2.7x**
decode wall-clock at batch=32 (5.8ms/step -> ~15.8ms/step), NOT from the
codec's own GPU time (dedicated stream, non-blocking launch) but from Python
dispatch overhead of **individual per-row `flush()` calls** as sequences
finish (EOC) at different steps -- each is an unbatched, uncompiled
`model.decode()` call. Next: (a) `torch.compile` the codec decode path, (b)
coalesce flushes across a small step window (e.g. batch all finishes within
N steps into one group) instead of firing one per row the instant it's ready,
(c) re-measure at the real target batch (160) where this per-row cost is a
smaller fraction of a much larger, richer batch.
- **Accept (partial):** correctness + low-TTFA + dedicated-stream design all
  verified; full **15 RPS / <200ms TTFT** accept criterion needs the above
  tuning plus Phase 4's continuous-batching server loop to actually measure.

## Phase 4 — server + parity + voice cloning (STARTED, MVP server done)
- [x] `server/app.py`: minimal `/v1/audio/speech` (raw pcm streaming), `/health`.
      Single background `BatchWorker` thread owns the GPU; HTTP threads only
      submit to an admission queue + block on their own output queue. Worker
      admits a whole batch at once (block for first request, drain queue + a
      30ms window up to `max_batch_size`), groups by prompt token length
      (required by `generate_and_stream_batch`), streams PCM via `on_chunk`.
      **NOT continuous batching** — a request arriving mid-batch waits for
      that batch to finish before joining the next one. Fine for fixed-
      concurrency benchmarks (requests arrive together); an open-loop RPS SLO
      needs the interleaved `engine/` scheduler (still not built).
- [x] Real bug found+fixed: `torch.compile(reduce-overhead)`/CUDA-graph-trees
      keeps THREAD-LOCAL state; warming up in the main thread then serving
      from `BatchWorker`'s own thread hit `AssertionError` on every request.
      Fixed: warmup moved inside `BatchWorker._run()` (same thread as
      serving), `create_app` blocks on a `threading.Event` until warmup
      completes. Compiled shapes are keyed by (batch_size, prompt_len +
      max_new_tokens) — warmup must match real traffic's shape exactly or the
      first request at each new shape eats a full compile pass.
- [x] **TTFT measured up to 128 concurrency** via `/home/ubuntu/Amartya/higgs/benchmark.py`
      (fixed-concurrency methodology, `--max-new-tokens 1024` tool default,
      `--num-requests` == concurrency at each level, 0 failures):
      c=1: 108ms p50 / c=8: 154ms / c=16: 216ms / c=32: 288ms / c=64: 731ms /
      c=128: 1606ms (p50 TTFB). Clean monotonic latency/throughput tradeoff.
      Under 200ms target at c=1,8; over it from c=16 up.
      **Caveat**: `--max-new-tokens 1024` oversizes the KV cache/attention
      window for this text (real EOC ~100-115 frames) — per the Phase 2
      lesson (attention cost scales with max_cache_len, not true length),
      these numbers are inflated; a `--max-new-tokens ~200` re-run should
      look meaningfully better at the same concurrency. Not yet done.
- [x] **True continuous batching built** (`nano_higgs/layers/paged_attention.py`,
      `model.py: forward_extend()`, `nano_higgs/engine/continuous_engine.py`).
      Root finding: HF's `StaticCache.update()` writes ALL batch rows at ONE
      shared position (verified by reading `StaticLayer.update` source) —
      dense HF backbones fundamentally can't let request A (step 50) and
      request B (step 0) share a decode call. Built on `flashinfer`'s paged
      "append-attention" (`BatchPrefillWithPagedKVCacheWrapper`), which
      natively unifies fresh-prefill and single-token-decode requests in one
      `plan()`+`run()` call — the sglang/vLLM "unified extend" pattern.
      `forward_extend` reuses HF's existing per-layer submodules (q_proj,
      k_norm, mlp, norms — zero reimplementation risk) and only replaces the
      attention core. `ContinuousEngine` reuses `HiggsBatchedSamplerState`/
      `batched_step_direct`/`StreamingVocoder` UNCHANGED via the same gather/
      scatter pattern the dense CUDA-graph path already used.
      Verified in stages (primitive → full model → real generation):
      flashinfer prefill/decode exact-matches dense SDPA (0.0 diff); full
      36-layer forward_extend vs dense path within bf16-noise range; two real
      bugs found+fixed via this staged verification (int32 vs int64 scatter
      dtype mismatch silently froze sampler state every tick; `list[-0:]` in
      Python equals the WHOLE list not an empty slice, so `alloc(0)` — the
      common case — was stealing+deleting the entire free-page pool); a real
      two-request test proved a request arriving 150ms into another's
      generation gets its OWN first chunk in 744ms (vs the other's 864ms from
      ITS OWN start) — i.e. genuinely not queued behind unrelated work.
      **Sustained-load result (c=32, 128 reqs, same scenario that exposed
      queueing)**: ttfb_p99 1504ms→**842ms (-44%)**, p50 unchanged (346ms),
      but throughput/e2e regressed (19.79→7.80 req/s) because `forward_extend`
      has no torch.compile/CUDA-graph yet (fully eager) — mirrors exactly
      where the dense path started (Phase 1, RTF~1.6) before Phase 2's
      compile work. Wired via `server/app.py: create_app_continuous()`
      (`HIGGS_CONTINUOUS_BATCHING=1`); dense `create_app()` kept for A/B.
- [ ] **Next**: apply the same torch.compile(reduce-overhead) treatment to
      `forward_extend` that Phase 2 applied to `decode_step_static` — should
      recover/beat dense throughput while KEEPING the no-queueing win.
- [ ] `llm.py`: `HiggsTTS.from_pretrained` → async server (1 proc/GPU pool for DP).
- [ ] Voice cloning: ref-audio → codec encode → delay-encode → overlay at `-100`
      placeholders in prefill (port the trimmed loaders from sglang-omni
      `higgs_tts.utils` / `request_builders.py`).
- [ ] `bench/openloop.py` run against this server (only fixed-concurrency
      tested so far).
- **Accept:** `bench/openloop.py --rps 15` (Hindi) meets SLO; VC quality parity.
  (partial: fixed-concurrency TTFT measured; open-loop RPS + VC not yet done)

## Phase 5 — custom CUDA kernels (optional, if P2/P3 fall short) (open-ended)
Use the `cuda-kernels` skill (kernel-builder/ABI3). Candidates, in ROI order —
but only after P2/P3 measurements say the step is still the bottleneck:
- [ ] Fused multi-codebook sample: temp + capped top-k (threshold, no full sort)
      + optional top-p + multinomial + delay/EOC SM over `[B,8,1026]` in one kernel.
- [ ] Fused decode-step embed overlay (gather 8 codebook embeds + sum + `where`
      vs text embed) from `_cg_active_last_codes`.
- [ ] Reverse-delay-pattern gather (replace the Python per-codebook loop).

## Known pitfalls (paid for already)
- Batching desynchronized vocoder streams HURTS (2× worse TTFT) — only batch
  equal-length windows, and never on the TTFA critical path.
- Raising max concurrency alone does nothing if the pool/graph buffers or the
  decode-step compute don't scale — size them together.
- KV pool is oversized for short TTS seqs at high `mem_fraction`; tune it so
  CUDA-graph capture for large batch fits (H100: `mem_fraction ~0.75` @ conc 160).
