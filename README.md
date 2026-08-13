# nano-higgs

A lightweight, single-process, GPU-saturating inference engine for **Higgs Audio v3 TTS**
(Qwen3-4B backbone + 8-codebook discrete audio codec + delay pattern + vocoder),
in the spirit of [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) /
[nanovllm-voxcpm](https://github.com/a710128/nanovllm-voxcpm).

## Why this exists

Higgs served through **sglang-omni** tops out at **~10 RPS** on an H100 while the
GPU sits at **30–50%** — it cannot meet the target of **15 RPS of Hindi
(≈9s / ≈720-frame audio) at <200ms TTFT**. Extensive profiling (see
`docs/DIAGNOSIS.md`) proved the ceiling is **architectural, not GPU-bound**:

- The 4-stage pipeline runs `tts_engine` (AR decode) and `vocoder` (codec
  ConvTranspose) as **threads in one OS process**, contending for a single
  **GIL**. A py-spy profile shows the two threads consuming ~all wall-clock.
- The AR loop emits **one code-frame message per request per step** to the
  vocoder — O(batch × steps) ≈ 9k msgs/s at batch 124 — a per-frame plumbing
  cost that throttles decode to ~4–5k frames/s.
- Three GPU-side interventions (raising concurrency 64→160, removing per-step
  D2H sampling-param syncs, and capping the full-vocab top-k sort) **each moved
  throughput by ~0%** — confirming the wall is the plumbing/GIL, not compute.

nano-higgs removes those structural limits by design:

- **One tight decode→vocode loop** in a single process; the codec runs on a
  **dedicated CUDA stream with released-GIL torch ops**, batched across streams,
  so it never blocks the AR step.
- **No per-frame IPC** — frames stay in-process; audio chunks are the only thing
  handed to the HTTP layer.
- **Static, GPU-resident sampling** (per-row params gathered on-GPU; a capped
  top-k that avoids the full-vocab sort) inside a captured CUDA graph.
- **Continuous batching + paged KV** sized so 150+ short TTS sequences run
  concurrently on one H100 (a ~780-token sequence is only ~0.23 GB of KV).

## Layout

```
nano_higgs/
  config.py                  # runtime + model config (DONE)
  llm.py                     # HiggsTTS.from_pretrained -> server pool          [TODO]
  engine/
    sequence.py              # per-request state (int|bytes token stream)       [TODO]
    block_manager.py         # paged KV pool + prefix cache                     [TODO]
    scheduler.py             # continuous batching + preemption (no chunked pf) [TODO]
    model_runner.py          # KV alloc, context, CUDA-graph capture, H2D/D2H   [TODO]
    llm_engine.py            # schedule -> preprocess -> run -> postprocess loop [TODO]
  layers/
    attention.py             # flash-attn varlen (prefill) + kvcache (decode)   [TODO]
    linear.py, layernorm.py, activation.py, rotary.py                           [TODO]
  models/higgs/
    fused_codebook.py        # HiggsFusedMultiText{Embedding,Head}   (PORTED)
    sampler.py               # delay/EOC batched state machine       (PORTED)
    delay_pattern.py         # apply/reverse delay, RoPE trunc, codec cache (PORTED)
    audio_codec.py           # 24kHz codec encode/decode             (PORTED)
    text_tokenizer.py        # text tokenizer                        (PORTED)
    hf_config.py             # HiggsMultimodalQwen3 config           (PORTED)
    _vendored/               # higgs-audio-v2 codec tokenizer        (PORTED)
    model.py                 # Qwen3 backbone + fused embed/head forward        [TODO]
    runner.py                # decode-step embed overlay, sample, delay SM      [TODO]
    engine.py                # add_request / preprocess / postprocess           [TODO]
    vocoder.py               # streaming codec on a dedicated stream            [TODO]
  voices.py                  # .safetensors voice profiles (save/load/cache)    (DONE)
  server/
    app.py                   # OpenAI /v1/audio/speech (SSE, pcm)               [TODO]
    voice_routes.py          # /v1/audio/voices register/list/get/delete        (DONE)
bench/
    openloop.py              # Poisson-arrival RPS/TTFT bench (copy from ../scratch_prof)
```

**PORTED** = lifted from the existing sglang-omni Higgs integration and reused
almost verbatim (only import paths changed). **TODO** = to build; see
`IMPLEMENTATION_PLAN.md`.

## Target / acceptance

Sustain **15 RPS** of 100–150-char Hindi (≈9s audio) at **<200ms TTFT p50** on a
single H100, i.e. lift the frame-throughput ceiling from ~5k to ≥15k frames/s
(run below saturation). Validate with `bench/openloop.py --rps 15`.

## Docker

```
docker build -t nano-higgs:latest .

# dense (whole-batch) server
docker run --gpus all -p 8000:8000 \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  nano-higgs:latest

# true continuous batching + CUDA-graph decode
docker run --gpus all -p 8000:8000 \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  -e HIGGS_CONTINUOUS_BATCHING=1 \
  nano-higgs:latest

# data-parallel: one full model replica per GPU, load-balanced (3 GPUs here)
docker run --gpus all -p 8000:8000 \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  -e HIGGS_NUM_GPUS=3 \
  -e HIGGS_CONTINUOUS_BATCHING=1 \
  nano-higgs:latest
```

### Multi-GPU (data-parallel replicas + load balancing)

`HIGGS_NUM_GPUS=N` (see `nano_higgs/server/multi_gpu.py`) spawns N independent
single-GPU worker processes -- each an unmodified `server.app` instance pinned
to one GPU via `CUDA_VISIBLE_DEVICES`, on its own internal port -- and fronts
them with a least-outstanding-requests load balancer
(`nano_higgs/server/router.py`) on the port you actually expose (8000 above).
Each replica holds a full copy of the model; requests are routed to whichever
replica currently has the fewest in-flight requests, and a replica that stops
responding to `/health` is dropped from rotation automatically. This is data
parallelism (3x throughput), not tensor parallelism (splitting one model
across GPUs) -- the right tradeoff here since Higgs's 4B backbone already
fits on a single GPU and the bottleneck this project targets is request
throughput/TTFT, not single-request compute (see "Why this exists" above).

Relevant env vars:
- `HIGGS_NUM_GPUS` (default `1`): number of replicas/GPUs. `1` is a no-op --
  behaves exactly like the single-GPU server.
- `HIGGS_GPU_IDS` (default `0,1,...,HIGGS_NUM_GPUS-1`): comma-separated GPU
  indices, one per replica, e.g. `HIGGS_GPU_IDS=0,1,2`.
- `HIGGS_WORKER_BASE_PORT` (default `8100`): first internal port; replica *i*
  listens on `base_port + i`. Internal only -- not exposed outside the
  container, only the router's port (`HIGGS_PORT`/`-p`) needs publishing.
- `HIGGS_WORKER_READY_TIMEOUT_S` (default `1800`): how long to wait for every
  replica's model load + CUDA-graph warmup before failing startup.

`--gpus all` (or an explicit `--gpus '"device=0,1,2"'`) must expose all N
physical GPUs to the container, or replicas past GPU 0 will fail to start.

Model weights are **not** baked into the image -- mount an HF cache (weights
download on first start) or point `HIGGS_MODEL_PATH` at a local snapshot dir
mounted into the container.

### Voices (persistent voice cloning)

Register a reference clip once; reference it by name afterwards. Profiles are
persisted as `.safetensors` under `SPEAKER_SAMPLES_DIR` (see
`nano_higgs/voices.py`, `nano_higgs/server/voice_routes.py`).

```
curl -X POST http://localhost:8000/v1/audio/voices \
  -F "name=amartya_voice" \
  -F "consent=voice-owner-consent" \
  -F "ref_text=The exact transcript spoken in the reference recording." \
  -F "speaker_description=Natural male Indian voice" \
  -F "audio_sample=@reference.wav;type=audio/wav"

curl -X POST http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"...","voice":"amartya_voice","response_format":"pcm"}' --output out.pcm

curl http://localhost:8000/v1/audio/voices              # list
curl http://localhost:8000/v1/audio/voices/amartya_voice # inspect metadata
curl -X DELETE http://localhost:8000/v1/audio/voices/amartya_voice
```

Each profile stores the delay-encoded codec codes **and** the 24 kHz reference
waveform:

```
ref_codes_delayed : [T, num_codebooks] int32
waveform          : [L] float32, 24 kHz mono
metadata          : ref_text, consent, duration_s, num_ref_tokens,
                    codec_fingerprint, speaker_description, created_at, ...
```

Persisting the *derived codes* -- not just the sample -- is deliberate: nothing
model-specific is recomputed at serve time, so there is no "first request after
a restart is slow" cliff and no warmup request to remember (measured: first
cloned request after a fresh restart 0.917s vs 0.934s for the third). The
waveform is kept so that if `codec_fingerprint` stops matching (checkpoint or
codebook count changed) the codes can be re-derived instead of silently
conditioning on codes that mean something else.

Constraints: 1-30s reference, ≤10 MiB, WAV/FLAC/OGG/MP3 natively and anything
else via the image's `ffmpeg`. Names are whitelisted (`^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$`)
because a voice name becomes a filename. `SPEAKER_MAX_UPLOADED` (default 1000)
caps the store.

Multi-replica: registration is handled by whichever replica the router picks;
that replica runs the codec encoder and writes the profile to the shared
directory, and siblings pick it up lazily on first use (`VoiceRegistry`
revalidates on file existence + mtime). No broadcast, so re-registering and
deleting propagate, and a replica that was down converges for free.

⚠️ **Throughput cost.** The reference occupies `num_ref_tokens` prompt
positions, so a cloned request prefills more than a zero-shot one. Measured on
4 x H100 (FP8, 100-char sentence, 3.4s / 92-token reference), TTFT p95:

| RPS | zero-shot | cloned |
|-----|-----------|--------|
| 24  | 147ms     | 188ms  |
| 36  | 179ms     | 250ms  |
| 48  | 215ms     | 376ms  |

Cloned voices hold p95 <200ms only to ~24 RPS, roughly half the zero-shot
capacity, and longer references cost more. Cloning is only wired into the
continuous-batching engine; the dense path (`HIGGS_CONTINUOUS_BATCHING=0`)
returns 501 for a non-default `voice` rather than synthesising in the wrong one.

**RTX PRO 6000 (Blackwell, sm_120) caveat**: this image was built and every
number in this repo's benchmarks was measured on an **H100 (sm_90)** -- the
pinned torch/flashinfer versions both ship Blackwell support, and the base
image is a CUDA 13.0 *devel* image specifically so flashinfer can JIT-compile
any kernel not covered by its shipped sm_120 AOT cubins, but the combination
has not actually been run on sm_120 hardware in this project. Before trusting
it in production on an RTX PRO 6000, run inside the container first:

```
docker run --gpus all -it --entrypoint bash nano-higgs:latest
python3 bench/test_gqa_sdpa.py --model $HIGGS_MODEL_PATH   # GQA-SDPA attention path
python3 bench/smoke_zero_shot.py --model $HIGGS_MODEL_PATH  # end-to-end generation
python3 bench/test_decode_cuda_graph.py --model $HIGGS_MODEL_PATH --batch 32  # CUDA-graph decode correctness
```

A Blackwell-specific failure would most likely show up as a flashinfer
JIT-compile error on first request (missing/broken sm_120 kernel) or as a
`test_decode_cuda_graph.py` argmax-mismatch regression (a repeat of the
tensor-core-decode-kernel divergence found and worked around earlier in this
project, possibly resurfacing differently on new hardware) -- not a silent
accuracy drop, so these three scripts should catch it before it reaches
production traffic.
