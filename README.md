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
  server/
    app.py                   # OpenAI /v1/audio/speech (SSE, pcm)               [TODO]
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
```

Model weights are **not** baked into the image -- mount an HF cache (weights
download on first start) or point `HIGGS_MODEL_PATH` at a local snapshot dir
mounted into the container.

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
