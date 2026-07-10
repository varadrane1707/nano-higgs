# Higgs TTS throughput diagnosis (why nano-higgs)

All measured on a single **H100 80GB**, Higgs Audio v3 TTS via sglang-omni,
open-loop Poisson arrivals (`bench/openloop.py`) — the real "N conc @ R RPS" SLO
shape, not a fixed thread pool.

## Target
<200ms TTFT p50 at **15 RPS**, 100–150-char input. Workload: **mostly Hindi**
(~9–10s audio ≈ 720 codec frames/req). 15 RPS is the hard SLO (concurrency
follows from Little's law → ~135 in flight).

## Headline numbers
| Config (15 RPS Hindi) | achieved RPS | TTFT p50 | GPU util |
|---|---|---|---|
| sglang-omni baseline (conc 64) | 10.6 | 15.5s | ~30% |
| + concurrency 64→160 | 10.2 | 13.8s | ~30% |
| + remove per-step D2H sampling syncs | 10.1 | 15.4s | ~50% |
| + topk cap 64 + skip top-p sort | 10.2 | 15.1s | ~44% |

Sustained ceiling **~10 RPS / ~5,000 frames/s** regardless of the above. At
15 RPS offered, backlog diverges (150–440 in flight) and TTFT blows up. Single-
request TTFT is fine (~105ms warm) — this is purely a capacity wall.

## Root cause: architectural, not GPU-bound
- **GPU only 30–50%** under load; decode step time **grows ~linearly with batch**
  (1.4ms @ bs1 → 25ms @ bs124) instead of staying flat — so the per-step cost is
  per-request work, and batching can't amortize it.
- **py-spy (worker process):** `scheduler-tts_engine` (~11s) + `scheduler-vocoder`
  (~9s) threads consume ~the entire 22s window → the worker is **GIL-bound in one
  process**. Top self-time: vocoder codec ConvTranspose (`modeling_dac.forward`,
  ~6s, single-threaded) + AR per-frame collect loop (`_decode_collect_host`, ~4s).
- **Per-frame plumbing:** the AR loop emits one code-frame message per request per
  step to the vocoder stage — O(batch×steps) ≈ 9k msgs/s at bs124 — GIL-bound and
  IPC-serialized; backpressure throttles decode.

## What was ruled out (each moved throughput ~0%)
1. Concurrency cap (64→160) — also exposed & fixed a real bug: sampler pool /
   CUDA-graph buffers were hardcoded to 64 and crashed above it.
2. Per-step D2H sampling-param syncs — cached per-row on GPU instead (kept).
3. Full-vocab `topk(1026)` + top-p sort every step — capped/skipped (kept).
The sampler barely registered in the final profile — confirming compute isn't the
wall.

## Implication
Serving-layer tuning cannot reach the SLO; the fix is a single-process tight
decode→vocode loop with in-process frame handoff, a dedicated GIL-releasing
vocoder stream, and GPU-saturating continuous batching — i.e. **nano-higgs**.
Need to lift ~5k → ≥15k frames/s (run below saturation for <200ms TTFT).

## Reproduce
```
# server (sglang-omni, with the safe fixes landed there):
HIGGS_MAX_CONCURRENCY=160 HIGGS_MEM_FRACTION=0.78 HIGGS_TOPK_CAP=64 \
  HIGGS_ENABLE_TOP_P=0 sgl-omni serve --model-path <snapshot> --port 8000
# load:
python bench/openloop.py --rps 15 --duration 40 --input "<~120-char Hindi>"
```
