# SPDX-License-Identifier: Apache-2.0
"""Minimal streaming TTS server (Phase 4, MVP).

Design (deliberately simple, to get real TTFT numbers before investing in a
full continuous-batching scheduler):

- ONE background worker thread owns the GPU / HiggsRunner. HTTP request
  threads never touch CUDA directly -- they submit (text, params) to an
  admission queue and block reading their own per-request output queue.
- The worker admits a whole BATCH at once: it blocks for the first request,
  then drains whatever else is already queued (plus a short window to catch
  near-simultaneous arrivals from a concurrency benchmark) up to
  `max_batch_size`, groups by prompt length (equal-length is a hard
  requirement of `generate_and_stream_batch`), and runs one
  `generate_and_stream_batch` call per group with an `on_chunk` callback that
  pushes PCM bytes onto each request's own queue as soon as they're produced.
- This is NOT continuous batching: a request arriving while a batch is
  already decoding waits for that batch to finish before joining the next
  one. Fine for a fixed-concurrency benchmark (all requests arrive together,
  well under `max_batch_size`); a real open-loop-RPS SLO needs the
  interleaved continuous-batching engine sketched in engine/ (not yet built).

Payload mirrors the existing benchmark_lib.py client contract (input, stream,
response_format=pcm, temperature, top_k, top_p, seed, max_new_tokens) so
bench/openloop.py and a fixed-concurrency client both work unmodified against
this server, just pointed at a different URL.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from nano_higgs import voices
from nano_higgs.config import HiggsConfig
from nano_higgs.engine.continuous_engine import AdmissionRequest, ContinuousEngine, QueueFullError
from nano_higgs.models.higgs.runner import HiggsRunner
from nano_higgs.server.voice_routes import add_voice_routes, resolve_voice
from nano_higgs.server.metrics import (
    PrometheusMetricsMiddleware,
    build_metrics_response,
    build_server_metrics_registry,
)

logger = logging.getLogger(__name__)

_DONE = object()  # sentinel


@dataclass
class _PendingRequest:
    request_id: str
    text: str
    params: dict[str, Any]
    output_queue: "queue.Queue[bytes | object]"
    submit_time: float = field(default_factory=time.perf_counter)


class SpeechRequest(BaseModel):
    # Standard OpenAI /v1/audio/speech fields (client libraries -- e.g.
    # LiveKit's `openai.TTS` plugin against a self-hosted/OpenAI-compatible
    # endpoint -- always send `model`/`voice`). `model` is accepted but unused:
    # one model per deployment. `voice` IS used -- it names a profile registered
    # via POST /v1/audio/voices. "default"/"none"/"" mean zero-shot, which keeps
    # the pre-voice request shape working unchanged (LiveKit sends "alloy" style
    # names, so an unknown voice is a 404 rather than a silent fallback).
    model: str | None = None
    voice: str = "default"
    # Optional per-request override of the profile's stored transcript. Normally
    # unnecessary -- the registered `ref_text` is used automatically.
    ref_text: str | None = None
    input: str
    response_format: str = "pcm"
    speed: float = 1.0  # accepted for schema compatibility; not applied

    stream: bool = True
    max_new_tokens: int = 800
    temperature: float = 0.8
    top_k: int | None = 50
    top_p: float | None = None
    seed: int | None = 12345


class BatchWorker:
    def __init__(
        self,
        runner: HiggsRunner,
        *,
        max_batch_size: int = 128,
        max_queue_depth: int | None = None,
        admission_window_s: float = 0.03,
        warm_sizes: list[int] | None = None,
        warm_text: str = "",
        warm_max_new_tokens: int = 200,
    ) -> None:
        self.runner = runner
        self.max_batch_size = max_batch_size
        # Requests waiting to join a batch, on top of whatever's already
        # decoding. Defaults to one full batch's worth of queueing before new
        # requests are shed with a 429 instead of piling up indefinitely.
        self.max_queue_depth = max_queue_depth if max_queue_depth is not None else max_batch_size
        self.admission_window_s = admission_window_s
        self.warm_sizes = warm_sizes or []
        self.warm_text = warm_text
        self.warm_max_new_tokens = warm_max_new_tokens
        self.admission_queue: "queue.Queue[_PendingRequest]" = queue.Queue(maxsize=self.max_queue_depth)
        self.ready_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, req: _PendingRequest) -> None:
        try:
            self.admission_queue.put_nowait(req)
        except queue.Full as e:
            raise QueueFullError(
                f"admission queue is at capacity ({self.max_queue_depth}); retry after backoff"
            ) from e

    def _drain_batch(self) -> list[_PendingRequest]:
        first = self.admission_queue.get()  # blocks for the first request
        batch = [first]
        deadline = time.monotonic() + self.admission_window_s
        while len(batch) < self.max_batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                batch.append(self.admission_queue.get(timeout=remaining))
            except queue.Empty:
                break
        return batch

    def _warmup(self) -> None:
        # torch.compile's reduce-overhead (CUDA-graph-trees) mode keeps
        # THREAD-LOCAL state -- a graph compiled/warmed in one thread cannot
        # be replayed from another (`torch._C._is_key_in_tls` assertion).
        # This worker is its own thread, so warmup MUST happen here, not in
        # the main thread that constructs the app.
        for size in self.warm_sizes:
            logger.info("warming compiled decode step for batch_size=%d", size)
            self.runner.generate_delayed_batch_fast(
                [self.warm_text] * size, max_new_tokens=self.warm_max_new_tokens, seed=0
            )

    def _run(self) -> None:
        self._warmup()
        self.ready_event.set()
        while True:
            try:
                batch = self._drain_batch()
                self._process_batch(batch)
            except Exception:
                logger.exception("BatchWorker: batch processing failed")

    def _process_batch(self, batch: list[_PendingRequest]) -> None:
        # generate_and_stream_batch requires equal-length prompts; group by
        # tokenized length so mixed-length admission still works correctly
        # (the concurrency benchmark uses one fixed text, so this collapses
        # to a single group in practice).
        groups: dict[int, list[_PendingRequest]] = {}
        for req in batch:
            n_tok = len(self.runner.tok.build_prompt(req.text))
            groups.setdefault(n_tok, []).append(req)

        for group in groups.values():
            texts = [r.text for r in group]
            p = group[0].params  # sampling params taken from the first request in the group

            def on_chunk(row: int, wav: torch.Tensor, is_final: bool, _group=group) -> None:
                pcm = (wav.clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
                _group[row].output_queue.put(pcm)
                if is_final:
                    _group[row].output_queue.put(_DONE)

            try:
                self.runner.generate_and_stream_batch(
                    texts,
                    max_new_tokens=p.get("max_new_tokens", 800),
                    temperature=p.get("temperature", 0.8),
                    top_k=p.get("top_k", 50),
                    top_p=p.get("top_p"),
                    seed=p.get("seed", 12345),
                    on_chunk=on_chunk,
                )
            except Exception:
                logger.exception("generate_and_stream_batch failed for a batch of %d", len(group))
                for r in group:
                    r.output_queue.put(_DONE)


def create_app(
    cfg: HiggsConfig | None = None, *, max_batch_size: int = 128, max_queue_depth: int | None = None,
) -> FastAPI:
    cfg = cfg or HiggsConfig()
    runner = HiggsRunner(cfg)
    # torch.compile caches per (batch_size, max_cache_len) shape, and
    # max_cache_len is derived from (prompt_len + max_new_tokens); pre-warm
    # with the SAME text/max_new_tokens the benchmark will use so the FIRST
    # request at each concurrency level doesn't pay a one-time compile
    # latency that would otherwise pollute that level's TTFT numbers. This
    # MUST run inside BatchWorker's own thread (see BatchWorker._warmup).
    warm_text = os.environ.get(
        "HIGGS_WARM_TEXT",
        "Thank you for calling our support line today, how can I help you "
        "with your account?",
    )
    warm_max_new_tokens = int(os.environ.get("HIGGS_WARM_MAX_NEW_TOKENS", "200"))
    warm_sizes = sorted({s for s in (1, 8, 16, 32, 64, 128) if s <= max_batch_size})

    worker = BatchWorker(
        runner, max_batch_size=max_batch_size, max_queue_depth=max_queue_depth,
        warm_sizes=warm_sizes, warm_text=warm_text, warm_max_new_tokens=warm_max_new_tokens,
    )
    logger.info("waiting for BatchWorker warmup (sizes=%s)...", warm_sizes)
    worker.ready_event.wait()
    logger.info("BatchWorker warmup complete, serving traffic")
    app = FastAPI()

    app.state.server_metrics = build_server_metrics_registry(
        health_provider=lambda: {"status": "healthy"},
        model_name_provider=lambda: cfg.model_path,
    )
    app.state.server_metrics.bind_app(app)
    app.add_middleware(PrometheusMetricsMiddleware, metrics=app.state.server_metrics)

    @app.get("/health")
    def health():
        return {"status": "healthy"}

    @app.get("/metrics")
    def metrics():
        return build_metrics_response(app.state.server_metrics.registry)

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [{"id": cfg.model_path, "object": "model", "owned_by": "nano-higgs"}],
        }

    # Registration only needs the codec, so it works here too -- but this dense
    # path synthesises via `generate_delayed_batch`, which has no reference
    # conditioning. Voices can be managed, not used.
    app.state.voice_registry = voices.VoiceRegistry()
    add_voice_routes(app, runner, app.state.voice_registry, cloning_supported=False)

    @app.post("/v1/audio/speech")
    def speech(req: SpeechRequest):
        if req.voice and req.voice not in ("default", "none"):
            # Refuse rather than silently synthesise in the wrong voice.
            raise HTTPException(
                status_code=501,
                detail=(
                    f"voice {req.voice!r} cannot be used on the dense batching path; "
                    "start the server with HIGGS_CONTINUOUS_BATCHING=1 for voice cloning"
                ),
            )
        out_q: "queue.Queue[bytes | object]" = queue.Queue()
        pending = _PendingRequest(
            request_id=os.urandom(8).hex(),
            text=req.input,
            params=req.model_dump(),
            output_queue=out_q,
        )
        try:
            worker.submit(pending)
        except QueueFullError as e:
            raise HTTPException(status_code=429, detail=str(e), headers={"Retry-After": "1"}) from e

        def stream():
            while True:
                item = out_q.get()
                if item is _DONE:
                    break
                yield item

        return StreamingResponse(stream(), media_type="application/octet-stream")

    return app


def create_app_continuous(
    cfg: HiggsConfig | None = None, *, max_num_seqs: int = 64, max_queue_depth: int | None = None,
) -> FastAPI:
    """True continuous batching, via `engine.ContinuousEngine`: new requests
    slot into an already-running batch instead of waiting for it to finish
    (see engine/continuous_engine.py + bench/test_continuous_engine.py, which
    verified this end-to-end -- correctness AND that a second request's own
    TTFA isn't inflated by an unrelated in-flight request's generation time).

    NOTE: `forward_extend` is still eager (no torch.compile yet) -- absolute
    per-request latency is currently higher than the compiled dense path in
    create_app(); what this buys is eliminating admission queueing under
    sustained multi-wave load, a different (and for many workloads more
    important) axis than single-request TTFA.
    """
    cfg = cfg or HiggsConfig()
    runner = HiggsRunner(cfg)
    engine = ContinuousEngine(runner, max_num_seqs=max_num_seqs, max_queue_depth=max_queue_depth)
    engine.ready_event.wait()
    app = FastAPI()

    app.state.server_metrics = build_server_metrics_registry(
        health_provider=lambda: {"status": "healthy"},
        model_name_provider=lambda: cfg.model_path,
    )
    app.state.server_metrics.bind_app(app)
    app.add_middleware(PrometheusMetricsMiddleware, metrics=app.state.server_metrics)

    @app.get("/health")
    def health():
        return {"status": "healthy"}

    @app.get("/metrics")
    def metrics():
        return build_metrics_response(app.state.server_metrics.registry)

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [{"id": cfg.model_path, "object": "model", "owned_by": "nano-higgs"}],
        }

    app.state.voice_registry = voices.VoiceRegistry()
    add_voice_routes(app, runner, app.state.voice_registry, cloning_supported=True)

    @app.post("/v1/audio/speech")
    def speech(req: SpeechRequest):
        # Voice lookup is a dict hit (or one mmap'd safetensors read on a cold
        # replica) -- no audio decode, no codec pass. See voice_routes.
        try:
            prof = resolve_voice(runner, app.state.voice_registry, req.voice)
        except voices.VoiceError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

        out_q: "queue.Queue[bytes | object]" = queue.Queue()

        def on_chunk(wav: torch.Tensor, is_final: bool) -> None:
            pcm = (wav.clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
            out_q.put(pcm)
            if is_final:
                out_q.put(_DONE)

        try:
            engine.submit(AdmissionRequest(
                request_id=os.urandom(8).hex(), text=req.input,
                max_new_tokens=req.max_new_tokens, temperature=req.temperature,
                top_k=req.top_k, top_p=req.top_p, seed=req.seed, on_chunk=on_chunk,
                ref_codes_delayed=None if prof is None else prof.ref_codes_delayed,
                ref_text=None if prof is None else (req.ref_text or prof.ref_text or None),
            ))
        except QueueFullError as e:
            raise HTTPException(status_code=429, detail=str(e), headers={"Retry-After": "1"}) from e

        def stream():
            while True:
                item = out_q.get()
                if item is _DONE:
                    break
                yield item

        return StreamingResponse(stream(), media_type="application/octet-stream")

    return app


def main() -> None:
    cfg = HiggsConfig()
    raw_queue_depth = os.environ.get("HIGGS_MAX_QUEUE_DEPTH")
    max_queue_depth = int(raw_queue_depth) if raw_queue_depth else None
    if os.environ.get("HIGGS_CONTINUOUS_BATCHING", "0") == "1":
        max_num_seqs = int(os.environ.get("HIGGS_MAX_NUM_SEQS", "64"))
        app = create_app_continuous(cfg, max_num_seqs=max_num_seqs, max_queue_depth=max_queue_depth)
    else:
        app = create_app(cfg, max_queue_depth=max_queue_depth)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
