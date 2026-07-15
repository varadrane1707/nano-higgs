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
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from nano_higgs.config import HiggsConfig
from nano_higgs.engine.continuous_engine import AdmissionRequest, ContinuousEngine
from nano_higgs.models.higgs.runner import HiggsRunner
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
    # endpoint -- always send `model`/`voice`; both accepted here for
    # request-shape compatibility. This server has exactly one model per
    # deployment and no voice selection, so both are accepted but unused.
    model: str | None = None
    voice: str = "default"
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
        admission_window_s: float = 0.03,
        warm_sizes: list[int] | None = None,
        warm_text: str = "",
        warm_max_new_tokens: int = 200,
    ) -> None:
        self.runner = runner
        self.max_batch_size = max_batch_size
        self.admission_window_s = admission_window_s
        self.warm_sizes = warm_sizes or []
        self.warm_text = warm_text
        self.warm_max_new_tokens = warm_max_new_tokens
        self.admission_queue: "queue.Queue[_PendingRequest]" = queue.Queue()
        self.ready_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, req: _PendingRequest) -> None:
        self.admission_queue.put(req)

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


def create_app(cfg: HiggsConfig | None = None, *, max_batch_size: int = 128) -> FastAPI:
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
        runner, max_batch_size=max_batch_size,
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

    @app.post("/v1/audio/speech")
    def speech(req: SpeechRequest):
        out_q: "queue.Queue[bytes | object]" = queue.Queue()
        pending = _PendingRequest(
            request_id=os.urandom(8).hex(),
            text=req.input,
            params=req.model_dump(),
            output_queue=out_q,
        )
        worker.submit(pending)

        def stream():
            while True:
                item = out_q.get()
                if item is _DONE:
                    break
                yield item

        return StreamingResponse(stream(), media_type="application/octet-stream")

    return app


def create_app_continuous(cfg: HiggsConfig | None = None, *, max_num_seqs: int = 64) -> FastAPI:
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
    engine = ContinuousEngine(runner, max_num_seqs=max_num_seqs)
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

    @app.post("/v1/audio/speech")
    def speech(req: SpeechRequest):
        out_q: "queue.Queue[bytes | object]" = queue.Queue()

        def on_chunk(wav: torch.Tensor, is_final: bool) -> None:
            pcm = (wav.clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
            out_q.put(pcm)
            if is_final:
                out_q.put(_DONE)

        engine.submit(AdmissionRequest(
            request_id=os.urandom(8).hex(), text=req.input,
            max_new_tokens=req.max_new_tokens, temperature=req.temperature,
            top_k=req.top_k, top_p=req.top_p, seed=req.seed, on_chunk=on_chunk,
        ))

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
    if os.environ.get("HIGGS_CONTINUOUS_BATCHING", "0") == "1":
        max_num_seqs = int(os.environ.get("HIGGS_MAX_NUM_SEQS", "64"))
        app = create_app_continuous(cfg, max_num_seqs=max_num_seqs)
    else:
        app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
