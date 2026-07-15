# SPDX-License-Identifier: Apache-2.0
"""Least-outstanding-requests HTTP load balancer over a fixed set of
single-GPU nano-higgs worker replicas (see multi_gpu.py, which spawns the
workers this fronts).

Each replica is a full, unmodified `server.app` instance pinned to one GPU.
This process holds no GPU state itself -- it only proxies/streams bytes, so
picking a replica and forwarding is cheap enough to do per-request in a
single asyncio event loop.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from nano_higgs.server.metrics import (
    PrometheusMetricsMiddleware,
    build_metrics_response,
    build_server_metrics_registry,
)

logger = logging.getLogger(__name__)


class ReplicaPool:
    """Tracks in-flight request counts + liveness per replica.

    Routing picks the healthy replica with the fewest in-flight requests
    (better fit than round-robin for TTS: request durations vary a lot with
    text length/max_new_tokens). A background loop polls each replica's
    /health so a stuck or crashed worker drops out of rotation instead of
    eating requests until they individually time out.
    """

    def __init__(
        self,
        urls: list[str],
        *,
        health_interval_s: float = 5.0,
        health_timeout_s: float = 3.0,
    ) -> None:
        self.urls = urls
        self.health_interval_s = health_interval_s
        self.health_timeout_s = health_timeout_s
        self._inflight = {u: 0 for u in urls}
        self._healthy = {u: True for u in urls}
        self._lock = asyncio.Lock()
        self._rr_idx = 0

    def pick(self) -> str | None:
        # Round-robin the tie-break starting point: `min()` always returns
        # the first minimal element, so a naive `min(urls, key=inflight)`
        # would pin every idle-tie (the common case at low/bursty
        # concurrency, since all replicas are equally idle between bursts)
        # onto the same replica -- observed in practice as one GPU eating
        # ~2x the requests of another under the same "least loaded" policy.
        n = len(self.urls)
        rotated = [self.urls[(self._rr_idx + i) % n] for i in range(n)]
        self._rr_idx = (self._rr_idx + 1) % n
        candidates = [u for u in rotated if self._healthy[u]]
        if not candidates:
            return None
        return min(candidates, key=lambda u: self._inflight[u])

    async def inc(self, url: str) -> None:
        async with self._lock:
            self._inflight[url] += 1

    async def dec(self, url: str) -> None:
        async with self._lock:
            self._inflight[url] -= 1

    def snapshot(self) -> dict[str, dict[str, object]]:
        return {
            u: {"healthy": self._healthy[u], "inflight": self._inflight[u]}
            for u in self.urls
        }

    async def health_check_loop(self) -> None:
        async with httpx.AsyncClient(timeout=self.health_timeout_s) as client:
            while True:
                for u in self.urls:
                    try:
                        resp = await client.get(f"{u}/health")
                        was_healthy, self._healthy[u] = self._healthy[u], resp.status_code == 200
                    except httpx.HTTPError:
                        was_healthy, self._healthy[u] = self._healthy[u], False
                    if was_healthy != self._healthy[u]:
                        logger.warning("replica %s health changed: %s -> %s", u, was_healthy, self._healthy[u])
                await asyncio.sleep(self.health_interval_s)


def build_router_app(replica_urls: list[str], *, model_name: str = "nano-higgs") -> FastAPI:
    pool = ReplicaPool(replica_urls)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # ONE shared, connection-pooled client for the whole process lifetime.
        # The original code created a fresh `httpx.AsyncClient()` per request
        # -- no connection reuse across requests, so every single request
        # paid a full new TCP connection setup to the backend (even over
        # loopback) plus AsyncClient's own construction/teardown cost.
        # Measured impact: hitting all 3 replicas directly (bypassing this
        # router) sustained ~30 RPS aggregate at <200ms avg TTFT; through
        # this router, only ~21-23 RPS -- this per-request client was why.
        # `max_connections=None` (unbounded) is safe here: we only ever proxy
        # to a small, fixed set of trusted internal replicas, not arbitrary
        # external hosts.
        limits = httpx.Limits(max_connections=None, max_keepalive_connections=512)
        async with httpx.AsyncClient(timeout=None, limits=limits) as client:
            app.state.client = client
            task = asyncio.create_task(pool.health_check_loop())
            try:
                yield
            finally:
                task.cancel()

    app = FastAPI(lifespan=lifespan)

    # Router-level metrics: same PrometheusMetricsMiddleware/registry as the
    # per-worker instances in server/app.py, but its OWN registry -- this
    # tracks requests as seen at the public-facing port (8000), i.e. true
    # end-to-end client-observed behavior across all replicas, not any one
    # GPU's internal view.
    app.state.server_metrics = build_server_metrics_registry(
        health_provider=lambda: pool.snapshot(),
        model_name_provider=lambda: model_name,
    )
    app.state.server_metrics.bind_app(app)
    app.add_middleware(PrometheusMetricsMiddleware, metrics=app.state.server_metrics)

    @app.get("/health")
    async def health():
        snap = pool.snapshot()
        any_healthy = any(v["healthy"] for v in snap.values())
        return JSONResponse(
            {"status": "healthy" if any_healthy else "unhealthy", "replicas": snap},
            status_code=200 if any_healthy else 503,
        )

    @app.get("/metrics")
    async def metrics():
        return build_metrics_response(app.state.server_metrics.registry)

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "owned_by": "nano-higgs"}],
        }

    @app.post("/v1/audio/speech")
    async def speech(request: Request):
        body = await request.body()
        replica = pool.pick()
        if replica is None:
            return JSONResponse({"error": "no healthy GPU replica available"}, status_code=503)

        client: httpx.AsyncClient = request.app.state.client
        await pool.inc(replica)

        async def gen():
            try:
                async with client.stream(
                    "POST",
                    f"{replica}/v1/audio/speech",
                    content=body,
                    headers={"content-type": "application/json"},
                ) as resp:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
            finally:
                await pool.dec(replica)

        return StreamingResponse(gen(), media_type="application/octet-stream")

    return app
