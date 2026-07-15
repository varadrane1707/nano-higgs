# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU supervisor: data-parallel replicas + load balancing.

Spawns one single-GPU nano-higgs worker (an unmodified `server.app` process,
same as the existing single-GPU deployment) per GPU, each pinned via
CUDA_VISIBLE_DEVICES to its own device and its own private port, then fronts
them with the least-outstanding-requests router in `router.py`. This is data
parallelism, not tensor parallelism: each replica holds a full copy of the
model and serves independent requests, which is the right fit here because
the model already fits comfortably on one GPU and the serving bottleneck
this project targets (see README) is request throughput/TTFT, not
single-request compute.

HIGGS_NUM_GPUS<=1 (the default) skips all of this and runs `server.app`
directly in this process, so existing single-GPU deployments are unaffected.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time

import httpx
import uvicorn

from nano_higgs.config import HiggsConfig
from nano_higgs.server.router import build_router_app

logger = logging.getLogger(__name__)


def _gpu_ids(num_gpus: int) -> list[str]:
    raw = os.environ.get("HIGGS_GPU_IDS", "")
    ids = [s.strip() for s in raw.split(",") if s.strip()] if raw else [str(i) for i in range(num_gpus)]
    if len(ids) != num_gpus:
        raise ValueError(
            f"HIGGS_NUM_GPUS={num_gpus} but HIGGS_GPU_IDS={raw!r} resolves to "
            f"{len(ids)} device(s); they must match."
        )
    return ids


def _spawn_workers(gpu_ids: list[str], base_port: int) -> tuple[list[subprocess.Popen], list[str]]:
    procs: list[subprocess.Popen] = []
    urls: list[str] = []
    for i, gpu_id in enumerate(gpu_ids):
        port = base_port + i
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["HIGGS_PORT"] = str(port)
        logger.info("launching worker %d/%d on GPU %s (internal port %d)", i + 1, len(gpu_ids), gpu_id, port)
        proc = subprocess.Popen([sys.executable, "-m", "nano_higgs.server.app"], env=env)
        procs.append(proc)
        urls.append(f"http://127.0.0.1:{port}")
    return procs, urls


def _wait_for_workers(procs: list[subprocess.Popen], urls: list[str], timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    pending = set(urls)
    with httpx.Client(timeout=3.0) as client:
        while pending:
            for proc in procs:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"worker process (pid {proc.pid}) exited early with code {proc.returncode} "
                        "during warmup -- check that process's stderr above for the real error"
                    )
            if time.monotonic() > deadline:
                raise TimeoutError(f"worker(s) not ready after {timeout_s:.0f}s: still waiting on {sorted(pending)}")
            for url in list(pending):
                try:
                    if client.get(f"{url}/health").status_code == 200:
                        pending.discard(url)
                        logger.info("worker %s is ready", url)
                except httpx.HTTPError:
                    pass
            if pending:
                time.sleep(2.0)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    num_gpus = int(os.environ.get("HIGGS_NUM_GPUS", "1"))

    if num_gpus <= 1:
        # Single-GPU path: identical to running server.app directly.
        from nano_higgs.server.app import main as single_gpu_main

        single_gpu_main()
        return

    gpu_ids = _gpu_ids(num_gpus)
    base_port = int(os.environ.get("HIGGS_WORKER_BASE_PORT", "8100"))
    ready_timeout_s = float(os.environ.get("HIGGS_WORKER_READY_TIMEOUT_S", "1800"))

    procs, urls = _spawn_workers(gpu_ids, base_port)

    def _shutdown(signum, _frame) -> None:
        logger.info("received signal %s, terminating %d worker(s)", signum, len(procs))
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        logger.info("waiting for %d worker(s) to warm up (timeout=%.0fs)...", len(urls), ready_timeout_s)
        _wait_for_workers(procs, urls, ready_timeout_s)
    except Exception:
        logger.exception("worker startup failed, tearing down")
        for proc in procs:
            proc.terminate()
        raise

    logger.info("all %d worker(s) ready, starting load-balancing router", len(urls))
    cfg = HiggsConfig()
    app = build_router_app(urls, model_name=cfg.model_path)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
