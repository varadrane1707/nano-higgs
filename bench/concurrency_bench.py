#!/usr/bin/env python3
"""Fixed-concurrency-level TTFT benchmark (same methodology as the original
sglang-omni benchmark_lib.py: at each concurrency level c, fire c requests at
once via a thread pool, wait for all to complete, report TTFB/E2E percentiles.
Directly comparable to the sglang-omni baseline numbers in docs/DIAGNOSIS.md.
"""
from __future__ import annotations

import argparse
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

DEFAULT_TEXT = (
    "Thank you for calling our support line today, how can I help you with "
    "your account?"
)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    k = (len(v) - 1) * pct / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] * (1 - (k - lo)) + v[hi] * (k - lo)


def one_request(url: str, payload: dict) -> tuple[float | None, float, int]:
    t0 = time.perf_counter()
    ttfb = None
    nbytes = 0
    with requests.post(url, json=payload, stream=True, timeout=120) as r:
        r.raise_for_status()
        for chunk in r.iter_content(4096):
            if chunk:
                if ttfb is None:
                    ttfb = time.perf_counter() - t0
                nbytes += len(chunk)
    e2e = time.perf_counter() - t0
    return ttfb, e2e, nbytes


def run_level(url: str, payload: dict, concurrency: int, num_requests: int) -> dict:
    ttfbs, e2es = [], []
    failed = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(one_request, url, payload) for _ in range(num_requests)]
        for f in as_completed(futs):
            try:
                ttfb, e2e, nbytes = f.result()
                if ttfb is None or nbytes == 0:
                    failed += 1
                else:
                    ttfbs.append(ttfb)
                    e2es.append(e2e)
            except Exception:
                failed += 1
    wall = time.perf_counter() - t0
    return {
        "concurrency": concurrency, "num_requests": num_requests, "completed": len(ttfbs),
        "failed": failed, "wall_clock_s": wall,
        "throughput_req_per_s": len(ttfbs) / wall if wall > 0 else 0.0,
        "ttfb_avg_s": statistics.fmean(ttfbs) if ttfbs else 0.0,
        "ttfb_p50_s": percentile(ttfbs, 50), "ttfb_p90_s": percentile(ttfbs, 90),
        "ttfb_p95_s": percentile(ttfbs, 95), "ttfb_p99_s": percentile(ttfbs, 99),
        "e2e_avg_s": statistics.fmean(e2es) if e2es else 0.0,
        "e2e_p50_s": percentile(e2es, 50), "e2e_p90_s": percentile(e2es, 90),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000/v1/audio/speech")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 16, 32, 64, 128])
    ap.add_argument("--num-requests", type=int, default=None, help="default = concurrency level")
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--warmup-requests", type=int, default=2)
    args = ap.parse_args()

    payload = {
        "input": args.text, "stream": True, "response_format": "pcm",
        "max_new_tokens": args.max_new_tokens, "temperature": args.temperature,
        "top_k": args.top_k, "seed": args.seed,
    }
    for _ in range(args.warmup_requests):
        try:
            one_request(args.url, payload)
        except Exception as e:
            print(f"warmup request failed: {e}")

    print(f"{'conc':>5} {'ttfb_p50':>9} {'ttfb_p90':>9} {'ttfb_p99':>9} "
          f"{'e2e_p50':>8} {'thpt':>7} {'ok':>4} {'fail':>5}")
    for c in args.concurrency:
        n = args.num_requests or c
        r = run_level(args.url, payload, c, n)
        print(f"{c:>5} {r['ttfb_p50_s']*1000:>8.0f}ms {r['ttfb_p90_s']*1000:>8.0f}ms "
              f"{r['ttfb_p99_s']*1000:>8.0f}ms {r['e2e_p50_s']:>7.2f}s "
              f"{r['throughput_req_per_s']:>7.2f} {r['completed']:>4} {r['failed']:>5}")


if __name__ == "__main__":
    main()
