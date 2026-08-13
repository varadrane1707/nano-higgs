#!/usr/bin/env python3
"""Open-loop TTFT load test: Poisson arrivals at a target RPS (matches the
real 'N concurrency @ R RPS' SLO better than a fixed thread pool firing all at
once). Reports TTFT percentiles, achieved RPS, and max in-flight."""
from __future__ import annotations
import argparse, random, threading, time
import requests
from requests.adapters import HTTPAdapter

IN = ("मैंने आज सुबह जल्दी उठकर पूरे घर की अच्छी तरह सफाई की, फिर सबके लिए गरम "
      "नाश्ता बनाया और थोड़ी देर बगीचे में टहलने भी गया।")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000/v1/audio/speech")
    ap.add_argument("--rps", type=float, default=15.0)
    ap.add_argument("--duration", type=float, default=40.0)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--input", default=IN)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--max-pool-size", type=int, default=256,
                     help="HTTP connection pool size shared across worker threads -- "
                          "should cover expected max_inflight or the adapter opens "
                          "extra unpooled connections above it.")
    args = ap.parse_args()
    payload = {"input": args.input, "stream": True, "response_format": "pcm",
               "max_new_tokens": args.max_new_tokens, "temperature": args.temperature,
               "top_k": args.top_k, "seed": args.seed}

    # One Session, reused by every worker thread below, instead of a fresh
    # `requests.post` (== fresh TCP+TLS handshake) per request -- through a
    # real ingress/tunnel that handshake alone can dwarf actual server-side
    # TTFT (measured: ~180ms fresh connection vs ~70ms reused, same endpoint).
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=args.max_pool_size, pool_maxsize=args.max_pool_size)
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    # Warmup fires CONCURRENTLY, not in a sequential loop -- a sequential
    # loop finishes each request (returning its connection to the pool as
    # idle) before starting the next, so it only ever pre-warms ONE
    # connection no matter how large --warmup is. Firing them all at once
    # forces the pool to open `warmup` connections in parallel, so the
    # timed run below actually starts with warm connections to reuse instead
    # of paying a fresh handshake on most of its early requests.
    def _warm():
        try:
            with session.post(args.url, json=payload, stream=True, timeout=60) as r:
                for _ in r.iter_content(4096): pass
        except Exception: pass
    warm_threads = [threading.Thread(target=_warm) for _ in range(args.warmup)]
    for th in warm_threads: th.start()
    for th in warm_threads: th.join()

    ttfts, e2es, errors = [], [], []
    inflight = 0; max_inflight = 0
    lock = threading.Lock()
    def worker(tsub):
        nonlocal inflight, max_inflight
        with lock:
            inflight += 1; max_inflight = max(max_inflight, inflight)
        t = time.perf_counter(); ttfb = None; nb = 0
        try:
            with session.post(args.url, json=payload, stream=True, timeout=120) as r:
                if r.status_code >= 400:
                    errors.append(r.status_code)
                else:
                    for ch in r.iter_content(4096):
                        if ch:
                            if ttfb is None: ttfb = time.perf_counter() - t
                            nb += len(ch)
                    if ttfb is not None:
                        ttfts.append(ttfb); e2es.append(time.perf_counter() - t)
        except Exception as e:
            errors.append(str(e)[:40])
        finally:
            with lock: inflight -= 1

    rng = random.Random(args.seed)
    threads = []
    start = time.perf_counter(); n = 0
    end = start + args.duration
    while time.perf_counter() < end:
        tsub = time.perf_counter()
        th = threading.Thread(target=worker, args=(tsub,)); th.start(); threads.append(th); n += 1
        # exponential inter-arrival for Poisson process
        time.sleep(rng.expovariate(args.rps))
    for th in threads: th.join()
    wall = time.perf_counter() - start

    def pct(v, p):
        if not v: return float('nan')
        v = sorted(v); k = (len(v)-1)*p/100; lo=int(k); hi=min(lo+1,len(v)-1)
        return v[lo]*(1-(k-lo)) + v[hi]*(k-lo)
    print(f"target_rps={args.rps} sent={n} ok={len(ttfts)} err={len(errors)} "
          f"wall={wall:.1f}s achieved_rps={len(ttfts)/wall:.2f} max_inflight={max_inflight}")
    if ttfts:
        print(f"TTFT ms: avg={sum(ttfts)/len(ttfts)*1000:.0f} p50={pct(ttfts,50)*1000:.0f} "
              f"p90={pct(ttfts,90)*1000:.0f} p95={pct(ttfts,95)*1000:.0f} p99={pct(ttfts,99)*1000:.0f}")
        print(f"E2E  s : p50={pct(e2es,50):.2f} p90={pct(e2es,90):.2f} p99={pct(e2es,99):.2f}")
    if errors:
        print("errors sample:", errors[:5])

if __name__ == "__main__":
    main()
