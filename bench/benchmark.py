#!/usr/bin/env python3
"""Streaming TTFB/e2e/RTF load-tester for Higgs TTS.

This version is for Higgs `/v1/audio/speech` with:

{
  "input": "...",
  "stream": true,
  "response_format": "pcm"
}

It measures:
- TTFB: time to first audio byte
- E2E: total request time
- RTF: request processing seconds / generated audio seconds

It can also save streamed PCM output as WAV files for validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Iterable

import requests
from requests.adapters import HTTPAdapter


DEFAULT_CONCURRENCIES = (1, 2, 4, 8, 16, 32)


def make_session(pool_size: int) -> requests.Session:
    """One Session per benchmark run, shared/reused across all worker threads.

    A bare `requests.post(...)` per call opens a brand-new TCP+TLS connection
    every time -- fine on localhost, but through a real ingress/tunnel that
    handshake alone can dwarf actual server-side TTFT (measured: ~180ms fresh
    connection vs ~70ms on a reused one, hitting the same endpoint). A shared,
    pooled Session amortizes that to once per connection instead of once per
    request, which is what any real (non-benchmark) client should do too.
    `pool_maxsize` must cover the concurrency level or the adapter falls back
    to opening extra unpooled connections above the pool size.
    """
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session

SUMMARY_FIELDNAMES = [
    "concurrency",
    "num_requests",
    "completed",
    "failed",
    "wall_clock_s",
    "throughput_req_per_s",
    "ttfb_avg_s",
    "ttfb_p50_s",
    "ttfb_p90_s",
    "ttfb_p95_s",
    "ttfb_p99_s",
    "e2e_avg_s",
    "e2e_p50_s",
    "e2e_p90_s",
    "e2e_p95_s",
    "e2e_p99_s",
    "rtf_avg (process_s/generated_s)",
]


@dataclass
class RequestMetrics:
    request_id: int
    success: bool = False
    ttfb_s: float | None = None
    e2e_latency_s: float = 0.0
    audio_duration_s: float = 0.0
    rtf: float | None = None
    audio_bytes: int = 0
    status_code: int | None = None
    error: str | None = None


@dataclass
class ConcurrencySummary:
    concurrency: int
    num_requests: int
    completed: int
    failed: int
    wall_clock_s: float
    throughput_req_per_s: float
    ttfb_avg_s: float
    ttfb_p50_s: float
    ttfb_p90_s: float
    ttfb_p95_s: float
    ttfb_p99_s: float
    e2e_avg_s: float
    e2e_p50_s: float
    e2e_p90_s: float
    e2e_p95_s: float
    e2e_p99_s: float
    rtf_avg: float


def normalize_url(url: str) -> str:
    url = url.rstrip("/")
    if url.endswith("/v1/audio/speech"):
        return url
    return url + "/v1/audio/speech"


def load_texts(path: str | None, text: str | None, n: int) -> list[str]:
    if text:
        texts = [text]
    elif path:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            texts = [d["text"] for d in data if isinstance(d, dict) and d.get("text")]
        elif isinstance(data, dict) and "text" in data:
            texts = [data["text"]]
        else:
            raise ValueError(
                f"Unsupported JSON format in {path}. Expected list of objects with `text`."
            )
    else:
        raise ValueError("Provide either --input or --text")

    if not texts:
        raise ValueError("No valid text entries found")

    out: list[str] = []
    while len(out) < n:
        out.append(texts[len(out) % len(texts)])
    return out


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    rank = (len(ordered) - 1) * (pct / 100.0)
    low = int(math.floor(rank))
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low

    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def fmt(x: float, ndigits: int = 6) -> float | str:
    if x is None or math.isnan(x) or math.isinf(x):
        return "nan"
    return round(float(x), ndigits)


def save_pcm_as_wav(
    path: str,
    pcm_bytes: bytes,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
    sample_width: int = 2,
) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def build_payload(text: str, args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "input": text,
        "stream": True,
        # vLLM-omni's /v1/audio/speech defaults stream=true to SSE events
        # unless stream_format="audio" is set; our own server ignores this
        # extra field, so it's safe to send unconditionally for both.
        "stream_format": "audio",
        "response_format": "pcm",
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
    }

    if args.model:
        payload["model"] = args.model

    if args.top_k > 0:
        payload["top_k"] = args.top_k

    if args.initial_codec_chunk_frames > 0:
        payload["initial_codec_chunk_frames"] = args.initial_codec_chunk_frames

    return payload


def stream_speech_request(
    session: requests.Session,
    url: str,
    payload: dict[str, Any],
    *,
    request_id: int,
    concurrency: int,
    timeout_s: float,
    save_dir: str | None,
    save_first_n: int,
    sample_rate: int,
    bytes_per_sample: int,
    channels: int,
    chunk_size: int,
) -> RequestMetrics:
    result = RequestMetrics(request_id=request_id)
    start = time.perf_counter()
    pcm = bytearray()

    try:
        with session.post(
            url,
            json=payload,
            stream=True,
            timeout=timeout_s,
        ) as response:
            result.status_code = response.status_code

            if response.status_code >= 400:
                try:
                    body = response.text[:2000]
                except Exception:
                    body = "<failed to read error body>"

                result.error = f"HTTP {response.status_code}: {body}"
                result.e2e_latency_s = time.perf_counter() - start
                return result

            for chunk in response.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue

                if result.ttfb_s is None:
                    result.ttfb_s = time.perf_counter() - start

                pcm.extend(chunk)

        result.e2e_latency_s = time.perf_counter() - start
        result.audio_bytes = len(pcm)

        result.audio_duration_s = (
            len(pcm) / bytes_per_sample / sample_rate / channels
            if sample_rate > 0 and bytes_per_sample > 0 and channels > 0
            else 0.0
        )

        if save_dir and request_id >= 0 and request_id < save_first_n and len(pcm) > 0:
            out_path = os.path.join(
                save_dir,
                f"higgs_c{concurrency}_request_{request_id:04d}.wav",
            )
            save_pcm_as_wav(
                out_path,
                bytes(pcm),
                sample_rate=sample_rate,
                channels=channels,
                sample_width=bytes_per_sample,
            )

        if result.audio_duration_s > 0:
            result.rtf = result.e2e_latency_s / result.audio_duration_s
            result.success = True
        else:
            result.error = "No PCM audio bytes received"

    except requests.RequestException as exc:
        result.error = str(exc)
        result.e2e_latency_s = time.perf_counter() - start

    return result


def summarize_concurrency(
    concurrency: int,
    results: list[RequestMetrics],
    wall_clock_s: float,
) -> ConcurrencySummary:
    successes = [r for r in results if r.success]
    failed = len(results) - len(successes)

    ttfb_values = [r.ttfb_s for r in successes if r.ttfb_s is not None]
    e2e_values = [r.e2e_latency_s for r in successes if r.e2e_latency_s > 0]
    rtf_values = [r.rtf for r in successes if r.rtf is not None]

    throughput = len(successes) / wall_clock_s if wall_clock_s > 0 else float("nan")

    return ConcurrencySummary(
        concurrency=concurrency,
        num_requests=len(results),
        completed=len(successes),
        failed=failed,
        wall_clock_s=wall_clock_s,
        throughput_req_per_s=throughput,
        ttfb_avg_s=mean(ttfb_values),
        ttfb_p50_s=percentile(ttfb_values, 50),
        ttfb_p90_s=percentile(ttfb_values, 90),
        ttfb_p95_s=percentile(ttfb_values, 95),
        ttfb_p99_s=percentile(ttfb_values, 99),
        e2e_avg_s=mean(e2e_values),
        e2e_p50_s=percentile(e2e_values, 50),
        e2e_p90_s=percentile(e2e_values, 90),
        e2e_p95_s=percentile(e2e_values, 95),
        e2e_p99_s=percentile(e2e_values, 99),
        rtf_avg=mean(rtf_values),
    )


def summary_to_row(summary: ConcurrencySummary) -> dict[str, Any]:
    return {
        "concurrency": summary.concurrency,
        "num_requests": summary.num_requests,
        "completed": summary.completed,
        "failed": summary.failed,
        "wall_clock_s": fmt(summary.wall_clock_s),
        "throughput_req_per_s": fmt(summary.throughput_req_per_s),
        "ttfb_avg_s": fmt(summary.ttfb_avg_s),
        "ttfb_p50_s": fmt(summary.ttfb_p50_s),
        "ttfb_p90_s": fmt(summary.ttfb_p90_s),
        "ttfb_p95_s": fmt(summary.ttfb_p95_s),
        "ttfb_p99_s": fmt(summary.ttfb_p99_s),
        "e2e_avg_s": fmt(summary.e2e_avg_s),
        "e2e_p50_s": fmt(summary.e2e_p50_s),
        "e2e_p90_s": fmt(summary.e2e_p90_s),
        "e2e_p95_s": fmt(summary.e2e_p95_s),
        "e2e_p99_s": fmt(summary.e2e_p99_s),
        "rtf_avg (process_s/generated_s)": fmt(summary.rtf_avg),
    }


def print_csv_row(row: dict[str, Any], *, print_header: bool) -> None:
    if print_header:
        print(",".join(SUMMARY_FIELDNAMES))
    print(",".join(str(row[k]) for k in SUMMARY_FIELDNAMES))


def append_summary_csv(path: str, row: dict[str, Any]) -> None:
    exists = os.path.exists(path)
    needs_header = not exists or os.path.getsize(path) == 0

    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)


def write_failures_jsonl(path: str, results: Iterable[RequestMetrics]) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for r in results:
            if r.success:
                continue
            f.write(
                json.dumps(
                    {
                        "request_id": r.request_id,
                        "status_code": r.status_code,
                        "error": r.error,
                        "e2e_latency_s": r.e2e_latency_s,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def run_concurrency_level(
    *,
    args: argparse.Namespace,
    url: str,
    texts: list[str],
    concurrency: int,
) -> tuple[list[RequestMetrics], ConcurrencySummary]:
    # One pooled Session per concurrency level, shared across the warmup and
    # every worker thread below -- see make_session().
    session = make_session(pool_size=max(concurrency, 1))

    # Warmup requests are not saved. Fired CONCURRENTLY (not a sequential
    # loop) and at least `concurrency` of them -- a sequential loop finishes
    # each request (returning its connection to the pool as idle) before
    # starting the next, so it only ever pre-warms ONE connection no matter
    # how large --warmup is. Firing >= concurrency at once forces the pool to
    # open that many connections in parallel, so the timed run below starts
    # with warm connections to reuse instead of some workers paying a fresh
    # handshake mid-measurement (that's what was inflating p90/p99 here).
    n_warmup = max(args.warmup, concurrency)
    with ThreadPoolExecutor(max_workers=concurrency) as warm_executor:
        warm_futures = [
            warm_executor.submit(
                stream_speech_request,
                session,
                url,
                build_payload(texts[0], args),
                request_id=-(i + 1),
                concurrency=concurrency,
                timeout_s=args.timeout_s,
                save_dir=None,
                save_first_n=0,
                sample_rate=args.sample_rate,
                bytes_per_sample=args.bytes_per_sample,
                channels=args.channels,
                chunk_size=args.chunk_size,
            )
            for i in range(n_warmup)
        ]
        for f in as_completed(warm_futures):
            f.result()

    results: list[RequestMetrics] = []
    start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = []

        for i, text in enumerate(texts):
            payload = build_payload(text, args)

            futures.append(
                executor.submit(
                    stream_speech_request,
                    session,
                    url,
                    payload,
                    request_id=i,
                    concurrency=concurrency,
                    timeout_s=args.timeout_s,
                    save_dir=args.save_dir,
                    save_first_n=args.save_first_n,
                    sample_rate=args.sample_rate,
                    bytes_per_sample=args.bytes_per_sample,
                    channels=args.channels,
                    chunk_size=args.chunk_size,
                )
            )

        for future in as_completed(futures):
            results.append(future.result())

    wall_clock_s = time.perf_counter() - start
    summary = summarize_concurrency(concurrency, results, wall_clock_s)
    session.close()

    return results, summary


def run(args: argparse.Namespace) -> None:
    url = normalize_url(args.url)
    texts = load_texts(args.input, args.text, args.num_requests)

    print(f"Endpoint: {url}")
    print(f"Requests per level: {args.num_requests}")
    print(f"Concurrency levels: {args.concurrency}")
    print(f"Save audio dir: {args.save_dir or 'disabled'}")
    print()

    printed_header = False
    all_summaries: list[ConcurrencySummary] = []

    for concurrency in args.concurrency:
        print(f"# Running concurrency={concurrency}", flush=True)

        results, summary = run_concurrency_level(
            args=args,
            url=url,
            texts=texts,
            concurrency=concurrency,
        )

        all_summaries.append(summary)
        row = summary_to_row(summary)

        print_csv_row(row, print_header=not printed_header)
        printed_header = True

        if args.out_csv:
            append_summary_csv(args.out_csv, row)

        failures = [r for r in results if not r.success]

        if failures and args.print_failures:
            print()
            print("First failure:")
            print(
                json.dumps(
                    {
                        "request_id": failures[0].request_id,
                        "status_code": failures[0].status_code,
                        "error": failures[0].error,
                        "e2e_latency_s": failures[0].e2e_latency_s,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )

        if failures and args.failures_jsonl:
            base, ext = os.path.splitext(args.failures_jsonl)
            if len(args.concurrency) > 1:
                failure_path = f"{base}_c{concurrency}{ext or '.jsonl'}"
            else:
                failure_path = args.failures_jsonl
            write_failures_jsonl(failure_path, results)

        print(flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Base URL or full /v1/audio/speech endpoint URL",
    )

    ap.add_argument(
        "--input",
        default="/home/ubuntu/Amartya/higgs/samples.json",
        help="JSON file containing list of objects with `text` field",
    )

    ap.add_argument(
        "--text",
        default=None,
        help="Single text prompt. If set, this overrides --input.",
    )

    ap.add_argument(
        "--num-requests",
        "--num",
        dest="num_requests",
        type=int,
        default=128,
        help="Number of requests per concurrency level",
    )

    ap.add_argument(
        "--concurrency",
        type=int,
        nargs="+",
        default=[16],
        help="Concurrency levels, e.g. --concurrency 1 2 4 8 16",
    )

    ap.add_argument("--warmup", type=int, default=3)

    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--model", default=None, help="Optional 'model' field in the JSON payload")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--initial-codec-chunk-frames", type=int, default=0)

    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--bytes-per-sample", type=int, default=2)
    ap.add_argument("--channels", type=int, default=1)

    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("--chunk-size", type=int, default=4096)

    ap.add_argument(
        "--out-csv",
        default=None,
        help="Optional output CSV path. Rows are appended.",
    )

    ap.add_argument(
        "--save-dir",
        default=None,
        help="Directory to save WAV files for validation. Disabled if not set.",
    )

    ap.add_argument(
        "--save-first-n",
        type=int,
        default=5,
        help="Save first N successful/non-empty requests per concurrency level.",
    )

    ap.add_argument(
        "--print-failures",
        action="store_true",
        help="Print first failure body/error.",
    )

    ap.add_argument(
        "--failures-jsonl",
        default=None,
        help="Optional path to save failed request errors as JSONL.",
    )

    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()