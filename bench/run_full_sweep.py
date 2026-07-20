#!/usr/bin/env python3
"""Full sweep: char_length x concurrency, non-continuous-batching server.

Loops concurrency ASCENDING on the outer loop (so each new batch-size/
CUDA-graph shape only pays its one-time compile cost once, on the first
char-length it hits), and char_length on the inner loop.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys

TEXTS = {
    50: "नमस्ते जी, thank you for calling, कैसे मदद करूँ?",
    100: "नमस्ते जी, thank you for calling our support line today, मैं आपकी किस प्रकार सहायता कर सकता हूँ?",
    150: "नमस्ते जी, thank you for calling our customer support line today, मैं आपकी सहायता करने में बहुत खुशी होगी, please share your order number now.",
    200: "नमस्ते जी, thank you so much for calling our customer support line today, मुझे आपकी सहायता करने में बहुत ज़्यादा खुशी होगी, could you please share your order number with me right now अभी?",
}

CONCURRENCIES = [1, 2, 4, 8, 16, 32, 64, 128]


def num_requests_for(c: int) -> int:
    # MUST equal concurrency, not a fixed 128: benchmark.py's ThreadPoolExecutor
    # keeps refilling the pool with a new request every time one finishes
    # whenever num_requests > concurrency, so any level below the old fixed
    # 128 paid a repeated per-wave admission cost the num_requests==concurrency
    # levels (previously only c=128 itself) didn't. That refill overhead was
    # measured directly (bench/benchmark.py, c=96 char=100, 3 repeated trials
    # each): num_requests=96 (no refill) averaged ~30.8 RPS @ ~270ms, vs
    # num_requests=128 (refilling) averaging ~26.2 RPS @ ~265ms at the SAME
    # concurrency -- a ~15% throughput hit purely from the old fixed value,
    # not the server. Matching num_requests to concurrency makes every level
    # a single one-shot burst, like c=128 always was, so the whole sweep
    # reflects the server's real behavior instead of an artifact of whichever
    # levels happened to divide evenly into the old fixed request count.
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out-csv", default="/home/ubuntu/Amartya/phase4_full_sweep_rtx_6000_pro.csv")
    args = ap.parse_args()

    rows = []
    for c in CONCURRENCIES:
        nr = num_requests_for(c)
        for length in sorted(TEXTS.keys()):
            text = TEXTS[length]
            per_csv = f"/tmp/_sweep_{length}_{c}.csv"
            # benchmark.py APPENDS to --out-csv (see append_summary_csv) --
            # this path is reused across every run of this script, so
            # without removing it first, a "fresh" sweep silently re-reads
            # every row ever written here across ALL past runs (different
            # days, different code versions) and merges them all into the
            # combined output, alongside the current run's row. Caused
            # exactly the "mixed good/bad numbers for the same
            # concurrency" confusion this comment is here to prevent.
            if os.path.exists(per_csv):
                os.remove(per_csv)
            cmd = [
                sys.executable, "/home/ubuntu/Amartya/nano-higgs/bench/benchmark.py",
                "--url", args.url, "--text", text,
                "--concurrency", str(c),
                "--num-requests", str(nr),
                "--warmup", str(args.warmup),
                "--max-new-tokens", str(args.max_new_tokens),
                "--temperature", "0.75", "--top-k", "50",
                "--out-csv", per_csv,
            ]
            print(f"=== char_length={length} concurrency={c} num_requests={nr} ===", flush=True)
            subprocess.run(cmd, check=True)
            with open(per_csv) as f:
                reader = csv.DictReader(f)
                for r in reader:
                    r["char_length_target"] = length
                    r["char_length_actual"] = len(text)
                    rows.append(r)

    fieldnames = ["char_length_target", "char_length_actual"] + [
        k for k in rows[0].keys() if k not in ("char_length_target", "char_length_actual")
    ]
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCombined sheet saved to {args.out_csv}")


if __name__ == "__main__":
    main()
