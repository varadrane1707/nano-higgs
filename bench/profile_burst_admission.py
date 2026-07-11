#!/usr/bin/env python3
"""torch.profiler breakdown of the specific _tick() calls that showed
anomalous latency in bench/latency_breakdown.py under a 32-simultaneous-
admission burst: the first mixed eager prefill (~31 requests), the first
pure-decode tick right after it (measured ~89ms vs ~13ms steady state), and
the tick right before the first vocoder chunk is ever emitted in this
process's life (measured ~137ms). Pinpoints which op/kernel actually
dominates each, rather than guessing.
"""
from __future__ import annotations

import argparse
import threading

import torch
from torch.profiler import ProfilerActivity, profile

from nano_higgs.config import HiggsConfig
from nano_higgs.engine.continuous_engine import AdmissionRequest, ContinuousEngine
from nano_higgs.models.higgs.runner import HiggsRunner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument(
        "--text",
        default="नमस्ते जी, thank you for calling our customer support line today, "
        "मैं आपकी सहायता करने में बहुत खुशी होगी, please share your order number now.",
    )
    ap.add_argument("--profile-tick-indices", type=int, nargs="+", default=[1, 2, 7])
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    runner = HiggsRunner(cfg)
    engine = ContinuousEngine(runner, max_num_seqs=max(args.concurrency, 64))
    engine.ready_event.wait()

    tick_counter = [0]
    profiles: dict[int, "profile"] = {}
    target_indices = set(args.profile_tick_indices)

    orig_tick = engine._tick

    def profiled_tick(decode_slots):
        tick_counter[0] += 1
        idx = tick_counter[0]
        if idx in target_indices:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                orig_tick(decode_slots)
            profiles[idx] = prof
        else:
            orig_tick(decode_slots)

    engine._tick = profiled_tick

    def on_chunk(wav, is_final):
        pass

    for i in range(args.concurrency):
        engine.submit(AdmissionRequest(
            request_id=f"req-{i}", text=args.text, max_new_tokens=args.max_new_tokens,
            temperature=0.75, top_k=50, seed=i, on_chunk=on_chunk,
        ))

    import time
    deadline = time.time() + 30
    while tick_counter[0] <= max(target_indices) and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.5)  # let the last profiled tick's context manager fully exit

    for idx in sorted(profiles):
        prof = profiles[idx]
        print(f"\n{'='*80}\n_tick() call #{idx} (of {sorted(target_indices)})\n{'='*80}")
        print("-- by self CUDA time --")
        try:
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))
        except (AttributeError, KeyError):
            pass
        print("-- by self CPU time --")
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20))
        events = prof.key_averages()
        total_cpu = sum(e.self_cpu_time_total for e in events)
        print(f"Sum self_cpu_time_total: {total_cpu/1000:.2f}ms")


if __name__ == "__main__":
    main()
