#!/usr/bin/env python3
"""Test ContinuousEngine: (1) correctness -- a single request still produces
natural EOC + valid speech; (2) the actual point of this build -- a request
arriving mid-generation of another does NOT wait for the first to finish.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from nano_higgs.config import HiggsConfig
from nano_higgs.engine.continuous_engine import AdmissionRequest, ContinuousEngine
from nano_higgs.models.higgs.runner import HiggsRunner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    runner = HiggsRunner(cfg)
    engine = ContinuousEngine(runner, max_num_seqs=4, max_num_pages=2000)
    engine.ready_event.wait()

    text_a = "Thank you for calling our support line today, how can I help you with your account?"
    text_b = "Sure, I can help you reset your password right now, one moment please."

    results = {}
    t0 = time.perf_counter()

    def make_on_chunk(name):
        chunks = []
        results[name] = chunks
        def on_chunk(wav, is_final):
            chunks.append((time.perf_counter() - t0, wav.numel(), is_final))
        return on_chunk

    engine.submit(AdmissionRequest(
        request_id="A", text=text_a, max_new_tokens=args.max_new_tokens,
        temperature=0.75, top_k=50, seed=42, on_chunk=make_on_chunk("A"),
    ))

    # Submit B shortly after A starts, WHILE A is still mid-generation.
    time.sleep(0.15)
    engine.submit(AdmissionRequest(
        request_id="B", text=text_b, max_new_tokens=args.max_new_tokens,
        temperature=0.75, top_k=50, seed=43, on_chunk=make_on_chunk("B"),
    ))

    # Wait for both to finish (poll for final chunk of each).
    deadline = time.perf_counter() + 30
    while time.perf_counter() < deadline:
        a_done = results.get("A") and results["A"][-1][2]
        b_done = results.get("B") and results["B"][-1][2]
        if a_done and b_done:
            break
        time.sleep(0.05)

    for name in ("A", "B"):
        chunks = results[name]
        ttfa = chunks[0][0] if chunks else None
        total_samples = sum(c[1] for c in chunks)
        print(f"{name}: n_chunks={len(chunks)} ttfa={ttfa*1000:.0f}ms "
              f"total_audio={total_samples/cfg.sample_rate:.2f}s final={chunks[-1][2] if chunks else None}")

    # B's TTFA should be close to A's, NOT delayed by A's full generation time.
    ttfa_a = results["A"][0][0]
    ttfa_b = results["B"][0][0]
    print(f"\nA submitted at t=0, B submitted at t=0.15s")
    print(f"A ttfa={ttfa_a*1000:.0f}ms (absolute)  B ttfa={ttfa_b*1000:.0f}ms (absolute)")
    print(f"B's OWN first-chunk latency (ttfa - submit time) = {(ttfa_b-0.15)*1000:.0f}ms")


if __name__ == "__main__":
    main()
