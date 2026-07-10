#!/usr/bin/env python3
"""Phase-2 throughput probe: batched decode frames/s vs batch size.

The whole nano-higgs bet is that a single batched decode step is GPU-saturating,
so decode step-time stays ~flat as batch grows and throughput scales ~linearly
(sglang-omni's ceiling was ~5k frames/s with step-time growing linearly). If
frames/s climbs toward >=15k here, the SLO is reachable and the remaining work
is engineering (continuous batching, paging, CUDA graph), not risk.
"""
from __future__ import annotations

import argparse

from nano_higgs.config import HiggsConfig
from nano_higgs.models.higgs.runner import HiggsRunner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 64, 128])
    ap.add_argument("--steps", type=int, default=200, help="cap decode steps per run")
    ap.add_argument("--text", default="Thank you for calling our support line today, how can I help you with your account?")
    args = ap.parse_args()

    cfg = HiggsConfig()
    if args.model:
        cfg.model_path = args.model
    runner = HiggsRunner(cfg)
    # warm
    runner.generate_delayed_batch([args.text] * 2, max_new_tokens=8, seed=1)

    print(f"{'batch':>6} {'step_ms':>9} {'frames/s':>10} {'decode_s':>9} {'steps':>6}")
    for B in args.batches:
        _, st = runner.generate_delayed_batch(
            [args.text] * B, max_new_tokens=args.steps, seed=12345, return_stats=True
        )
        print(f"{st['batch']:>6} {st['step_ms']:>9.2f} "
              f"{st['decode_frames_per_s']:>10.0f} {st['decode_s']:>9.2f} {st['steps']:>6}")


if __name__ == "__main__":
    main()
