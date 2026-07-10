#!/usr/bin/env python3
"""Phase-1 smoke test: zero-shot TTS end-to-end, save a wav, print timings.

Run (from repo root, higgs conda env):
    HF_HUB_OFFLINE=1 PYTHONPATH=. python bench/smoke_zero_shot.py \
        --model /path/to/snapshot --text "..." --out /tmp/nh.wav
"""
from __future__ import annotations

import argparse
import time
import wave

import torch

from nano_higgs.config import HiggsConfig
from nano_higgs.models.higgs.runner import HiggsRunner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="model path/snapshot (else config default)")
    ap.add_argument("--text", default="मैंने आज सुबह जल्दी उठकर पूरे घर की अच्छी तरह सफाई की, फिर सबके लिए गरम नाश्ता बनाया।")
    ap.add_argument("--out", default="/tmp/nano_higgs_smoke.wav")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    cfg = HiggsConfig()
    if args.model:
        cfg.model_path = args.model
    t0 = time.perf_counter()
    runner = HiggsRunner(cfg)
    print(f"[load] {time.perf_counter()-t0:.1f}s")

    # warm
    runner.generate_delayed("warm up", max_new_tokens=16, seed=args.seed)

    t1 = time.perf_counter()
    delayed = runner.generate_delayed(
        args.text,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    t2 = time.perf_counter()
    wav = runner.vocode(delayed)
    t3 = time.perf_counter()

    audio_s = wav.shape[-1] / cfg.sample_rate
    print(f"[gen]    frames={delayed.shape[0]} in {t2-t1:.2f}s")
    print(f"[vocode] {t3-t2:.2f}s -> audio {audio_s:.2f}s")
    print(f"[total]  {t3-t1:.2f}s  RTF={ (t3-t1)/max(audio_s,1e-6):.3f}")

    pcm = (wav.clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
    with wave.open(args.out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(cfg.sample_rate)
        w.writeframes(pcm)
    print(f"[saved]  {args.out}")


if __name__ == "__main__":
    main()
