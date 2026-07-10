#!/usr/bin/env python3
"""Generate a couple of voice-cloned audio samples for listening."""
from __future__ import annotations

import argparse
import wave

import torch

from nano_higgs.config import HiggsConfig
from nano_higgs.models.higgs.runner import HiggsRunner

REFERENCE_AUDIO = "/home/ubuntu/Amartya/higgs/8dd87614cc08feb5eb981f2f87ec1a72_c018_s76.875_d5.025.wav"
REFERENCE_TEXT = "मैंने supervisor को आपकी details भेज दी हैं, वो जल्दी ही कॉल या व्हाट्सएप करेंगे| धन्यवाद|"


def save_wav(path: str, wav: torch.Tensor, sr: int) -> None:
    pcm = (wav.clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    runner = HiggsRunner(cfg)

    samples = [
        ("cloned_hindi", "आपका ऑर्डर सफलतापूर्वक बुक हो गया है, धन्यवाद।", 12345),
        ("cloned_english", "Your order has been booked successfully, thank you for calling.", 777),
    ]
    for name, text, seed in samples:
        delayed = runner.generate_delayed_cloned(
            text, reference_audio_path=REFERENCE_AUDIO, reference_text=REFERENCE_TEXT,
            max_new_tokens=300, temperature=0.75, top_k=50, seed=seed,
        )
        wav = runner.vocode(delayed)
        out_path = f"/home/ubuntu/Amartya/higgs/nano-higgs/bench/{name}.wav"
        save_wav(out_path, wav, cfg.sample_rate)
        print(f"{name}: frames={delayed.shape[0]} audio={wav.shape[-1]/cfg.sample_rate:.2f}s -> {out_path}")


if __name__ == "__main__":
    main()
