#!/usr/bin/env python3
"""Run benchmark.py once per (language, char_length) text and combine into
one CSV sheet with language/char_length columns added.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys

TEXTS = {
    ("hindi_english", 50): "नमस्ते जी, thank you for calling, कैसे मदद करूँ?",
    ("hindi_english", 100): "नमस्ते जी, thank you for calling our support line today, मैं आपकी किस प्रकार सहायता कर सकता हूँ?",
    ("hindi_english", 150): "नमस्ते जी, thank you for calling our customer support line today, मैं आपकी सहायता करने में बहुत खुशी होगी, please share your order number now.",
    ("hindi_english", 200): "नमस्ते जी, thank you so much for calling our customer support line today, मुझे आपकी सहायता करने में बहुत ज़्यादा खुशी होगी, could you please share your order number with me right now अभी?",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--num-requests", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out-csv", default="bench/phase4_lang_length_matrix.csv")
    args = ap.parse_args()

    rows = []
    for (lang, length), text in TEXTS.items():
        per_text_csv = f"/tmp/_bench_{lang}_{length}.csv"
        cmd = [
            sys.executable, "/home/ubuntu/Amartya/higgs/benchmark.py",
            "--url", args.url, "--text", text,
            "--concurrency", str(args.concurrency),
            "--num-requests", str(args.num_requests),
            "--warmup", str(args.warmup),
            "--max-new-tokens", str(args.max_new_tokens),
            "--temperature", "0.75", "--top-k", "50",
            "--out-csv", per_text_csv,
        ]
        print(f"=== {lang} / {length} chars (actual {len(text)}) ===", flush=True)
        subprocess.run(cmd, check=True)
        with open(per_text_csv) as f:
            reader = csv.DictReader(f)
            for r in reader:
                r["language"] = lang
                r["char_length_target"] = length
                r["char_length_actual"] = len(text)
                rows.append(r)

    fieldnames = ["language", "char_length_target", "char_length_actual"] + [
        k for k in rows[0].keys() if k not in ("language", "char_length_target", "char_length_actual")
    ]
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCombined sheet saved to {args.out_csv}")


if __name__ == "__main__":
    main()
