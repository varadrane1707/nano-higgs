#!/usr/bin/env python3
"""Timestamped TTFT breakdown for ONE tracked request amid realistic
concurrent load: submit_time -> slot assigned -> prefill done -> each
subsequent tick that advances it -> first vocoder chunk emitted.

Answers where the ~250-400ms measured TTFT under load actually goes: how
much is queueing before admission, how much is the prefill itself, how many
decode ticks are needed before the delay-pattern window fills enough to
emit audio, and how much each of those ticks costs in practice (vs the
isolated ~12ms/tick measured in profile_decode_step_breakdown.py).
"""
from __future__ import annotations

import argparse
import threading
import time

import torch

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
    args = ap.parse_args()

    cfg = HiggsConfig()
    cfg.model_path = args.model
    runner = HiggsRunner(cfg)
    engine = ContinuousEngine(runner, max_num_seqs=max(args.concurrency, 64))
    engine.ready_event.wait()

    events: list[tuple[str, float]] = []
    lock = threading.Lock()
    t0 = None
    tracked_id = "TRACKED"
    tracked_slot: int | None = None

    def log(name: str) -> None:
        with lock:
            events.append((name, time.perf_counter() - t0))

    # Wrap _assign to capture which slot the tracked request lands in, and
    # log admission time for it specifically.
    orig_assign = engine._assign

    def traced_assign(req):
        slot_idx = orig_assign(req)
        if req.request_id == tracked_id:
            nonlocal tracked_slot
            tracked_slot = slot_idx
            log(f"assigned(slot={slot_idx})")
        return slot_idx

    engine._assign = traced_assign

    # Wrap _prefill_burst_graphed / _tick to log whenever the tracked slot is
    # touched -- prefill-done and every decode tick after. NOTE: do NOT wrap
    # _apply_step -- both of these call `self._apply_step(...)` internally,
    # so replacing it on the instance would intercept (and need to forward)
    # that internal call too; simplest to leave it untouched and log only
    # from the two callers, which already know everything needed.
    orig_prefill_one = engine._prefill_burst_graphed
    orig_tick = engine._tick

    def traced_prefill_one(slot_indices, graph):
        orig_prefill_one(slot_indices, graph)
        if tracked_slot in slot_indices:
            log("prefill_done(graphed)")

    def traced_tick(decode_slots):
        was_prefill = tracked_slot in decode_slots and engine.slots[tracked_slot].needs_prefill
        orig_tick(decode_slots)
        if tracked_slot in decode_slots:
            log("prefill_done(eager)" if was_prefill else "tick")

    engine._prefill_burst_graphed = traced_prefill_one
    engine._tick = traced_tick

    first_chunk_event = threading.Event()

    def tracked_on_chunk(wav, is_final):
        if not first_chunk_event.is_set():
            log("first_chunk_emitted")
            first_chunk_event.set()

    def filler_on_chunk(wav, is_final):
        pass

    t0 = time.perf_counter()

    # Fire `concurrency - 1` filler requests + the tracked one, all at once,
    # simulating a burst of concurrent load the tracked request must
    # navigate -- same shape as the benchmark.py load test.
    for i in range(args.concurrency - 1):
        engine.submit(AdmissionRequest(
            request_id=f"filler-{i}", text=args.text, max_new_tokens=args.max_new_tokens,
            temperature=0.75, top_k=50, seed=i, on_chunk=filler_on_chunk,
        ))
    log("all_fillers_submitted")
    engine.submit(AdmissionRequest(
        request_id=tracked_id, text=args.text, max_new_tokens=args.max_new_tokens,
        temperature=0.75, top_k=50, seed=999, on_chunk=tracked_on_chunk,
    ))
    log("tracked_submitted")

    if not first_chunk_event.wait(timeout=30):
        print("TIMEOUT waiting for first chunk")
        return

    print(f"concurrency={args.concurrency} tracked_slot={tracked_slot}\n")
    prev_t = 0.0
    tick_count = 0
    for name, t in events:
        delta = t - prev_t
        if name == "tick":
            tick_count += 1
            name = f"tick #{tick_count}"
        print(f"  t={t*1000:8.2f}ms  (+{delta*1000:7.2f}ms)  {name}")
        prev_t = t


if __name__ == "__main__":
    main()
