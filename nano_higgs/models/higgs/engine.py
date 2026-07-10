# SPDX-License-Identifier: Apache-2.0
"""HiggsEngine: the tight single-process loop tying it all together.

    schedule (continuous batch) -> runner.step (AR decode) -> hand finished
    frames to the in-process StreamingVocoder -> yield waveform chunks.

Contract:

    class HiggsEngine:
        def add_request(text, *, references=None, sampling) -> req_id: ...
            # tokenize text; (VC) codec-encode + delay-encode ref audio and place
            # at -100 placeholders; init Sequence + sampler pool row.
        def step(): ...                 # one scheduler tick: prefill/decode
        def stream(req_id) -> Iterator[bytes]: ...  # yields pcm audio chunks

No per-frame IPC: runner output frames are handed to the vocoder via an
in-process handoff; only finished audio chunks leave the process (to the HTTP
layer). This is the structural difference from sglang-omni (docs/DIAGNOSIS.md).

Uses: engine/{scheduler,block_manager,model_runner,sequence}.py (generic core,
port from nanovllm-voxcpm), models/higgs/{model,runner,vocoder}.py,
models/higgs/text_tokenizer.py.
"""

from __future__ import annotations

from nano_higgs.config import HiggsConfig


class HiggsEngine:  # TODO(Phase 2)
    def __init__(self, cfg: HiggsConfig) -> None:
        raise NotImplementedError("Phase 2: continuous-batching engine loop")
