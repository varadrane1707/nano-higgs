# SPDX-License-Identifier: Apache-2.0
"""``/v1/audio/voices`` -- register, list, inspect and delete voice profiles.

Registration is where all the expensive work happens: decode the upload,
resample to the codec's rate, run the codec ENCODER once, apply the delay
pattern, and persist the resulting codes to a ``.safetensors`` profile (see
``nano_higgs.voices``). Synthesis afterwards is a dict lookup -- no audio
decoding, no encoder pass, no per-request reference upload.

That is the whole point of persisting the derived codes rather than just the
sample: there is no "first request after restart is slow" cliff and no warmup
request to remember, because nothing model-specific is recomputed at serve
time. The only cost a cloned request pays is a LONGER PROMPT (the reference
occupies `num_ref_tokens` positions), which is unavoidable -- that is how the
model conditions on the voice.
"""

from __future__ import annotations

import logging

import torch
import torchaudio
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from nano_higgs import voices
from nano_higgs.models.higgs.delay_pattern import apply_delay_pattern
from nano_higgs.models.higgs.runner import HiggsRunner

logger = logging.getLogger(__name__)

CODEC_SAMPLE_RATE = 24000


def _encode_reference(runner: HiggsRunner, wav24: torch.Tensor) -> torch.Tensor:
    """24 kHz mono waveform -> delay-encoded codec codes ``[T, N]`` (CPU int)."""
    codes = runner.codec.encode_reference(wav24, sample_rate=CODEC_SAMPLE_RATE)  # [T, N]
    return apply_delay_pattern(codes).cpu()


def resolve_voice(
    runner: HiggsRunner, registry: voices.VoiceRegistry, name: str
) -> voices.VoiceProfile | None:
    """Look up a voice for synthesis, or None for the zero-shot default.

    Also the stale-codes guard: if the profile's ``codec_fingerprint`` does not
    match this server's codec, the stored codes are not valid in this code space.
    Rather than erroring (or, far worse, conditioning on codes that mean
    something else), the codes are re-derived from the waveform kept in the same
    file and the profile is rewritten in place. This is the reason the raw sample
    is stored alongside the codes.
    """
    if not name or name in ("default", "none"):
        return None

    prof = registry.get(name)
    want = voices.codec_fingerprint(
        model_path=runner.cfg.model_path,
        num_codebooks=runner.N,
        sample_rate=CODEC_SAMPLE_RATE,
    )
    have = prof.meta.get("codec_fingerprint", "")
    if have == want:
        return prof

    logger.warning(
        "voice %r was built by a different codec (%r != %r); re-deriving from the stored waveform",
        name, have, want,
    )
    full = voices.load_voice(name, want_waveform=True)
    if full.waveform is None or full.waveform.numel() == 0:
        raise voices.VoiceError(
            f"voice {name!r} was built by a different codec ({have!r}) and has no stored "
            "waveform to rebuild from; re-register it"
        )
    codes = _encode_reference(runner, full.waveform)
    voices.save_voice(
        name=name,
        ref_codes_delayed=codes,
        waveform=full.waveform,
        sample_rate=CODEC_SAMPLE_RATE,
        ref_text=full.ref_text,
        speaker_description=full.meta.get("speaker_description", ""),
        consent=full.meta.get("consent", ""),
        model_path=runner.cfg.model_path,
        num_codebooks=runner.N,
    )
    registry.invalidate(name)
    return registry.get(name)


def add_voice_routes(
    app: FastAPI,
    runner: HiggsRunner,
    registry: voices.VoiceRegistry,
    *,
    cloning_supported: bool,
) -> None:
    """Mount the voice-management routes.

    ``cloning_supported=False`` still allows register/list/delete (they only
    need the codec, not the decode loop) but the engine cannot USE a voice --
    only the continuous-batching engine threads reference codes through prefill.
    The dense path then rejects a non-default ``voice`` outright instead of
    quietly synthesising in the wrong voice.
    """

    @app.post("/v1/audio/voices")
    async def register_voice(
        name: str = Form(...),
        audio_sample: UploadFile = File(...),
        ref_text: str = Form(""),
        speaker_description: str = Form(""),
        consent: str = Form(""),
    ):
        try:
            voices.safe_name(name)
            if not voices.disk_lru_enabled():
                existing = voices.list_voices()
                cap = voices.registration_capacity()
                if len(existing) >= cap and not voices.voice_path(name).exists():
                    raise voices.VoiceError(
                        f"voice limit reached ({len(existing)}/{cap}); "
                        "raise SPEAKER_MAX_UPLOADED or delete one"
                    )

            data = await audio_sample.read()
            wav, sr = voices.decode_audio(data, audio_sample.filename)
            voices.check_duration(wav, sr)

            # Store the sample at the codec's own rate so the file is canonical:
            # the waveform, the codes and the fingerprint all refer to 24 kHz.
            if sr != CODEC_SAMPLE_RATE:
                wav = torchaudio.functional.resample(wav, sr, CODEC_SAMPLE_RATE)
            wav = wav.contiguous()

            codes = _encode_reference(runner, wav)
            path = voices.save_voice(
                name=name,
                ref_codes_delayed=codes,
                waveform=wav,
                sample_rate=CODEC_SAMPLE_RATE,
                ref_text=ref_text,
                speaker_description=speaker_description,
                consent=consent,
                model_path=runner.cfg.model_path,
                num_codebooks=runner.N,
            )
            registry.invalidate(name)
        except voices.VoiceError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except HTTPException:
            raise
        except Exception as e:
            logger.exception("voice registration failed")
            raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}") from e

        meta = voices.read_meta(path)
        return {
            "name": meta.get("name", name),
            "file": str(path),
            "duration_s": float(meta.get("duration_s", "0") or 0),
            "num_ref_tokens": int(meta.get("num_ref_tokens", "0") or 0),
            "ref_text": meta.get("ref_text", ""),
            "codec_fingerprint": meta.get("codec_fingerprint", ""),
            "created_at": meta.get("created_at", ""),
            "usable_for_synthesis": cloning_supported,
        }

    @app.get("/v1/audio/voices")
    def list_registered_voices():
        return {"object": "list", "dir": str(voices.voices_dir()), "data": voices.list_voices()}

    @app.get("/v1/audio/voices/{name}")
    def get_voice(name: str):
        try:
            path = voices.voice_path(name)
        except voices.VoiceError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"unknown voice {name!r}")
        meta = voices.read_meta(path)
        return {"name": meta.get("name", name), "file": str(path), "bytes": path.stat().st_size, "metadata": meta}

    @app.delete("/v1/audio/voices/{name}")
    def remove_voice(name: str):
        try:
            ok = voices.delete_voice(name)
        except voices.VoiceError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        if not ok:
            raise HTTPException(status_code=404, detail=f"unknown voice {name!r}")
        registry.invalidate(name)
        return {"deleted": name}


__all__ = ["CODEC_SAMPLE_RATE", "add_voice_routes", "resolve_voice"]
