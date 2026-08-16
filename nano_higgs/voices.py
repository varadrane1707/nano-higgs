# SPDX-License-Identifier: Apache-2.0
"""Persistent voice profiles, stored one-per-file as ``.safetensors``.

A "voice" is a reference clip plus the derived codec codes the backbone
actually conditions on. Both go into a single file:

    ref_codes_delayed : [T, num_codebooks] int32   -- delay-encoded codec codes
    waveform          : [L] float32, 24 kHz mono   -- the reference sample

WHY BOTH, and not just the sample:
``ref_codes_delayed`` is the expensive artifact. Producing it needs an audio
decode plus a forward pass through the codec encoder, and it is the ONLY thing
``ContinuousEngine`` needs at admission time -- the codes are overlaid at the
``<|ref_audio|>`` placeholder positions during prefill. Persisting it means the
first request after a server restart costs the same as the thousandth: no
encoder pass, no warmup request needed. Storing only the waveform would push
that cost onto the first caller of every voice after every restart.

WHY KEEP THE WAVEFORM TOO:
The codes are only valid for the codec that produced them. ``codec_fingerprint``
records which one that was; on mismatch (checkpoint or codebook count changed)
the codes are stale, and the waveform lets the profile be re-derived instead of
either erroring or -- much worse -- silently conditioning on garbage. The file
stays portable across upgrades at the cost of a few hundred KB.

This is NOT a fine-tuned model checkpoint. It is reference conditioning data;
nothing here changes a single model weight.

Layout on disk (``SPEAKER_SAMPLES_DIR``, default ``~/.cache/nano-higgs/speakers``):

    <dir>/<name>.safetensors

Multi-replica note: a data-parallel deployment runs one worker process per
GPU (e.g. one pod per GPU in k8s), each with its own memory AND, unless
``HIGGS_VOICES_S3_BUCKET`` is set, its own local disk. Registration happens
on whichever replica your load balancer sends the request to, so the other
replicas have never heard of the new voice. Rather than broadcasting,
``VoiceRegistry`` lazily loads on cache miss and revalidates on mtime -- so a
sibling replica (or a fresh replica, or the same replica after a restart)
picks the voice up from the shared directory on first use. That only works
because the derived codes are IN the file; a waveform-only file would make
every replica pay the encode.

WHEN THERE IS NO SHARED FILESYSTEM (e.g. k8s Service load-balancing across
one-pod-per-GPU replicas with only local/ephemeral pod storage -- no NFS/EFS
mount): set ``HIGGS_VOICES_S3_BUCKET`` (and optionally
``HIGGS_VOICES_S3_PREFIX``, default ``nano-higgs/voices/``). ``save_voice``
then uploads the just-written file to S3 after the local atomic write, and a
cache miss in ``load_voice``/``VoiceRegistry.get`` downloads from S3 into the
local directory before giving up -- S3 becomes the cross-replica hop the
local directory can no longer provide. If the env var is unset, behavior is
unchanged: purely local, single-pod-visible, exactly as before.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

logger = logging.getLogger(__name__)

FORMAT_VERSION = "1"

# Bounds on what may be registered. Duration is checked against the decoded
# waveform, not the container header, so a mislabelled file cannot slip past.
MIN_DURATION_S = 1.0
MAX_DURATION_S = 30.0
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

# soundfile handles these in-process. Anything else (AAC/M4A/WebM/MP4) is
# transcoded by ffmpeg, which the image already ships.
_SOUNDFILE_EXTS = {".wav", ".wave", ".flac", ".ogg", ".oga", ".opus", ".mp3", ".aiff", ".aif", ".au", ".w64"}

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$")


class VoiceError(ValueError):
    """Caller-visible problem with a voice request (maps to HTTP 4xx)."""


def voices_dir() -> Path:
    """Where profiles live locally (also the download target for S3 pulls)."""
    raw = os.environ.get("SPEAKER_SAMPLES_DIR") or os.environ.get("HIGGS_VOICES_DIR")
    if not raw:
        raw = str(Path.home() / ".cache" / "nano-higgs" / "speakers")
    p = Path(raw)
    p.mkdir(parents=True, exist_ok=True)
    return p


def s3_bucket() -> str | None:
    return os.environ.get("HIGGS_VOICES_S3_BUCKET") or None


def _s3_prefix() -> str:
    prefix = os.environ.get("HIGGS_VOICES_S3_PREFIX", "nano-higgs/voices/")
    return prefix if prefix.endswith("/") else prefix + "/"


def _s3_key(name: str) -> str:
    return f"{_s3_prefix()}{name}.safetensors"


_s3_client_lock = threading.Lock()
_s3_client = None


def _s3():
    """Lazily-constructed, process-wide boto3 client. boto3 is only imported
    when S3 is actually configured, so a purely-local deployment has no new
    dependency."""
    global _s3_client
    if _s3_client is None:
        with _s3_client_lock:
            if _s3_client is None:
                import boto3

                _s3_client = boto3.client("s3")
    return _s3_client


def _s3_upload(name: str, local_path: Path) -> None:
    bucket = s3_bucket()
    if not bucket:
        return
    _s3().upload_file(str(local_path), bucket, _s3_key(name))


def _s3_download_if_missing(name: str) -> bool:
    """Pull ``<name>.safetensors`` from S3 into the local voices dir if it
    isn't there yet. Returns True if the voice is now present locally
    (whether it already was, or was just downloaded)."""
    dest = voices_dir() / f"{name}.safetensors"
    if dest.exists():
        return True
    bucket = s3_bucket()
    if not bucket:
        return False
    from botocore.exceptions import ClientError

    fd, tmp = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=str(dest.parent))
    os.close(fd)
    try:
        _s3().download_file(bucket, _s3_key(name), tmp)
    except ClientError as e:
        os.unlink(tmp)
        code = e.response.get("Error", {}).get("Code", "")
        if code in ("404", "NoSuchKey"):
            return False
        raise
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.replace(tmp, dest)
    return True


def _s3_exists(name: str) -> bool:
    bucket = s3_bucket()
    if not bucket:
        return False
    from botocore.exceptions import ClientError

    try:
        _s3().head_object(Bucket=bucket, Key=_s3_key(name))
        return True
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        if code in ("404", "NoSuchKey"):
            return False
        raise


def _s3_delete(name: str) -> None:
    bucket = s3_bucket()
    if not bucket:
        return
    from botocore.exceptions import ClientError

    try:
        _s3().delete_object(Bucket=bucket, Key=_s3_key(name))
    except ClientError:
        logger.exception("failed to delete voice %r from S3 (bucket=%s)", name, bucket)


def _s3_sync_all_to_local() -> None:
    """Pull every voice that exists in S3 but not locally, so
    ``list_voices()`` reflects what OTHER replicas registered too."""
    bucket = s3_bucket()
    if not bucket:
        return
    paginator = _s3().get_paginator("list_objects_v2")
    prefix = _s3_prefix()
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".safetensors"):
                continue
            name = key[len(prefix):-len(".safetensors")]
            try:
                _s3_download_if_missing(name)
            except Exception:
                logger.exception("failed to sync voice %r from S3", name)


def max_uploaded() -> int:
    try:
        return int(os.environ.get("SPEAKER_MAX_UPLOADED", "1000"))
    except ValueError:
        return 1000


def safe_name(name: str) -> str:
    """Validate a voice name that will become a FILENAME.

    Unvalidated names are a path-traversal write primitive here ("../../x"
    escapes the directory), so this is a whitelist rather than a sanitiser --
    a rejected name is better than a silently rewritten one.
    """
    name = (name or "").strip()
    if not _NAME_RE.match(name):
        raise VoiceError(
            f"invalid voice name {name!r}: must match {_NAME_RE.pattern} "
            "(letters/digits first, then letters, digits, dot, dash, underscore; max 63 chars)"
        )
    return name


def codec_fingerprint(*, model_path: str, num_codebooks: int, sample_rate: int) -> str:
    """Identity of the codec that produced a set of codes.

    Heuristic on purpose: it captures the knobs that change the code space
    (checkpoint identity, codebook count, rate). It cannot detect a
    same-named checkpoint whose weights were swapped underneath it.
    """
    return f"{Path(model_path).name}|n={num_codebooks}|sr={sample_rate}|v={FORMAT_VERSION}"


def decode_audio(data: bytes, filename: str | None = None) -> tuple[torch.Tensor, int]:
    """Bytes -> (mono float32 ``[L]`` in [-1, 1], sample_rate).

    soundfile in-process where it can; ffmpeg otherwise. ffmpeg is also the
    fallback when soundfile raises on a supported-looking extension, because
    browser-recorded ``.wav`` is quite often actually WebM/Opus.
    """
    if len(data) > MAX_UPLOAD_BYTES:
        raise VoiceError(f"audio is {len(data)} bytes; limit is {MAX_UPLOAD_BYTES} ({MAX_UPLOAD_BYTES // 1024 // 1024} MiB)")
    if not data:
        raise VoiceError("audio_sample is empty")

    ext = Path(filename or "").suffix.lower()

    if ext in _SOUNDFILE_EXTS or not ext:
        try:
            import io

            import soundfile as sf

            arr, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
            wav = torch.from_numpy(arr)
            if wav.ndim == 2:  # [L, C] -> mono
                wav = wav.mean(dim=-1)
            return wav.contiguous(), int(sr)
        except Exception:
            pass  # fall through to ffmpeg

    return _decode_with_ffmpeg(data, ext)


def _decode_with_ffmpeg(data: bytes, ext: str) -> tuple[torch.Tensor, int]:
    import io

    import soundfile as sf

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / f"in{ext or '.bin'}"
        src.write_bytes(data)
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(src),
             "-ac", "1", "-f", "wav", "-"],
            capture_output=True, timeout=120,
        )
        if proc.returncode != 0 or not proc.stdout:
            err = (proc.stderr or b"").decode("utf-8", "replace").strip()[:300]
            raise VoiceError(f"could not decode audio (ffmpeg): {err or 'unknown error'}")
        arr, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=False)
        wav = torch.from_numpy(arr)
        if wav.ndim == 2:
            wav = wav.mean(dim=-1)
        return wav.contiguous(), int(sr)


def check_duration(wav: torch.Tensor, sample_rate: int) -> float:
    dur = wav.numel() / float(sample_rate)
    if dur < MIN_DURATION_S:
        raise VoiceError(f"reference audio is {dur:.2f}s; minimum is {MIN_DURATION_S}s")
    if dur > MAX_DURATION_S:
        raise VoiceError(f"reference audio is {dur:.2f}s; maximum is {MAX_DURATION_S}s")
    return dur


@dataclass
class VoiceProfile:
    name: str
    ref_codes_delayed: torch.Tensor  # [T, N] int32/int64
    ref_text: str
    waveform: torch.Tensor | None
    sample_rate: int
    meta: dict
    path: Path
    mtime: float

    @property
    def num_ref_tokens(self) -> int:
        return int(self.ref_codes_delayed.shape[0])


def voice_path(name: str) -> Path:
    return voices_dir() / f"{safe_name(name)}.safetensors"


def save_voice(
    *,
    name: str,
    ref_codes_delayed: torch.Tensor,
    waveform: torch.Tensor,
    sample_rate: int,
    ref_text: str = "",
    speaker_description: str = "",
    consent: str = "",
    model_path: str = "",
    num_codebooks: int = 8,
) -> Path:
    """Write ``<name>.safetensors`` atomically.

    Atomic because sibling replicas lazily read this directory on cache miss
    (see module docstring): a torn file would be read as a real profile. The
    tmp file is created in the SAME directory so ``os.replace`` stays on one
    filesystem and is therefore actually atomic.
    """
    name = safe_name(name)
    dest = voice_path(name)

    tensors = {
        # int32 is ample -- codebook_size is 1026 -- and halves the file vs int64.
        "ref_codes_delayed": ref_codes_delayed.to(torch.int32).contiguous().cpu(),
        "waveform": waveform.to(torch.float32).contiguous().cpu(),
    }
    # safetensors metadata is str->str only; numbers are stringified.
    meta = {
        "format_version": FORMAT_VERSION,
        "name": name,
        "ref_text": ref_text or "",
        "speaker_description": speaker_description or "",
        "consent": consent or "",
        "sample_rate": str(int(sample_rate)),
        "num_codebooks": str(int(num_codebooks)),
        "num_ref_tokens": str(int(ref_codes_delayed.shape[0])),
        "duration_s": f"{waveform.numel() / float(sample_rate):.3f}",
        "codec_fingerprint": codec_fingerprint(
            model_path=model_path, num_codebooks=num_codebooks, sample_rate=sample_rate
        ),
        "model_path": model_path or "",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    fd, tmp = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=str(dest.parent))
    os.close(fd)
    try:
        save_file(tensors, tmp, metadata=meta)
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

    # Local write succeeded (and is already servable by THIS replica) before
    # this point, so a failure here is raised rather than swallowed -- the
    # caller needs to know sibling replicas will NOT see this voice, which is
    # exactly the bug this branch exists to fix.
    _s3_upload(name, dest)
    return dest


def read_meta(path: Path) -> dict:
    with safe_open(str(path), framework="pt") as f:
        return dict(f.metadata() or {})


def load_voice(name: str, *, want_waveform: bool = False) -> VoiceProfile:
    path = voice_path(name)
    if not path.exists():
        _s3_download_if_missing(name)
    if not path.exists():
        raise VoiceError(f"unknown voice {name!r}")
    mtime = path.stat().st_mtime
    with safe_open(str(path), framework="pt") as f:
        meta = dict(f.metadata() or {})
        keys = set(f.keys())
        if "ref_codes_delayed" not in keys:
            raise VoiceError(f"voice file {path} has no ref_codes_delayed tensor")
        codes = f.get_tensor("ref_codes_delayed")
        wav = f.get_tensor("waveform") if (want_waveform and "waveform" in keys) else None
    return VoiceProfile(
        name=safe_name(name),
        ref_codes_delayed=codes.to(torch.long),
        ref_text=meta.get("ref_text", ""),
        waveform=wav,
        sample_rate=int(meta.get("sample_rate", "24000")),
        meta=meta,
        path=path,
        mtime=mtime,
    )


def list_voices() -> list[dict]:
    _s3_sync_all_to_local()
    out = []
    for p in sorted(voices_dir().glob("*.safetensors")):
        try:
            meta = read_meta(p)
        except Exception as e:  # a half-written or foreign file must not 500 the list
            out.append({"name": p.stem, "error": f"unreadable: {type(e).__name__}"})
            continue
        out.append({
            "name": meta.get("name", p.stem),
            "ref_text": meta.get("ref_text", ""),
            "speaker_description": meta.get("speaker_description", ""),
            "duration_s": float(meta.get("duration_s", "0") or 0),
            "num_ref_tokens": int(meta.get("num_ref_tokens", "0") or 0),
            "created_at": meta.get("created_at", ""),
            "codec_fingerprint": meta.get("codec_fingerprint", ""),
            "file": str(p),
            "bytes": p.stat().st_size,
        })
    return out


def delete_voice(name: str) -> bool:
    path = voice_path(name)
    existed_locally = path.exists()
    existed_remotely = (not existed_locally) and _s3_exists(name)
    if existed_locally:
        path.unlink()
    _s3_delete(name)  # so the voice doesn't reappear via _s3_sync_all_to_local on a sibling
    return existed_locally or existed_remotely


class VoiceRegistry:
    """Per-process cache over the shared voices directory.

    Lazy-loads on miss and revalidates by mtime, which is what lets one
    replica serve a voice another replica registered (see module docstring).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[str, VoiceProfile] = {}

    def get(self, name: str) -> VoiceProfile:
        name = safe_name(name)
        path = voice_path(name)
        if not path.exists():
            _s3_download_if_missing(name)
        if not path.exists():
            raise VoiceError(f"unknown voice {name!r}")
        mtime = path.stat().st_mtime
        with self._lock:
            hit = self._cache.get(name)
            if hit is not None and hit.mtime == mtime:
                return hit
        prof = load_voice(name)  # loaded outside the lock; last writer wins
        with self._lock:
            self._cache[name] = prof
        return prof

    def invalidate(self, name: str) -> None:
        with self._lock:
            self._cache.pop(name, None)

    def stats(self) -> dict:
        with self._lock:
            return {"cached": sorted(self._cache), "dir": str(voices_dir())}


__all__ = [
    "MAX_DURATION_S", "MAX_UPLOAD_BYTES", "MIN_DURATION_S",
    "VoiceError", "VoiceProfile", "VoiceRegistry",
    "check_duration", "codec_fingerprint", "decode_audio", "delete_voice",
    "list_voices", "load_voice", "max_uploaded", "read_meta", "safe_name",
    "save_voice", "s3_bucket", "voice_path", "voices_dir",
]
