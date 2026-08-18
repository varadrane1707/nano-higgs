# SPDX-License-Identifier: Apache-2.0
"""Persistent voice profiles, stored one-per-file as ``.safetensors``.

A "voice" is a reference clip plus the derived codec codes the backbone
actually conditions on. Both go into a single file:

    ref_codes_delayed : [T, num_codebooks] int32   -- delay-encoded codec codes
    waveform          : [L] float32, 24 kHz mono   -- the reference sample

Layout on disk (``SPEAKER_SAMPLES_DIR``, default ``~/.cache/nano-higgs/speakers``):

    <dir>/<name>.safetensors
    <dir>/.voice_lru.json          -- shared LRU index for multi-pod PVC

Multi-replica: mount the same PVC at ``SPEAKER_SAMPLES_DIR`` on every pod.
``VoiceRegistry`` keeps a small in-RAM LRU (``HIGGS_VOICES_LRU_RAM``, default 4)
and the shared directory keeps a larger on-disk LRU
(``HIGGS_VOICES_LRU_DISK``, default 10). Sibling pods pick up new profiles
lazily on first synthesis; the shared index coordinates eviction.

When there is no shared filesystem, set ``HIGGS_VOICES_S3_BUCKET`` (and
optionally ``HIGGS_VOICES_S3_PREFIX``, default ``nano-higgs/voices/``).
``save_voice`` uploads to S3 after the local atomic write, and a cache miss
downloads from S3 before giving up -- S3 becomes the cross-replica hop the
local directory can no longer provide.
"""

from __future__ import annotations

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

from nano_higgs.voice_lru import (
    MemoryLRUCache,
    disk_lru_enabled,
    max_disk_voices,
    max_ram_voices,
    register_disk_evict_listener,
    shared_disk_lru,
    unregister_disk_evict_listener,
)

logger = logging.getLogger(__name__)

FORMAT_VERSION = "1"

MIN_DURATION_S = 1.0
MAX_DURATION_S = 30.0
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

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
    """Hard registration cap when disk LRU is disabled."""
    try:
        return int(os.environ.get("SPEAKER_MAX_UPLOADED", "1000"))
    except ValueError:
        return 1000


def registration_capacity() -> int:
    """Effective max distinct voices before registration is rejected."""
    if disk_lru_enabled():
        return max_disk_voices()
    return max_uploaded()


def safe_name(name: str) -> str:
    name = (name or "").strip()
    if not _NAME_RE.match(name):
        raise VoiceError(
            f"invalid voice name {name!r}: must match {_NAME_RE.pattern} "
            "(letters/digits first, then letters, digits, dot, dash, underscore; max 63 chars)"
        )
    return name


def codec_fingerprint(*, model_path: str, num_codebooks: int, sample_rate: int) -> str:
    return f"{Path(model_path).name}|n={num_codebooks}|sr={sample_rate}|v={FORMAT_VERSION}"


def decode_audio(data: bytes, filename: str | None = None) -> tuple[torch.Tensor, int]:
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
            if wav.ndim == 2:
                wav = wav.mean(dim=-1)
            return wav.contiguous(), int(sr)
        except Exception:
            pass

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
    ref_codes_delayed: torch.Tensor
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


def _disk_lru():
    lru = shared_disk_lru(voices_dir())
    lru.reconcile()
    return lru


def _on_disk_lru_evict(name: str) -> None:
    _s3_delete(name)


register_disk_evict_listener(_on_disk_lru_evict)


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
    name = safe_name(name)
    dest = voice_path(name)

    tensors = {
        "ref_codes_delayed": ref_codes_delayed.to(torch.int32).contiguous().cpu(),
        "waveform": waveform.to(torch.float32).contiguous().cpu(),
    }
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

    # Local write succeeded before cross-replica propagation; S3 upload failures
    # must surface so callers know sibling replicas will not see this voice.
    _s3_upload(name, dest)

    if disk_lru_enabled():
        lru = _disk_lru()
        lru.touch(name)
        lru.evict_if_needed(protect=name)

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
    prof = VoiceProfile(
        name=safe_name(name),
        ref_codes_delayed=codes.to(torch.long),
        ref_text=meta.get("ref_text", ""),
        waveform=wav,
        sample_rate=int(meta.get("sample_rate", "24000")),
        meta=meta,
        path=path,
        mtime=mtime,
    )
    if disk_lru_enabled():
        _disk_lru().touch(name)
    return prof


def list_voices() -> list[dict]:
    _s3_sync_all_to_local()
    if disk_lru_enabled():
        _disk_lru().reconcile()
    out = []
    for p in sorted(voices_dir().glob("*.safetensors")):
        try:
            meta = read_meta(p)
        except Exception as e:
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
    _s3_delete(name)
    if disk_lru_enabled():
        _disk_lru().remove(safe_name(name))
    return existed_locally or existed_remotely


class VoiceRegistry:
    """Per-process RAM LRU over profiles on the shared voices directory."""

    def __init__(self) -> None:
        self._load_lock = threading.Lock()
        self._memory = MemoryLRUCache(max_ram_voices())
        register_disk_evict_listener(self.invalidate)

    def get(self, name: str) -> VoiceProfile:
        name = safe_name(name)
        path = voice_path(name)
        if not path.exists():
            _s3_download_if_missing(name)
        if not path.exists():
            raise VoiceError(f"unknown voice {name!r}")
        mtime = path.stat().st_mtime

        hit = self._memory.get(name)
        if hit is not None and hit.mtime == mtime:
            if disk_lru_enabled():
                _disk_lru().touch(name)
            return hit

        with self._load_lock:
            hit = self._memory.get(name)
            if hit is not None and hit.mtime == mtime:
                if disk_lru_enabled():
                    _disk_lru().touch(name)
                return hit

            prof = load_voice(name)

        self._memory.put(name, prof)
        return prof

    def invalidate(self, name: str) -> None:
        self._memory.pop(safe_name(name))

    def stats(self) -> dict:
        disk = _disk_lru().stats() if disk_lru_enabled() else None
        return {
            "dir": str(voices_dir()),
            "ram_lru": self._memory.stats(),
            "disk_lru": None if disk is None else {
                "max_size": disk.max_size,
                "count": disk.count,
                "order": disk.order,
            },
        }

    def close(self) -> None:
        unregister_disk_evict_listener(self.invalidate)


__all__ = [
    "MAX_DURATION_S", "MAX_UPLOAD_BYTES", "MIN_DURATION_S",
    "VoiceError", "VoiceProfile", "VoiceRegistry",
    "check_duration", "codec_fingerprint", "decode_audio", "delete_voice",
    "disk_lru_enabled", "list_voices", "load_voice", "max_disk_voices", "max_ram_voices",
    "max_uploaded", "read_meta", "registration_capacity", "safe_name",
    "save_voice", "s3_bucket", "voice_path", "voices_dir",
]
