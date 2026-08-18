# SPDX-License-Identifier: Apache-2.0
"""LRU tracking for voice profiles: in-process RAM + shared PVC directory.

The shared voices directory (``SPEAKER_SAMPLES_DIR`` / ``HIGGS_VOICES_DIR``) is
intended to be a Kubernetes PVC mounted into every replica. A small JSON index
(``.voice_lru.json``) records least-recently-used order so all pods agree on
which ``.safetensors`` files to drop when the on-disk cap is exceeded.

Env vars:
    HIGGS_VOICES_LRU_RAM   max decoded profiles kept in process memory (default 4)
    HIGGS_VOICES_LRU_DISK  max ``.safetensors`` files on the shared directory (default 10)
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

INDEX_VERSION = 1
INDEX_BASENAME = ".voice_lru.json"
LOCK_BASENAME = ".voice_lru.lock"

DiskEvictCallback = Callable[[str], None]

_disk_evict_listeners: list[DiskEvictCallback] = []


def max_ram_voices() -> int:
    try:
        return int(os.environ.get("HIGGS_VOICES_LRU_RAM", "4"))
    except ValueError:
        return 4


def max_disk_voices() -> int:
    try:
        return int(os.environ.get("HIGGS_VOICES_LRU_DISK", "10"))
    except ValueError:
        return 10


def disk_lru_enabled() -> bool:
    return max_disk_voices() > 0


def register_disk_evict_listener(cb: DiskEvictCallback) -> None:
    if cb not in _disk_evict_listeners:
        _disk_evict_listeners.append(cb)


def unregister_disk_evict_listener(cb: DiskEvictCallback) -> None:
    try:
        _disk_evict_listeners.remove(cb)
    except ValueError:
        pass


def _notify_disk_evict(name: str) -> None:
    for cb in list(_disk_evict_listeners):
        try:
            cb(name)
        except Exception:
            logger.exception("disk LRU evict listener failed for voice %r", name)


@dataclass(frozen=True)
class DiskLRUStats:
    max_size: int
    count: int
    order: list[str]


class SharedDiskLRU:
    """Cross-pod LRU index over ``<dir>/*.safetensors``."""

    def __init__(self, directory: Path) -> None:
        self._dir = directory
        self._index_path = directory / INDEX_BASENAME
        self._lock_path = directory / LOCK_BASENAME
        self._max_size = max_disk_voices()

    @property
    def max_size(self) -> int:
        return self._max_size

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        self._dir.mkdir(parents=True, exist_ok=True)
        with self._lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _read_order_unlocked(self) -> list[str]:
        if not self._index_path.exists():
            return []
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.warning("corrupt voice LRU index at %s; rebuilding", self._index_path)
            return []
        if raw.get("version") != INDEX_VERSION:
            return []
        order = raw.get("order")
        if not isinstance(order, list):
            return []
        return [str(x) for x in order if x]

    def _write_order_unlocked(self, order: list[str]) -> None:
        payload = {
            "version": INDEX_VERSION,
            "order": order,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        fd, tmp = tempfile.mkstemp(
            prefix=".voice_lru.",
            suffix=".tmp",
            dir=str(self._dir),
        )
        os.close(fd)
        tmp_path = Path(tmp)
        try:
            tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_path, self._index_path)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _scan_profiles_unlocked(self) -> list[str]:
        return sorted(
            p.stem
            for p in self._dir.glob("*.safetensors")
            if p.is_file()
        )

    def reconcile(self) -> list[str]:
        """Merge on-disk profiles into the index (oldest mtime first for newcomers)."""
        if self._max_size <= 0:
            return self._scan_profiles_unlocked()

        with self._exclusive():
            order = self._read_order_unlocked()
            known = set(order)
            newcomers: list[tuple[float, str]] = []
            for path in self._dir.glob("*.safetensors"):
                name = path.stem
                if name in known:
                    continue
                try:
                    newcomers.append((path.stat().st_mtime, name))
                except OSError:
                    continue
            newcomers.sort()
            order.extend(name for _, name in newcomers)
            # Drop stale names whose files disappeared.
            order = [n for n in order if (self._dir / f"{n}.safetensors").exists()]
            self._write_order_unlocked(order)
            return order

    def touch(self, name: str) -> None:
        """Mark ``name`` as most-recently used (shared across pods)."""
        if self._max_size <= 0:
            return
        with self._exclusive():
            order = self._read_order_unlocked()
            order = [n for n in order if n != name]
            order.append(name)
            if not (self._dir / f"{name}.safetensors").exists():
                # Registration may still be in progress on this pod; keep the slot.
                pass
            self._write_order_unlocked(order)

    def remove(self, name: str) -> None:
        if self._max_size <= 0:
            return
        with self._exclusive():
            order = self._read_order_unlocked()
            order = [n for n in order if n != name]
            self._write_order_unlocked(order)

    def evict_if_needed(self, *, protect: str | None = None) -> list[str]:
        """Drop oldest profiles until ``len(order) <= max_size``.

        Returns names evicted from disk in this call.
        """
        if self._max_size <= 0:
            return []

        evicted: list[str] = []
        with self._exclusive():
            order = self._read_order_unlocked()
            order = [n for n in order if (self._dir / f"{n}.safetensors").exists()]

            while len(order) > self._max_size:
                victim = None
                for candidate in order:
                    if candidate == protect:
                        continue
                    victim = candidate
                    break
                if victim is None:
                    break
                order.remove(victim)
                path = self._dir / f"{victim}.safetensors"
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    logger.exception("failed to unlink evicted voice %r", victim)
                evicted.append(victim)

            self._write_order_unlocked(order)

        for name in evicted:
            logger.info(
                "disk LRU evicted voice %r (cap=%d dir=%s)",
                name,
                self._max_size,
                self._dir,
            )
            _notify_disk_evict(name)
        return evicted

    def stats(self) -> DiskLRUStats:
        with self._exclusive():
            order = self._read_order_unlocked()
            order = [n for n in order if (self._dir / f"{n}.safetensors").exists()]
        return DiskLRUStats(max_size=self._max_size, count=len(order), order=order)


class MemoryLRUCache:
    """Thread-safe in-process LRU over loaded ``VoiceProfile`` objects."""

    def __init__(self, max_size: int | None = None) -> None:
        self._max_size = max_ram_voices() if max_size is None else max_size
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, object] = OrderedDict()

    @property
    def max_size(self) -> int:
        return self._max_size

    def get(self, name: str):
        with self._lock:
            if name not in self._cache:
                return None
            self._cache.move_to_end(name)
            return self._cache[name]

    def put(self, name: str, value) -> list[str]:
        """Insert/update and return RAM keys evicted by capacity."""
        evicted: list[str] = []
        with self._lock:
            if name in self._cache:
                del self._cache[name]
            self._cache[name] = value
            while self._max_size > 0 and len(self._cache) > self._max_size:
                evicted_name, _ = self._cache.popitem(last=False)
                evicted.append(evicted_name)
                logger.debug("RAM LRU evicted voice %r (cap=%d)", evicted_name, self._max_size)
        return evicted

    def pop(self, name: str) -> None:
        with self._lock:
            self._cache.pop(name, None)

    def stats(self) -> dict:
        with self._lock:
            return {
                "max_size": self._max_size,
                "count": len(self._cache),
                "cached": list(self._cache.keys()),
            }


_disk_lru: SharedDiskLRU | None = None
_disk_lru_dir: Path | None = None


def shared_disk_lru(directory: Path) -> SharedDiskLRU:
    global _disk_lru, _disk_lru_dir
    if _disk_lru is None or _disk_lru_dir != directory:
        _disk_lru = SharedDiskLRU(directory)
        _disk_lru_dir = directory
    return _disk_lru


__all__ = [
    "DiskLRUStats",
    "MemoryLRUCache",
    "SharedDiskLRU",
    "disk_lru_enabled",
    "max_disk_voices",
    "max_ram_voices",
    "register_disk_evict_listener",
    "shared_disk_lru",
    "unregister_disk_evict_listener",
]
