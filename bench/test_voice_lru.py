#!/usr/bin/env python3
"""Unit tests for shared disk + RAM voice LRU (no GPU/model required)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from nano_higgs.voice_lru import MemoryLRUCache, SharedDiskLRU


class MemoryLRUTest(unittest.TestCase):
    def test_evicts_oldest(self) -> None:
        cache = MemoryLRUCache(max_size=2)
        cache.put("a", 1)
        cache.put("b", 2)
        evicted = cache.put("c", 3)
        self.assertEqual(evicted, ["a"])
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("b"), 2)
        self.assertEqual(cache.get("c"), 3)

    def test_touch_moves_to_mru(self) -> None:
        cache = MemoryLRUCache(max_size=2)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertEqual(cache.get("a"), 1)
        evicted = cache.put("c", 3)
        self.assertEqual(evicted, ["b"])


class SharedDiskLRUTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmpdir.name)
        os.environ["HIGGS_VOICES_LRU_DISK"] = "3"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()
        os.environ.pop("HIGGS_VOICES_LRU_DISK", None)

    def _touch_file(self, name: str) -> None:
        (self.dir / f"{name}.safetensors").write_bytes(b"fake")

    def test_evicts_oldest_on_disk(self) -> None:
        lru = SharedDiskLRU(self.dir)
        for name in ("v1", "v2", "v3", "v4"):
            self._touch_file(name)
            lru.touch(name)
        evicted = lru.evict_if_needed(protect="v4")
        self.assertEqual(evicted, ["v1"])
        self.assertFalse((self.dir / "v1.safetensors").exists())
        self.assertTrue((self.dir / "v4.safetensors").exists())
        stats = lru.stats()
        self.assertEqual(stats.count, 3)
        self.assertEqual(stats.order, ["v2", "v3", "v4"])

    def test_reconcile_picks_up_untracked_files(self) -> None:
        self._touch_file("legacy")
        lru = SharedDiskLRU(self.dir)
        order = lru.reconcile()
        self.assertIn("legacy", order)

    def test_remove_updates_index(self) -> None:
        lru = SharedDiskLRU(self.dir)
        self._touch_file("gone")
        lru.touch("gone")
        lru.remove("gone")
        stats = lru.stats()
        self.assertNotIn("gone", stats.order)


if __name__ == "__main__":
    unittest.main()
