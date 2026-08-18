#!/usr/bin/env python3
"""Integration test: voices.py + LRU on a temp directory (no GPU/server)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import torch

from nano_higgs import voices
from nano_higgs.voice_lru import shared_disk_lru


class VoicesLRUIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmpdir.name)
        os.environ["SPEAKER_SAMPLES_DIR"] = str(self.dir)
        os.environ["HIGGS_VOICES_LRU_RAM"] = "4"
        os.environ["HIGGS_VOICES_LRU_DISK"] = "10"
        # Reset module-level disk LRU singleton between tests.
        import nano_higgs.voice_lru as voice_lru_mod

        voice_lru_mod._disk_lru = None
        voice_lru_mod._disk_lru_dir = None

    def tearDown(self) -> None:
        self._tmpdir.cleanup()
        for key in ("SPEAKER_SAMPLES_DIR", "HIGGS_VOICES_LRU_RAM", "HIGGS_VOICES_LRU_DISK"):
            os.environ.pop(key, None)

    def _save(self, name: str) -> None:
        codes = torch.zeros(8, 8, dtype=torch.int32)
        wav = torch.zeros(24000, dtype=torch.float32)
        voices.save_voice(
            name=name,
            ref_codes_delayed=codes,
            waveform=wav,
            sample_rate=24000,
            ref_text=f"ref for {name}",
        )

    def test_disk_lru_evicts_after_eleventh_registration(self) -> None:
        for i in range(12):
            self._save(f"speaker_{i:02d}")

        remaining = sorted(p.stem for p in self.dir.glob("*.safetensors"))
        self.assertEqual(len(remaining), 10)
        self.assertNotIn("speaker_00", remaining)
        self.assertNotIn("speaker_01", remaining)
        self.assertIn("speaker_11", remaining)

        stats = shared_disk_lru(self.dir).stats()
        self.assertEqual(stats.count, 10)
        self.assertEqual(stats.order[-1], "speaker_11")

    def test_ram_lru_evicts_in_registry(self) -> None:
        for i in range(6):
            self._save(f"ram_{i}")

        reg = voices.VoiceRegistry()
        for i in range(6):
            reg.get(f"ram_{i}")

        ram_stats = reg.stats()["ram_lru"]
        self.assertLessEqual(ram_stats["count"], 4)
        self.assertIn("ram_5", ram_stats["cached"])


if __name__ == "__main__":
    unittest.main()
