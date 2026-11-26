import os
import tempfile
import unittest
from pathlib import Path

from voice_management import (
    clamp_temperature,
    delete_voice_file,
    is_probe_text,
    make_voice_cache_entry,
    normalize_voice_id,
    speaker_wav_path,
    voice_cache_is_valid,
    wav_mtime,
)


class VoiceManagementTest(unittest.TestCase):
    def test_deletes_uploaded_voice(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            voice = Path(temp_dir) / "sample.wav"
            voice.write_bytes(b"wav")

            removed = delete_voice_file(temp_dir, "sample.wav")

            self.assertEqual(removed, voice)
            self.assertFalse(voice.exists())

    def test_rejects_path_traversal(self):
        with self.assertRaises(ValueError):
            normalize_voice_id("../sample")

    def test_restored_wav_invalidates_fallback_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            entry = make_voice_cache_entry(object(), None, None, fallback=True)
            self.assertTrue(voice_cache_is_valid(entry, temp_dir, "kaidan"))
            speaker_wav_path(temp_dir, "kaidan").write_bytes(b"wav")
            self.assertFalse(voice_cache_is_valid(entry, temp_dir, "kaidan"))

    def test_deleted_wav_invalidates_clone_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = speaker_wav_path(temp_dir, "kaidan")
            path.write_bytes(b"wav")
            entry = make_voice_cache_entry(object(), str(path), wav_mtime(path), fallback=False)
            self.assertTrue(voice_cache_is_valid(entry, temp_dir, "kaidan"))
            path.unlink()
            self.assertFalse(voice_cache_is_valid(entry, temp_dir, "kaidan"))

    def test_replaced_wav_invalidates_clone_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = speaker_wav_path(temp_dir, "kaidan")
            path.write_bytes(b"old")
            original_mtime = wav_mtime(path)
            entry = make_voice_cache_entry(object(), str(path), original_mtime, fallback=False)
            os.utime(path, (original_mtime + 5, original_mtime + 5))
            self.assertFalse(voice_cache_is_valid(entry, temp_dir, "kaidan"))

    def test_ping_is_a_probe(self):
        self.assertTrue(is_probe_text("ping"))
        self.assertTrue(is_probe_text("  PING  "))
        self.assertFalse(is_probe_text("ping me"))
        self.assertFalse(is_probe_text(""))

    def test_temperature_clamps_to_model_range(self):
        self.assertEqual(clamp_temperature(None), 0.7)
        self.assertEqual(clamp_temperature("nope"), 0.7)
        self.assertEqual(clamp_temperature(0.01), 0.1)
        self.assertEqual(clamp_temperature(9), 1.5)
        self.assertEqual(clamp_temperature(0.4), 0.4)


if __name__ == "__main__":
    unittest.main()
