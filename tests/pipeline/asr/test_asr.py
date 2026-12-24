import io
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from click.testing import CliRunner

from underthesea.cli import main
from underthesea.pipeline import asr as asr_module
from underthesea.pipeline.asr import DEFAULT_MODEL, _load_audio, asr


class TestLoadAudio(unittest.TestCase):
    def test_int16_is_scaled(self):
        samples = _load_audio((16_000, np.array([0, 16384, -32768], dtype=np.int16)))
        self.assertEqual(samples.dtype, np.float32)
        self.assertEqual(samples.tolist(), [0.0, 0.5, -1.0])

    def test_stereo_is_downmixed(self):
        samples = _load_audio((16_000, np.array([[1.0, 0.0], [0.5, 0.5]])))
        self.assertEqual(samples.tolist(), [0.5, 0.5])

    def test_resample_preserves_duration_and_pitch(self):
        for rate in (8_000, 44_100, 48_000):
            with self.subTest(rate=rate):
                wave = np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
                samples = _load_audio((rate, wave))
                self.assertEqual(len(samples), 16_000)
                # one second of audio, so FFT bins are 1 Hz wide
                self.assertEqual(np.abs(np.fft.rfft(samples)).argmax(), 440)

    def test_read_file(self):
        import soundfile as sf

        buffer = io.BytesIO()
        sf.write(buffer, np.zeros(1600), 16_000, format="WAV")
        buffer.seek(0)
        self.assertEqual(len(_load_audio(buffer)), 1600)

    def test_invalid_audio(self):
        with self.assertRaises(ValueError):
            _load_audio((16_000, np.zeros((2, 2, 2))))
        with self.assertRaises(ValueError):
            _load_audio((16_000, np.zeros(4, dtype=np.uint8)))


class TestAsr(unittest.TestCase):
    def transcribe(self, seconds):
        recognizer = MagicMock(return_value={"text": " Xin chào. "})
        with patch.object(asr_module, "_load_recognizer", return_value=recognizer) as load:
            text = asr((16_000, np.zeros(seconds * 16_000)))
        return text, recognizer, load

    def test_short_audio(self):
        text, recognizer, load = self.transcribe(1)
        self.assertEqual(text, "Xin chào.")
        load.assert_called_once_with(DEFAULT_MODEL, None)
        kwargs = recognizer.call_args.kwargs
        self.assertFalse(kwargs["return_timestamps"])
        self.assertEqual(kwargs["generate_kwargs"]["language"], "vi")

    def test_long_audio_uses_timestamps(self):
        _, recognizer, _ = self.transcribe(31)
        self.assertTrue(recognizer.call_args.kwargs["return_timestamps"])

    def test_empty_audio(self):
        text, recognizer, _ = self.transcribe(0)
        self.assertEqual(text, "")
        recognizer.assert_not_called()

    def test_missing_dependency(self):
        asr_module._load_recognizer.cache_clear()
        with patch.dict(sys.modules, {"transformers": None}):
            with self.assertRaisesRegex(ImportError, r"underthesea\[voice-asr\]"):
                asr((16_000, np.zeros(16_000)))

    def test_cli(self):
        with patch.object(asr_module, "asr", return_value="Xin chào.") as mock_asr:
            result = CliRunner().invoke(main, ["asr", __file__, "--model", "m"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(result.output, "Xin chào.\n")
        mock_asr.assert_called_once_with(__file__, model="m")


if __name__ == "__main__":
    unittest.main()
