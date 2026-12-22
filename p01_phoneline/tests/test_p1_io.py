"""M1 acceptance: [V] test_wav_roundtrip (int16 write-then-read is bit-exact), plus soundfile parity."""
from __future__ import annotations

import numpy as np
import soundfile

from p01_phoneline import io


def test_wav_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    codes = rng.integers(-32768, 32768, size=48_000).astype(np.int16)
    codes[:2] = [-32768, 32767]                       # include both extremes
    path = io.write_wav(tmp_path / "codes.wav", codes, 48_000)
    back, rate_hz = io.read_wav_int16(path)
    assert rate_hz == 48_000
    assert np.array_equal(back, codes)


def test_float_roundtrip_every_code():
    every_code = np.arange(-32768, 32768).astype(np.int16)
    assert np.array_equal(io.float_to_int16(io.int16_to_float(every_code)), every_code)


def test_reader_matches_soundfile(tmp_path):
    rng = np.random.default_rng(1)
    x = 0.5 * rng.standard_normal(8000).clip(-1.9, 1.9)
    path = io.write_wav(tmp_path / "noise.wav", x, 16_000)
    ours, _ = io.read_wav(path)
    theirs, _ = soundfile.read(str(path), dtype="float32")
    assert np.array_equal(ours, theirs)


def test_clip_saturates_and_no_clip_wraps():
    assert int(io.float_to_int16(np.array([1.0]))[0]) == 32767
    assert int(io.float_to_int16(np.array([1.0]), clip=False)[0]) == -32768


def test_stereo_is_interleaved(tmp_path):
    stereo = np.stack([np.full(10, 0.5), np.full(10, -0.25)], axis=1)
    path = io.write_wav(tmp_path / "stereo.wav", stereo, 8000)
    back, _ = io.read_wav(path)
    assert back.shape == (10, 2)
    assert np.allclose(back[:, 0], 0.5) and np.allclose(back[:, 1], -0.25)
