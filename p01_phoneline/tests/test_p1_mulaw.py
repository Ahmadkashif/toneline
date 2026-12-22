"""M7 acceptance: [E] test_mulaw (monotonic; >= 10 dB better than linear 8-bit at -30 dBFS speech),
G.711 bit-exactness against ffmpeg (stretch), and Twilio frame packing."""
from __future__ import annotations

import base64
import shutil
import subprocess

import numpy as np
import pytest

from p01_phoneline import io, quant
from p01_phoneline.demo_codec import codec_roundtrip
from p01_phoneline.frames import pack_media_messages, unpack_media_messages
from p01_phoneline.g711 import g711_ulaw_decode, g711_ulaw_encode


def test_mulaw(voice_8k):
    ramp = np.linspace(-1, 1, 20001)
    assert np.all(np.diff(quant.mulaw_decode(quant.mulaw_encode(ramp))) >= 0)
    quiet = quant.set_peak_dbfs(voice_8k, -30.0)
    mulaw_snr = quant.snr_db(quiet, quant.mulaw_decode(quant.mulaw_encode(quiet)))
    linear_snr = quant.snr_db(quiet, quant.linear8_decode(quant.linear8_encode(quiet)))
    assert mulaw_snr - linear_snr >= 10.0


def test_g711_also_beats_linear_at_minus_30(voice_8k):
    quiet = quant.set_peak_dbfs(voice_8k, -30.0)
    g711_snr = quant.snr_db(quiet, codec_roundtrip(quiet, "g711")[1])
    linear_snr = quant.snr_db(quiet, codec_roundtrip(quiet, "linear8")[1])
    assert g711_snr - linear_snr >= 10.0


def test_compress_expand_are_inverses():
    x = np.linspace(-1, 1, 1001)
    assert np.max(np.abs(quant.mulaw_expand(quant.mulaw_compress(x)) - x)) < 1e-12


def test_g711_known_bytes():
    assert g711_ulaw_encode(np.array([0], dtype=np.int16))[0] == 0xFF
    assert int(g711_ulaw_decode(np.array([0x80], dtype=np.uint8))[0]) == 32124
    assert int(g711_ulaw_decode(np.array([0x00], dtype=np.uint8))[0]) == -32124
    assert len(np.unique(g711_ulaw_decode(np.arange(256, dtype=np.uint8)))) == 255  # +0 and -0 coincide


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_g711_matches_ffmpeg(tmp_path):
    every_value = np.arange(-32768, 32768).astype("<i2")
    every_value.tofile(tmp_path / "all.raw")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "s16le", "-ar", "8000",
                    "-ac", "1", "-i", str(tmp_path / "all.raw"), "-c:a", "pcm_mulaw", "-f", "mulaw",
                    str(tmp_path / "all.ul")], check=True)
    theirs = np.fromfile(tmp_path / "all.ul", dtype=np.uint8)
    assert np.array_equal(g711_ulaw_encode(every_value), theirs)


def test_frames_roundtrip(voice_8k):
    payload = g711_ulaw_encode(io.float_to_int16(voice_8k)).tobytes()
    messages = pack_media_messages(payload)
    assert all(len(m["media"]["payload"]) == 216 for m in messages)
    assert all(len(base64.b64decode(m["media"]["payload"])) == 160 for m in messages)
    assert messages[1]["media"]["timestamp"] == "20"
    assert unpack_media_messages(messages)[: len(payload)] == payload
