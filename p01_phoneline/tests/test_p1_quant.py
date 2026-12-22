"""M2 acceptance: [V] test_quant_snr (within 0.5 dB of 6.02 N + 1.76), bitrate and frame arithmetic."""
from __future__ import annotations

import numpy as np
import pytest

from p01_phoneline import quant, synth
from p01_phoneline.frames import base64_chars, frame_bytes


@pytest.mark.parametrize("bits", [8, 10, 12, 14, 16])
def test_quant_snr(bits):
    """Full-scale sine (peak at the largest code) at 997 Hz, a non-commensurate frequency."""
    x = synth.sine(997.0, 1.0, 48_000, amplitude=quant.largest_code_amplitude(bits))
    measured = quant.snr_db(x, quant.quantize(x, bits))
    assert abs(measured - quant.theoretical_snr_db(bits)) < 0.5


def test_full_scale_trap_amplitude_one_clips():
    """A sine at exactly 1.0 clips at the top code and loses more than 0.5 dB at 8 bits."""
    x = synth.sine(997.0, 1.0, 48_000, amplitude=1.0)
    assert quant.theoretical_snr_db(8) - quant.snr_db(x, quant.quantize(x, 8)) > 0.5


def test_theoretical_formula_values():
    assert round(quant.theoretical_snr_db(16), 2) == 98.09
    assert round(quant.theoretical_snr_db(8), 2) == 49.93


def test_bitrate_table():
    assert quant.bitrate_kbps(8000, 8) == 64.0
    assert quant.bitrate_kbps(16_000, 16) == 256.0
    assert quant.bitrate_kbps(48_000, 16, 2) == 1536.0


def test_twenty_ms_frames():
    assert frame_bytes(8000, 20, 1) == 160
    assert base64_chars(160) == 216
    assert frame_bytes(16_000, 20, 2) == 640


def test_entropy_bounds():
    assert quant.entropy_bits(np.zeros(1000, dtype=np.uint8)) == 0.0
    assert abs(quant.entropy_bits(np.arange(256, dtype=np.uint8)) - 8.0) < 1e-12


def test_dbfs_of_full_scale_sine():
    x = synth.sine(997.0, 1.0, 48_000)
    assert abs(quant.rms_dbfs(x) + 3.01) < 0.01
    assert abs(quant.peak_dbfs(x)) < 0.01
