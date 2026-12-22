"""M6 acceptance: [V/E] test_alias and [E] test_resample_vs_scipy, plus filter and convolution parity."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.signal

from p01_phoneline import filters, quant, resample, synth
from p01_phoneline.demo_rates import tone_spectrum

BIN_HZ = 8000 / 4096   # resolution of tone_spectrum at 8 kHz


def test_alias():
    """Naive 48k -> 8k decimation of 5 kHz peaks at 3 kHz +- one bin; the filter cuts it by >= 40 dB."""
    tone = synth.sine(5000.0, 1.0, 48_000, amplitude=0.5)
    freqs, naive = tone_spectrum(resample.naive_decimate(tone, 6), 8000)
    _, filtered = tone_spectrum(resample.resample(tone, 1, 6), 8000)
    peak = int(np.argmax(np.abs(naive)))
    assert abs(freqs[peak] - 3000.0) <= BIN_HZ
    attenuation_db = 20 * np.log10(np.abs(naive[peak]) / np.abs(filtered[peak]))
    assert attenuation_db >= 40.0


@pytest.mark.parametrize("down", [3, 6])
def test_resample_vs_scipy(voice_48k, down):
    """Our Hann-windowed resampler agrees with scipy.signal.resample_poly to >= 40 dB SNR on speech."""
    ours = resample.resample(voice_48k, 1, down)
    reference = scipy.signal.resample_poly(voice_48k, 1, down)
    assert len(ours) == len(reference)
    assert quant.snr_db(reference, ours) >= 40.0


@pytest.mark.parametrize("up,down", [(1, 3), (2, 1), (3, 2), (160, 147)])
def test_kaiser_window_reproduces_scipy(up, down):
    """With SciPy's own window (Kaiser, beta 5) the result is the same to rounding error."""
    x = np.random.default_rng(0).standard_normal(997)
    reference = scipy.signal.resample_poly(x, up, down)
    assert np.max(np.abs(resample.resample(x, up, down, window="kaiser") - reference)) < 1e-12


@pytest.mark.parametrize("up,down", [(1, 6), (2, 1), (3, 2)])
def test_polyphase_equals_simple(up, down):
    x = np.random.default_rng(1).standard_normal(500)
    assert np.max(np.abs(resample.resample(x, up, down) - resample.resample_simple(x, up, down))) < 1e-12


def test_lowpass_matches_firwin():
    ours = filters.lowpass_taps(121, 4000.0, 48_000, "hann")
    assert np.max(np.abs(ours - scipy.signal.firwin(121, 4000.0, window="hann", fs=48_000))) < 1e-12


def test_convolution_three_ways():
    rng = np.random.default_rng(2)
    x, h = rng.standard_normal(3000), rng.standard_normal(61)
    reference = np.convolve(x, h)
    assert np.max(np.abs(filters.convolve_direct(x, h) - reference)) < 1e-10
    assert np.max(np.abs(filters.convolve_fft(x, h) - reference)) < 1e-10


def test_upsampling_does_not_restore_the_band(voice_16k):
    from p01_phoneline.demo_rates import band_energy_percent

    x = voice_16k[:32_768]
    round_trip = resample.resample_to(resample.resample_to(x, 16_000, 8000), 8000, 16_000)
    assert band_energy_percent(x, 16_000, 4000) > 10 * band_energy_percent(round_trip, 16_000, 4000)
