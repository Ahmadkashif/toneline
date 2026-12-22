"""M3/M4 acceptance: Fourier matrix orthogonality, DFT and FFT parity, ifft round trip, Parseval, peak bin."""
from __future__ import annotations

import numpy as np
import pytest

from p01_phoneline import fourier, synth
from p01_phoneline.windows import hann


def test_fourier_matrix_orthogonal():
    n_points = 64
    F = fourier.fourier_matrix(n_points)
    assert np.max(np.abs(F.conj().T @ F - n_points * np.eye(n_points))) < 1e-9


def test_dft_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(256) + 1j * rng.standard_normal(256)
    assert np.max(np.abs(fourier.dft(x) - np.fft.fft(x))) < 1e-9


@pytest.mark.parametrize("power", range(1, 15))
def test_fft_matches_numpy(power):
    rng = np.random.default_rng(power)
    x = rng.standard_normal(2 ** power) + 1j * rng.standard_normal(2 ** power)
    reference = np.fft.fft(x)
    assert np.max(np.abs(fourier.fft(x) - reference)) / np.max(np.abs(reference)) < 1e-10


def test_ifft_roundtrip():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(1024) + 1j * rng.standard_normal(1024)
    assert np.max(np.abs(fourier.ifft(fourier.fft(x)) - x)) < 1e-12
    assert np.max(np.abs(fourier.idft(fourier.dft(x[:128])) - x[:128])) < 1e-12


def test_parseval():
    rng = np.random.default_rng(3)
    for n_points in (64, 100, 512):
        time_energy, freq_energy = fourier.parseval_energies(rng.standard_normal(n_points))
        assert abs(time_energy - freq_energy) < 1e-9 * time_energy


def test_peak_bin():
    """A 1 kHz tone at 16 kHz with n_fft = 400 peaks at bin 25 (40 Hz per bin)."""
    x = synth.sine(1000.0, 0.025, 16_000)
    spectrum = np.abs(fourier.dft(x * hann(400))[:201])
    assert int(np.argmax(spectrum)) == 25
    assert fourier.bin_freqs(400, 16_000)[25] == 1000.0


def test_fft_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        fourier.fft(np.ones(400))


def test_fft_trace_gives_same_answer():
    lines: list[str] = []
    traced = fourier.fft_trace(np.array([1.0, 2.0, 3.0, 4.0]), lines=lines)
    assert np.allclose(traced, [10, -2 + 2j, -2, -2 - 2j])
    assert len(lines) > 5


def test_fft_works_on_a_stack_of_frames():
    rng = np.random.default_rng(4)
    frames = rng.standard_normal((7, 512))
    assert np.allclose(fourier.fft(frames), np.fft.fft(frames, axis=-1))
