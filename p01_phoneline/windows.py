"""Window functions: rectangular, Hann, Hamming, Blackman and Kaiser.

What it is: short functions that return the taper you multiply a frame (STFT)
or an ideal impulse response (FIR design) by.

Why it exists in a voice agent: every spectrogram, log-mel feature and VAD
frame is a windowed chunk of audio. The window decides how much energy from a
loud frequency "leaks" into its neighbours, which decides whether a quiet
formant or a 3 kHz alias is visible at all.

Two flavours matter:
  - periodic (for spectra, the STFT default in librosa, SciPy and Whisper):
    w[n] = 0.5 - 0.5 cos(2 pi n / N), n = 0..N-1
  - symmetric (for FIR filter design): the same formula with N - 1 in the
    denominator, so the window is exactly symmetric about its centre tap.

Tour stops: S7 (leakage), S8 (STFT), S10 (filter design).
"""
from __future__ import annotations

import numpy as np

WINDOW_NAMES = ("rect", "hann", "hamming", "blackman", "kaiser")
KAISER_BETA = 5.0  # SciPy's resample_poly default


def _phase(length: int, periodic: bool) -> np.ndarray:
    """2 pi n / N for periodic windows, 2 pi n / (N - 1) for symmetric ones."""
    if length == 1:
        return np.zeros(1)
    denominator = length if periodic else length - 1
    return 2.0 * np.pi * np.arange(length) / denominator


# [S7] the Hann window: one raised cosine that falls to zero at the edges
def hann(length: int, periodic: bool = True) -> np.ndarray:
    """Hann window. Periodic by default (matches librosa, SciPy and torch.stft)."""
    return 0.5 - 0.5 * np.cos(_phase(length, periodic))


def hamming(length: int, periodic: bool = True) -> np.ndarray:
    """Hamming window: like Hann but does not reach zero (0.08 at the edges)."""
    return 0.54 - 0.46 * np.cos(_phase(length, periodic))


def blackman(length: int, periodic: bool = True) -> np.ndarray:
    """Blackman window: wider main lobe, much lower side lobes than Hann."""
    phase = _phase(length, periodic)
    return 0.42 - 0.5 * np.cos(phase) + 0.08 * np.cos(2.0 * phase)


def kaiser(length: int, beta: float = KAISER_BETA, periodic: bool = True) -> np.ndarray:
    """Kaiser window via the Bessel function I0 (np.i0). beta trades width for side lobes."""
    denominator = length if periodic else length - 1
    centred = 2.0 * np.arange(length) / max(denominator, 1) - 1.0
    return np.i0(beta * np.sqrt(np.clip(1.0 - centred ** 2, 0.0, None))) / np.i0(beta)


def get_window(name: str, length: int, periodic: bool = True) -> np.ndarray:
    """Look a window up by name. 'rect' means no taper at all (all ones)."""
    if name == "rect":
        return np.ones(length)
    if name == "hann":
        return hann(length, periodic)
    if name == "hamming":
        return hamming(length, periodic)
    if name == "blackman":
        return blackman(length, periodic)
    if name == "kaiser":
        return kaiser(length, KAISER_BETA, periodic)
    raise ValueError(f"unknown window {name!r}; choose one of {WINDOW_NAMES}")
