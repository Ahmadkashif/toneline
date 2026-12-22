"""Sample-rate conversion: the naive way (aliases) and the proper way (filter first).

What it is:
  - naive_decimate: keep every M-th sample. Fast and wrong for real audio.
  - resample_simple: upsample by L (insert zeros), low-pass, downsample by M.
    Easiest to read; it computes every sample and then throws most away.
  - resample: the same numbers, computed polyphase-style (only the output
    samples we keep, only the taps that meet a non-zero input).
  - resample_to: picks L and M from two sample rates (48000 -> 8000 is 1/6).

Why it exists in a voice agent: a 48 kHz microphone, a 16 kHz ASR model, a
24 kHz TTS voice and an 8 kHz phone line all meet inside one agent. Python
3.13 removed `audioop.ratecv`, so older Twilio bots must replace it; P5, P13
and P18 import this module instead. Skipping the low-pass folds sibilants
and tones above the new Nyquist back into the speech band (aliasing).

Tour stops: S9 (naive decimation and aliasing), S11 (proper resampling).
"""
from __future__ import annotations

from math import gcd

import numpy as np

from p01_phoneline.filters import filter_same, lowpass_taps

TAPS_PER_RATE = 20  # filter length = 20 * max(L, M) + 1 taps, same as SciPy's resample_poly


def default_num_taps(up: int, down: int) -> int:
    return TAPS_PER_RATE * max(up, down) + 1


# [S9] naive decimation: keep every M-th sample, no filter
def naive_decimate(x: np.ndarray, factor: int) -> np.ndarray:
    """Keep samples 0, M, 2M, ... Anything above the new Nyquist aliases."""
    return np.asarray(x)[::factor].copy()


def upsample_zeros(x: np.ndarray, factor: int) -> np.ndarray:
    """Insert factor - 1 zeros between samples (raises the rate, makes spectral images)."""
    stuffed = np.zeros(len(x) * factor)
    stuffed[::factor] = x
    return stuffed


def design_resampling_filter(up: int, down: int, num_taps: int | None = None,
                             window: str = "hann") -> np.ndarray:
    """Low-pass at the LOWER of the two Nyquist frequencies, gain L.

    At the upsampled rate L * fs, the old Nyquist sits at 1 / (2L) cycles per
    sample and the new one at 1 / (2M); we cut at the smaller. The gain L puts
    back the energy that the inserted zeros diluted.
    """
    num_taps = num_taps or default_num_taps(up, down)
    cutoff_cycles = 0.5 / max(up, down)
    return up * lowpass_taps(num_taps, cutoff_cycles, 1.0, window)


# [S11] proper resampling, the readable way: up, filter, down
def resample_simple(x: np.ndarray, up: int, down: int, num_taps: int | None = None,
                    window: str = "hann") -> np.ndarray:
    """Upsample by L, low-pass, keep every M-th sample. Output length ceil(N L / M)."""
    taps = design_resampling_filter(up, down, num_taps, window)
    stuffed = upsample_zeros(np.asarray(x, dtype=np.float64), up)
    filtered = filter_same(stuffed, taps)   # delay-compensated so samples line up
    return filtered[::down]


# [S11] the same result, computing only the outputs we keep (polyphase idea)
def resample(x: np.ndarray, up: int, down: int, num_taps: int | None = None,
             window: str = "hann", antialias: bool = True) -> np.ndarray:
    """Rational resampling by L / M, equal to resample_simple to ~1e-12.

    Output m sits at position t = m*M + delay in the zero-stuffed, filtered
    signal. Only every L-th stuffed sample is non-zero (input j sits at j*L),
    so y[m] = sum over j of x[j] * h[t - j*L]: one tap out of every L.
    """
    x = np.asarray(x, dtype=np.float64)
    if not antialias:
        return upsample_zeros(x, up)[::down] * up   # fault: no low-pass at all
    taps = design_resampling_filter(up, down, num_taps, window)
    delay = (len(taps) - 1) // 2
    n_out = -(-len(x) * up // down)                 # ceil(N * L / M)
    t = np.arange(n_out) * down + delay
    newest_input = t // up                          # last input sample that reaches output m
    first_tap = t - newest_input * up               # the tap that newest input meets
    pad = len(taps) + 1                             # zeros around x and after the taps, so an
    x_padded = np.concatenate([np.zeros(pad), x, np.zeros(pad)])   # index that runs off an end
    taps_padded = np.concatenate([taps, np.zeros(up)])            # simply reads a zero
    y = np.zeros(n_out)
    for step_back in range(-(-len(taps) // up)):    # ceil(K / L) older inputs
        j = newest_input - step_back
        tap = first_tap + step_back * up
        y += x_padded[j + pad] * taps_padded[tap]
    return y


def rational_factors(from_rate_hz: int, to_rate_hz: int) -> tuple[int, int]:
    """Reduce to_rate / from_rate to lowest terms: (16000, 48000) -> (3, 1)."""
    divisor = gcd(int(from_rate_hz), int(to_rate_hz))
    return int(to_rate_hz) // divisor, int(from_rate_hz) // divisor


def resample_to(x: np.ndarray, from_rate_hz: int, to_rate_hz: int, **kwargs) -> np.ndarray:
    """Resample between two sample rates (keyword args go to resample())."""
    if from_rate_hz == to_rate_hz:
        return np.asarray(x, dtype=np.float64).copy()
    up, down = rational_factors(from_rate_hz, to_rate_hz)
    return resample(x, up, down, **kwargs)
