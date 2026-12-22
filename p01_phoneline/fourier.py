"""The discrete Fourier transform three ways: a matrix, a recursion, and its inverse.

What it is:
  - fourier_matrix(N): the N x N matrix F[k, n] = exp(-2 pi i k n / N).
  - dft(x): X = F x, one dot product per frequency (O(N^2) work).
  - fft(x): the recursive radix-2 Cooley-Tukey FFT (O(N log N) work).
  - ifft(X): the inverse, x = (1/N) F^H X, computed with the FFT.
  - bin_freqs, parseval_energies and an fft_trace for tracing by hand.

Why it exists in a voice agent: every spectrogram, log-mel feature (Whisper,
P2), VAD, pitch tracker and neural codec starts with this transform. Knowing
that bin k sits at k * fs / N Hz, and why the FFT is fast, is the core of the
"walk me through an FFT" interview question.

Tour stops: S5 (matrix view, projections, Parseval), S6 (FFT recursion and timing).
"""
from __future__ import annotations

import numpy as np

DFT_BLOCK_ROWS = 1024  # build at most this many rows of F at once (memory cap)


# [S5] the Fourier matrix: row k is a complex sinusoid that turns k times
def fourier_matrix(n_points: int) -> np.ndarray:
    """F[k, n] = exp(-2 pi i k n / N) for k, n = 0..N-1."""
    k = np.arange(n_points)[:, None]   # column of frequencies
    n = np.arange(n_points)[None, :]   # row of time indices
    # k*n mod N gives the same angle (the exponential repeats every N)
    # and keeps the argument small, which keeps the cos/sin accurate.
    return np.exp(-2j * np.pi * ((k * n) % n_points) / n_points)


def fourier_rows(k_start: int, k_stop: int, n_points: int) -> np.ndarray:
    """Rows k_start..k_stop-1 of the Fourier matrix (same formula, fewer rows)."""
    k = np.arange(k_start, k_stop)[:, None]
    n = np.arange(n_points)[None, :]
    return np.exp(-2j * np.pi * ((k * n) % n_points) / n_points)


# [S5] the DFT as a matrix-vector product: X[k] = <row k of F, x>
def dft(x: np.ndarray) -> np.ndarray:
    """Naive DFT of a 1-D signal: X = F x, one dot product per frequency.

    Row k of F is multiplied by x element by element and summed, so the
    whole transform is N dot products of length N: N^2 multiplies. Rows are
    built in blocks of DFT_BLOCK_ROWS so a 16384-point DFT never needs the
    full 4 GB matrix in memory at once.
    """
    x = np.asarray(x, dtype=np.complex128)
    n_points = x.shape[-1]
    spectrum = np.empty(n_points, dtype=np.complex128)
    for k_start in range(0, n_points, DFT_BLOCK_ROWS):
        k_stop = min(k_start + DFT_BLOCK_ROWS, n_points)
        rows = fourier_rows(k_start, k_stop, n_points)
        spectrum[k_start:k_stop] = np.sum(rows * x, axis=1)   # each row dotted with x
    return spectrum


def idft(spectrum: np.ndarray) -> np.ndarray:
    """Inverse DFT by the conjugate transpose: x = (1/N) F^H X."""
    spectrum = np.asarray(spectrum, dtype=np.complex128)
    n_points = spectrum.shape[-1]
    return fourier_matrix(n_points).conj().T @ spectrum / n_points


def is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def next_power_of_two(n: int) -> int:
    """Smallest 2**p >= n (400 -> 512)."""
    return 1 << (int(n) - 1).bit_length()


# [S6] recursive radix-2 Cooley-Tukey FFT on the last axis
def fft(x: np.ndarray) -> np.ndarray:
    """FFT of length N = 2**p along the last axis (works on a stack of frames too).

    Split into even and odd samples, transform each half (two DFTs of size
    N/2), then combine with the twiddle factors W^k = exp(-2 pi i k / N):
        X[k]       = E[k] + W^k O[k]
        X[k + N/2] = E[k] - W^k O[k]        for k = 0 .. N/2 - 1
    """
    x = np.asarray(x, dtype=np.complex128)
    n_points = x.shape[-1]
    if n_points == 1:
        return x.copy()  # a 1-point DFT is the sample itself
    if n_points % 2 != 0:
        raise ValueError(f"radix-2 FFT needs a power-of-two length, got {n_points}; "
                         "zero-pad (next_power_of_two) or use dft()")
    even = fft(x[..., 0::2])  # samples 0, 2, 4, ...
    odd = fft(x[..., 1::2])   # samples 1, 3, 5, ...
    k = np.arange(n_points // 2)
    twiddled_odd = np.exp(-2j * np.pi * k / n_points) * odd
    # [S6] the butterfly: one add and one subtract per pair
    return np.concatenate([even + twiddled_odd, even - twiddled_odd], axis=-1)


def ifft(spectrum: np.ndarray) -> np.ndarray:
    """Inverse FFT using the conjugate trick: ifft(X) = conj(fft(conj(X))) / N."""
    spectrum = np.asarray(spectrum, dtype=np.complex128)
    n_points = spectrum.shape[-1]
    return np.conj(fft(np.conj(spectrum))) / n_points


# [S7] which frequency does bin k represent?
def bin_freqs(n_fft: int, sample_rate_hz: float, one_sided: bool = True) -> np.ndarray:
    """Centre frequency of each DFT bin in Hz: f_k = k * fs / N.

    One-sided keeps k = 0 .. N/2 (the rest mirror these for real signals).
    """
    n_bins = n_fft // 2 + 1 if one_sided else n_fft
    return np.arange(n_bins) * sample_rate_hz / n_fft


def parseval_energies(x: np.ndarray) -> tuple[float, float]:
    """Return (sum |x|^2, (1/N) sum |X|^2); Parseval says they are equal."""
    spectrum = fft(x) if is_power_of_two(len(x)) else dft(x)
    time_energy = float(np.sum(np.abs(x) ** 2))
    freq_energy = float(np.sum(np.abs(spectrum) ** 2) / len(x))
    return time_energy, freq_energy


def fft_trace(x: np.ndarray, depth: int = 0, lines: list[str] | None = None) -> np.ndarray:
    """Same algorithm as fft(), but records every split and butterfly as text.

    Used by `python -m p01_phoneline fft --trace ...` so you can check a
    hand trace of a size-4 or size-8 FFT line by line.
    """
    lines = [] if lines is None else lines
    x = np.asarray(x, dtype=np.complex128)
    pad = "  " * depth
    n_points = len(x)
    if n_points == 1:
        lines.append(f"{pad}N=1  X = x = {_fmt(x)}")
        return x.copy()
    lines.append(f"{pad}N={n_points}  x = {_fmt(x)}  -> even {_fmt(x[0::2])}, odd {_fmt(x[1::2])}")
    even = fft_trace(x[0::2], depth + 1, lines)
    odd = fft_trace(x[1::2], depth + 1, lines)
    twiddles = np.exp(-2j * np.pi * np.arange(n_points // 2) / n_points)
    result = np.concatenate([even + twiddles * odd, even - twiddles * odd])
    for k in range(n_points // 2):
        lines.append(f"{pad}  k={k}: W^{k}={_c(twiddles[k])}  E={_c(even[k])}  O={_c(odd[k])}"
                     f"  X[{k}]=E+W*O={_c(result[k])}  X[{k + n_points // 2}]=E-W*O="
                     f"{_c(result[k + n_points // 2])}")
    return result


def _c(z: complex) -> str:
    """Format a complex number compactly, hiding -0 and float dust."""
    real = 0.0 if abs(z.real) < 1e-12 else z.real
    imag = 0.0 if abs(z.imag) < 1e-12 else z.imag
    if imag == 0.0:
        return f"{real:g}"
    if real == 0.0:
        return f"{imag:g}i"
    sign = "+" if imag > 0 else "-"
    return f"({real:g}{sign}{abs(imag):g}i)"


def _fmt(values: np.ndarray) -> str:
    return "[" + ", ".join(_c(v) for v in values) + "]"
