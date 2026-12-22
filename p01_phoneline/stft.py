"""The short-time Fourier transform: frames, windows, one DFT per frame, decibels.

What it is:
  - frame(x, frame_length, hop): a (n_frames x frame_length) view, no copy.
  - stft(x, n_fft, hop, ...): window each frame and take its DFT, giving a
    (n_fft/2 + 1) x n_frames complex matrix (librosa's layout).
  - spectrogram_db: power in decibels, clamped to an 80 dB range.
  - istft (stretch): overlap-add back to a waveform.
  - griffin_lim (stretch teaser): rebuild a waveform from magnitudes only.

Why it exists in a voice agent: speech changes every 10 to 50 ms, so one
spectrum of a whole utterance is useless; the STFT gives a spectrum every
10 ms. Whisper uses n_fft = 400 (25 ms) and hop = 160 (10 ms) at 16 kHz,
and every log-mel front end in P2 onward starts from this function.

Tour stops: S8 (framing, STFT, dB, parity), S15 (400-in-512 and Griffin-Lim).
"""
from __future__ import annotations

import numpy as np

from p01_phoneline.fourier import fft, fourier_rows, is_power_of_two
from p01_phoneline.windows import get_window, hann  # noqa: F401  (hann re-exported for P2)

DEFAULT_N_FFT = 400       # 25 ms at 16 kHz (Whisper)
DEFAULT_HOP = 160         # 10 ms at 16 kHz
DEFAULT_TOP_DB = 80.0
POWER_FLOOR = 1e-10       # avoid log(0) for digital silence
ENGINES = ("matrix", "fft", "numpy")


# [S8] framing with strides: frame i starts at sample i * hop
def frame(x: np.ndarray, frame_length: int, hop: int) -> np.ndarray:
    """Return a read-only (n_frames x frame_length) view of x.

    sliding_window_view makes every window of length frame_length (stride 1);
    taking every hop-th row keeps windows that start hop samples apart.
    No samples are copied: rows share memory with x.
    """
    if len(x) < frame_length:
        raise ValueError(f"signal ({len(x)} samples) is shorter than one frame ({frame_length})")
    windows = np.lib.stride_tricks.sliding_window_view(x, frame_length)
    return windows[::hop]


def padded_window(window: str, win_length: int, n_fft: int) -> np.ndarray:
    """A periodic window of win_length, zero-padded and centred to n_fft (librosa convention)."""
    taper = get_window(window, win_length, periodic=True)
    left = (n_fft - win_length) // 2
    padded = np.zeros(n_fft)
    padded[left:left + win_length] = taper
    return padded


def one_sided_spectra(frames: np.ndarray, n_fft: int, engine: str) -> np.ndarray:
    """DFT of every frame, keeping bins 0..n_fft/2. Returns (n_frames x n_bins)."""
    n_bins = n_fft // 2 + 1
    if engine == "matrix":
        # all frames at once: (frames x N) @ (N x bins) = one big matrix multiply
        return frames @ fourier_rows(0, n_bins, n_fft).T
    if engine == "fft":
        if not is_power_of_two(n_fft):
            raise ValueError(f"engine 'fft' needs a power-of-two n_fft (got {n_fft}); "
                             f"use --engine matrix, or --win-length {n_fft} --n-fft 512")
        return fft(frames)[:, :n_bins]
    if engine == "numpy":
        return np.fft.rfft(frames, n=n_fft, axis=-1)
    raise ValueError(f"unknown engine {engine!r}; choose one of {ENGINES}")


# [S8] the STFT
def stft(x: np.ndarray, n_fft: int = DEFAULT_N_FFT, hop: int = DEFAULT_HOP,
         win_length: int | None = None, window: str = "hann", center: bool = True,
         engine: str = "matrix") -> np.ndarray:
    """Complex STFT, shape (n_fft // 2 + 1, n_frames), like librosa.stft.

    center=True pads n_fft // 2 zeros on both ends so frame i is centred on
    sample i * hop (librosa >= 0.10 and torch.stft default; Whisper uses
    reflect padding instead, a detail P2 matches).
    """
    x = np.asarray(x, dtype=np.float64)
    win_length = win_length or n_fft
    if center:
        x = np.pad(x, n_fft // 2, mode="constant")
    frames = frame(x, n_fft, hop) * padded_window(window, win_length, n_fft)
    return one_sided_spectra(frames, n_fft, engine).T


def n_frames_for(n_samples: int, n_fft: int, hop: int, center: bool = True) -> int:
    """1 + floor((N_padded - n_fft) / hop); with centring this is 1 + floor(N / hop)."""
    padded_len = n_samples + 2 * (n_fft // 2) if center else n_samples
    return 1 + (padded_len - n_fft) // hop


# [S8] power in decibels, relative to the loudest cell, clamped to top_db
def spectrogram_db(spectrum: np.ndarray, top_db: float = DEFAULT_TOP_DB) -> np.ndarray:
    """10 log10(|S|^2 / max |S|^2), floored at -top_db. 0 dB is the loudest cell."""
    power = np.abs(spectrum) ** 2
    power_db = 10.0 * np.log10(np.maximum(power, POWER_FLOOR))
    power_db -= power_db.max()
    return np.maximum(power_db, -top_db)


# [S15] stretch: inverse STFT by weighted overlap-add
def istft(spectrum: np.ndarray, hop: int = DEFAULT_HOP, win_length: int | None = None,
          window: str = "hann", center: bool = True, length: int | None = None) -> np.ndarray:
    """Inverse of stft(): inverse-DFT each frame, window again, overlap-add, normalise."""
    n_fft = 2 * (spectrum.shape[0] - 1)
    win = padded_window(window, win_length or n_fft, n_fft)
    frames = np.fft.irfft(spectrum.T, n=n_fft, axis=-1) * win
    n_frames = frames.shape[0]
    out_len = n_fft + hop * (n_frames - 1)
    signal = np.zeros(out_len)
    weight = np.zeros(out_len)
    for i in range(n_frames):
        signal[i * hop:i * hop + n_fft] += frames[i]
        weight[i * hop:i * hop + n_fft] += win ** 2
    signal = signal / np.where(weight > 1e-10, weight, 1.0)
    if center:
        signal = signal[n_fft // 2:]
    return signal[:length] if length is not None else signal


# [S15] stretch teaser: Griffin-Lim phase recovery (lead-in to vocoders in P15)
def griffin_lim(magnitude: np.ndarray, n_iter: int = 32, hop: int = DEFAULT_HOP,
                win_length: int | None = None, length: int | None = None,
                seed: int = 0) -> tuple[np.ndarray, list[float]]:
    """Guess a phase, invert, re-analyse, keep the new phase, repeat.

    Returns the waveform and the spectral convergence after each iteration:
    || |STFT(x)| - M || / || M || (0 would be a perfect magnitude match).
    """
    rng = np.random.default_rng(seed)
    n_fft = 2 * (magnitude.shape[0] - 1)
    phase = np.exp(2j * np.pi * rng.random(magnitude.shape))
    convergence = []
    for _ in range(n_iter):
        waveform = istft(magnitude * phase, hop, win_length, length=length)
        rebuilt = stft(waveform, n_fft, hop, win_length, engine="numpy")
        rebuilt = rebuilt[:, :magnitude.shape[1]]
        convergence.append(float(np.linalg.norm(np.abs(rebuilt) - magnitude)
                                 / np.linalg.norm(magnitude)))
        phase = np.exp(1j * np.angle(rebuilt))
    return istft(magnitude * phase, hop, win_length, length=length), convergence
