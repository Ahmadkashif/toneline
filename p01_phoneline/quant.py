"""Quantization, decibels, SNR, mu-law companding and bitrate arithmetic.

What it is:
  - quantize(x, bits): round each sample to one of 2**bits evenly spaced levels.
  - snr_db, peak_dbfs, rms_dbfs, set_peak_dbfs: how loud, and how clean.
  - mulaw_compress / mulaw_expand: the mu = 255 log curve.
  - mulaw_encode / mulaw_decode: compress, then the SAME 8-bit quantizer as
    linear8_encode, then expand. The curve is the only difference.
  - bitrate_kbps, entropy_bits, count_clipped.

Why it exists in a voice agent: telephony carries 8 bits per sample. Spread
evenly (linear 8-bit), quiet speech drowns in rounding noise; spread on a log
curve (mu-law, G.711) quiet speech keeps roughly constant relative precision.
Bitrate arithmetic answers "how many bytes per 20 ms frame?" and sizes every
websocket, buffer and bandwidth bill.

Tour stops: S3 (quantize, SNR, dBFS), S4 (bitrate), S12 (mu-law vs linear 8-bit).
"""
from __future__ import annotations

import numpy as np

MU_LAW_MU = 255           # G.711 (North America, Japan) uses mu = 255
CODEC_BITS = 8            # both linear8 and mu-law spend 8 bits per sample
CLIP_THRESHOLD = 0.999    # |x| at or above this counts as clipped
SILENCE_FLOOR_DB = -200.0


# [S3] uniform quantizer: 2**bits levels, step = 2 / 2**bits
def quantize_codes(x: np.ndarray, bits: int) -> np.ndarray:
    """Integer codes in [-2**(bits-1), 2**(bits-1) - 1], like int16 for bits=16."""
    levels_per_unit = 2 ** (bits - 1)          # 128 for 8 bits, 32768 for 16 bits
    codes = np.round(np.asarray(x, dtype=np.float64) * levels_per_unit)
    return np.clip(codes, -levels_per_unit, levels_per_unit - 1)


def quantize(x: np.ndarray, bits: int) -> np.ndarray:
    """Round to the nearest of 2**bits levels and map back to floats in [-1, 1)."""
    return quantize_codes(x, bits) / 2 ** (bits - 1)


def step_size(bits: int) -> float:
    """Delta = full range / number of levels = 2 / 2**bits."""
    return 2.0 / 2 ** bits


def largest_code_amplitude(bits: int) -> float:
    """The biggest positive level, 1 - Delta: a 'full-scale' sine that does not clip."""
    return 1.0 - step_size(bits)


def theoretical_snr_db(bits: int) -> float:
    """SNR of a full-scale sine after ideal quantization: 6.02 N + 1.76 dB."""
    return 20.0 * np.log10(2.0) * bits + 10.0 * np.log10(1.5)


# [S3] signal-to-noise ratio and level in decibels
def snr_db(reference: np.ndarray, test: np.ndarray) -> float:
    """10 log10( signal power / error power ). +inf when the two are identical."""
    reference = np.asarray(reference, dtype=np.float64)
    error = np.asarray(test, dtype=np.float64) - reference
    error_energy = float(np.sum(error ** 2))
    if error_energy == 0.0:
        return float("inf")
    return 10.0 * np.log10(float(np.sum(reference ** 2)) / error_energy)


def peak_dbfs(x: np.ndarray) -> float:
    """Peak level relative to full scale (1.0): 20 log10 max|x|. 0 dBFS = the ceiling."""
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    return 20.0 * np.log10(peak) if peak > 0 else SILENCE_FLOOR_DB


def rms_dbfs(x: np.ndarray) -> float:
    """RMS level relative to 1.0: 20 log10 sqrt(mean x^2). A full-scale sine reads -3.01."""
    rms = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))
    return 20.0 * np.log10(rms) if rms > 0 else SILENCE_FLOOR_DB


def set_peak_dbfs(x: np.ndarray, target_dbfs: float) -> np.ndarray:
    """Scale x so its peak sits at target_dbfs (-3 is loud, -30 is quiet)."""
    gain = 10.0 ** ((target_dbfs - peak_dbfs(x)) / 20.0)
    return np.asarray(x, dtype=np.float64) * gain


def count_clipped(x: np.ndarray, threshold: float = CLIP_THRESHOLD) -> int:
    """Samples pinned at the ceiling. A clean recording has (almost) none."""
    return int(np.sum(np.abs(x) >= threshold))


# [S12] mu-law companding curve
def mulaw_compress(x: np.ndarray, mu: int = MU_LAW_MU) -> np.ndarray:
    """y = sign(x) ln(1 + mu |x|) / ln(1 + mu): stretches quiet samples, squeezes loud ones."""
    x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    return np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)


def mulaw_expand(y: np.ndarray, mu: int = MU_LAW_MU) -> np.ndarray:
    """Inverse curve: x = sign(y) ((1 + mu)^|y| - 1) / mu."""
    y = np.asarray(y, dtype=np.float64)
    return np.sign(y) * ((1.0 + mu) ** np.abs(y) - 1.0) / mu


# [S12] 8-bit codecs: linear vs mu-law share the same quantizer
def linear8_encode(x: np.ndarray) -> np.ndarray:
    """Linear 8-bit: quantize x directly, store code + 128 as one unsigned byte."""
    return (quantize_codes(x, CODEC_BITS) + 128).astype(np.uint8)


def linear8_decode(codes: np.ndarray) -> np.ndarray:
    return (codes.astype(np.float64) - 128.0) / 128.0


def mulaw_encode(x: np.ndarray, mu: int = MU_LAW_MU) -> np.ndarray:
    """Textbook mu-law: compress with the log curve, THEN quantize to 8 bits."""
    return (quantize_codes(mulaw_compress(x, mu), CODEC_BITS) + 128).astype(np.uint8)


def mulaw_decode(codes: np.ndarray, mu: int = MU_LAW_MU) -> np.ndarray:
    """Undo the byte offset, then expand back to linear amplitude."""
    return mulaw_expand((codes.astype(np.float64) - 128.0) / 128.0, mu)


# [S4] bitrate arithmetic
def bitrate_kbps(sample_rate_hz: float, bits_per_sample: int, channels: int = 1) -> float:
    """samples/s x bits/sample x channels / 1000. 8000 x 8 x 1 = 64 kbps (G.711)."""
    return sample_rate_hz * bits_per_sample * channels / 1000.0


def entropy_bits(codes: np.ndarray, n_symbols: int = 256) -> float:
    """Empirical entropy H = -sum p log2 p of the byte histogram (bits per sample).

    A lower bound on the average bits a lossless coder needs per sample: if
    linear 8-bit speech uses only a few codes, its entropy is far below 8.
    """
    counts = np.bincount(np.asarray(codes, dtype=np.int64).ravel(), minlength=n_symbols)
    probabilities = counts[counts > 0] / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))
