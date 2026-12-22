"""FIR filters: windowed-sinc low-pass design, convolution two ways, frequency response.

What it is:
  - lowpass_taps: the ideal low-pass impulse response (a sinc), cut to a
    finite length and tapered by a window.
  - convolve_direct: y[n] = sum_k h[k] x[n - k], one shifted copy per tap.
  - convolve_fft: the same result via the convolution theorem
    (multiply spectra, transform back).
  - frequency_response: the filter's gain at each frequency = FFT of its taps.

Why it exists in a voice agent: you cannot downsample 48 kHz mic audio to the
16 kHz an ASR model wants, or to the 8 kHz a phone line carries, without first
removing everything above the new Nyquist frequency. That job is this filter.
The same convolution is also how P3 adds room echo and P13 simulates a phone.

Tour stops: S10 (design and convolution), S11 (used by the resampler).
"""
from __future__ import annotations

import numpy as np

from p01_phoneline.fourier import fft, ifft, next_power_of_two
from p01_phoneline.windows import get_window

DEFAULT_RESPONSE_POINTS = 8192  # FFT size used to sample a filter's response


# [S10] windowed-sinc low-pass design
def lowpass_taps(num_taps: int, cutoff_hz: float, sample_rate_hz: float,
                 window: str = "hann") -> np.ndarray:
    """Design a linear-phase low-pass FIR filter.

    The ideal low-pass with cutoff fc (in cycles per sample) has impulse
    response h[n] = 2 fc sinc(2 fc n), infinitely long. We keep num_taps
    samples centred on n = 0, multiply by a window to soften the cut, and
    scale so the taps sum to 1 (gain 1 at 0 Hz).
    """
    if num_taps % 2 == 0:
        raise ValueError("use an odd number of taps so the delay is a whole sample")
    cutoff_cycles = cutoff_hz / sample_rate_hz          # e.g. 4000 / 48000 = 0.0833
    n = np.arange(num_taps) - (num_taps - 1) / 2        # ..., -2, -1, 0, 1, 2, ...
    ideal = 2.0 * cutoff_cycles * np.sinc(2.0 * cutoff_cycles * n)  # np.sinc(t) = sin(pi t)/(pi t)
    taper = get_window(window, num_taps, periodic=False)
    taps = ideal * taper
    return taps / np.sum(taps)


def highpass_taps(num_taps: int, cutoff_hz: float, sample_rate_hz: float,
                  window: str = "hann") -> np.ndarray:
    """Spectral inversion: an impulse minus a low-pass is a high-pass."""
    taps = -lowpass_taps(num_taps, cutoff_hz, sample_rate_hz, window)
    taps[(num_taps - 1) // 2] += 1.0
    return taps


def bandpass_taps(num_taps: int, low_hz: float, high_hz: float, sample_rate_hz: float,
                  window: str = "hann") -> np.ndarray:
    """Band-pass as the difference of two low-passes (keeps low_hz..high_hz)."""
    return (lowpass_taps(num_taps, high_hz, sample_rate_hz, window)
            - lowpass_taps(num_taps, low_hz, sample_rate_hz, window))


# [S10] convolution = an FIR filter: add one scaled, shifted copy of x per tap
def convolve_direct(x: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Full linear convolution, length len(x) + len(taps) - 1 (same as np.convolve).

    y[n] = sum_k h[k] x[n - k]. The loop runs over the K taps (a few hundred);
    each step is one vectorized add over the whole signal, so cost is N * K.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.zeros(len(x) + len(taps) - 1)
    for k, h_k in enumerate(taps):
        y[k:k + len(x)] += h_k * x   # tap k delays x by k samples and scales it
    return y


# [S10] the convolution theorem: convolution in time = multiplication in frequency
def convolve_fft(x: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Same result as convolve_direct, via our FFT: y = IFFT(FFT(x) * FFT(h)).

    Zero-pad both to a power of two at least len(x) + len(h) - 1 long, so the
    FFT's circular convolution does not wrap the tail onto the start.
    """
    out_len = len(x) + len(taps) - 1
    n_fft = next_power_of_two(out_len)
    x_padded = np.zeros(n_fft)
    x_padded[:len(x)] = x
    h_padded = np.zeros(n_fft)
    h_padded[:len(taps)] = taps
    y = ifft(fft(x_padded) * fft(h_padded))
    return y.real[:out_len]


def filter_same(x: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Filter and remove the (K - 1) / 2 sample delay so output lines up with input."""
    delay = (len(taps) - 1) // 2
    return convolve_direct(x, taps)[delay:delay + len(x)]


# [S10] frequency response = FFT of the taps
def frequency_response(taps: np.ndarray, sample_rate_hz: float,
                       n_points: int = DEFAULT_RESPONSE_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Return (frequencies in Hz, complex gain) for 0 .. fs/2."""
    padded = np.zeros(n_points)
    padded[:len(taps)] = taps
    response = fft(padded)[: n_points // 2 + 1]
    freqs_hz = np.arange(n_points // 2 + 1) * sample_rate_hz / n_points
    return freqs_hz, response


def gain_db(response: np.ndarray, floor_db: float = -200.0) -> np.ndarray:
    """20 log10 |H|: 0 dB passes unchanged, -40 dB means 1/100 of the amplitude."""
    return np.maximum(20.0 * np.log10(np.abs(response) + 1e-300), floor_db)
