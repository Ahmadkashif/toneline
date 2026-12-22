"""Test signals: sine, linear chirp, square, white noise, a vowel, and a speech-like voice.

What it is: deterministic generators for every signal the tour needs. The
last one, `speechlike`, strings together fricatives (s, sh, f: shaped noise
up to 11 kHz) and vowels (a harmonic series at a gliding pitch, shaped by
formant peaks) at 48 kHz. It stands in for "your voice" until you record one.

Why it exists in a voice agent: you debug audio pipelines with signals whose
answer you already know. A 1 kHz tone must land in bin 25 at 16 kHz with
n_fft = 400; a 5 kHz tone decimated badly to 8 kHz must show up at 3 kHz.
A synthetic voice with real energy above 4 kHz makes aliasing audible.

Tour stop: S2.
"""
from __future__ import annotations

import numpy as np

from p01_phoneline.filters import bandpass_taps, convolve_direct
from p01_phoneline.quant import set_peak_dbfs

SPEECHLIKE_SEED = 7
SPEECHLIKE_PEAK_DBFS = -3.0
ROOM_NOISE_RMS = 3e-4          # about -70 dBFS: a quiet room, not digital zero
FADE_S = 0.02                  # 20 ms raised-cosine fade in and out per sound
FRICATIVE_TAPS = 255

# Formant frequencies in Hz (F1, F2, F3), rounded classic values for adult male vowels
# (Peterson and Barney, 1952). Formants are the resonances of the vocal tract.
VOWEL_FORMANTS_HZ = {
    "a": (730, 1090, 2440),
    "i": (270, 2290, 3010),
    "u": (300, 870, 2240),
    "e": (530, 1840, 2480),
    "o": (570, 840, 2410),
}
FORMANT_WIDTH_HZ = 90.0
# Fricative noise bands in Hz: "s" is high and bright, "sh" lower, "f" broad and weak.
FRICATIVE_BANDS_HZ = {"s": (4500, 11000), "sh": (2200, 7000), "f": (1500, 9000)}
FRICATIVE_GAIN = {"s": 0.45, "sh": 0.5, "f": 0.18}
# The script: (fricative or None, vowel, f0 start Hz, f0 end Hz)
SPEECHLIKE_SCRIPT = [("s", "a", 140, 125), ("sh", "i", 150, 130), (None, "o", 130, 115),
                     ("f", "e", 135, 120), ("s", "u", 125, 100)]


def time_axis(seconds: float, sample_rate_hz: int) -> np.ndarray:
    """Sample times t[n] = n / fs, for n = 0 .. round(seconds * fs) - 1."""
    return np.arange(int(round(seconds * sample_rate_hz))) / sample_rate_hz


# [S2] the basic shapes
def sine(freq_hz: float, seconds: float, sample_rate_hz: int, amplitude: float = 1.0,
         phase_rad: float = 0.0) -> np.ndarray:
    """x[n] = A sin(2 pi f n / fs + phase)."""
    t = time_axis(seconds, sample_rate_hz)
    return amplitude * np.sin(2.0 * np.pi * freq_hz * t + phase_rad)


def chirp(start_hz: float, stop_hz: float, seconds: float, sample_rate_hz: int,
          amplitude: float = 0.5) -> np.ndarray:
    """Linear chirp: frequency rises from start_hz to stop_hz at a constant rate.

    Phase is the running integral of frequency: 2 pi (f0 t + (f1 - f0) t^2 / (2 T)).
    """
    t = time_axis(seconds, sample_rate_hz)
    sweep_rate = (stop_hz - start_hz) / seconds
    return amplitude * np.sin(2.0 * np.pi * (start_hz * t + 0.5 * sweep_rate * t ** 2))


def square(freq_hz: float, seconds: float, sample_rate_hz: int,
           amplitude: float = 0.5) -> np.ndarray:
    """sign(sin): odd harmonics 3f, 5f, ... at 1/3, 1/5, ... (those above Nyquist alias)."""
    return amplitude * np.sign(sine(freq_hz, seconds, sample_rate_hz))


def white_noise(seconds: float, sample_rate_hz: int, rms: float = 0.1,
                seed: int = 0) -> np.ndarray:
    """Gaussian noise with a flat spectrum (equal power in every bin on average)."""
    rng = np.random.default_rng(seed)
    return rms * rng.standard_normal(int(round(seconds * sample_rate_hz)))


# [S2] a vowel = a pitch (f0) plus decaying harmonics
def vowel(f0_hz: float, seconds: float, sample_rate_hz: int, decay: float = 0.7,
          amplitude: float = 0.5) -> np.ndarray:
    """Harmonic k (frequency k f0) gets amplitude decay**(k - 1); stop below Nyquist."""
    t = time_axis(seconds, sample_rate_hz)
    signal = np.zeros_like(t)
    n_harmonics = int((sample_rate_hz / 2 - 1) // f0_hz)
    for k in range(1, n_harmonics + 1):
        signal += decay ** (k - 1) * np.sin(2.0 * np.pi * k * f0_hz * t)
    return amplitude * signal / np.max(np.abs(signal))


def raised_cosine_envelope(n_samples: int, sample_rate_hz: int, fade_s: float = FADE_S) -> np.ndarray:
    """1 in the middle, smooth half-cosine ramps at both ends (no clicks)."""
    envelope = np.ones(n_samples)
    n_fade = min(int(fade_s * sample_rate_hz), n_samples // 2)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(n_fade) / max(n_fade, 1))
    envelope[:n_fade] = ramp
    envelope[n_samples - n_fade:] = ramp[::-1]
    return envelope


def formant_gain(freqs_hz: np.ndarray, formants_hz: tuple[int, ...]) -> np.ndarray:
    """Spectral envelope: a bump at each formant, plus a gentle -6 dB/octave tilt."""
    bumps = sum(np.exp(-0.5 * ((freqs_hz - f) / FORMANT_WIDTH_HZ) ** 2) for f in formants_hz)
    tilt = 100.0 / np.maximum(freqs_hz, 100.0)
    return (0.05 + bumps) * tilt


def voiced_segment(vowel_name: str, f0_start_hz: float, f0_end_hz: float, seconds: float,
                   sample_rate_hz: int) -> np.ndarray:
    """A vowel with a gliding pitch: harmonics of f0(t), weighted by the formant envelope."""
    n_samples = int(round(seconds * sample_rate_hz))
    f0_hz = np.linspace(f0_start_hz, f0_end_hz, n_samples)
    phase = 2.0 * np.pi * np.cumsum(f0_hz) / sample_rate_hz   # integral of frequency
    signal = np.zeros(n_samples)
    n_harmonics = int(min(8000.0, sample_rate_hz / 2 - 1) // f0_start_hz)
    for k in range(1, n_harmonics + 1):
        weight = formant_gain(k * f0_hz, VOWEL_FORMANTS_HZ[vowel_name])
        signal += weight * np.sin(k * phase)
    return signal / np.max(np.abs(signal)) * raised_cosine_envelope(n_samples, sample_rate_hz)


def fricative_segment(name: str, seconds: float, sample_rate_hz: int,
                      rng: np.random.Generator) -> np.ndarray:
    """Band-limited noise: the hiss of s, sh or f."""
    n_samples = int(round(seconds * sample_rate_hz))
    low_hz, high_hz = FRICATIVE_BANDS_HZ[name]
    high_hz = min(high_hz, 0.45 * sample_rate_hz)
    taps = bandpass_taps(FRICATIVE_TAPS, low_hz, high_hz, sample_rate_hz)
    noise = rng.standard_normal(n_samples + len(taps))
    hiss = convolve_direct(noise, taps)[len(taps):len(taps) + n_samples]
    hiss = hiss / np.max(np.abs(hiss)) * FRICATIVE_GAIN[name]
    return hiss * raised_cosine_envelope(n_samples, sample_rate_hz)


# [S2] the stand-in voice: five syllables, "sa shi o fe su"
def speechlike(sample_rate_hz: int = 48_000, seed: int = SPEECHLIKE_SEED) -> np.ndarray:
    """About 3 s of speech-like audio with real energy from 100 Hz to 11 kHz."""
    rng = np.random.default_rng(seed)
    gap = np.zeros(int(0.06 * sample_rate_hz))
    pieces = [np.zeros(int(0.25 * sample_rate_hz))]
    for fricative, vowel_name, f0_start, f0_end in SPEECHLIKE_SCRIPT:
        if fricative is not None:
            pieces.append(fricative_segment(fricative, 0.13, sample_rate_hz, rng))
        pieces.append(voiced_segment(vowel_name, f0_start, f0_end, 0.24, sample_rate_hz))
        pieces.append(gap)
    pieces.append(np.zeros(int(0.25 * sample_rate_hz)))
    voice = np.concatenate(pieces)
    voice = voice + ROOM_NOISE_RMS * rng.standard_normal(len(voice))
    return set_peak_dbfs(voice, SPEECHLIKE_PEAK_DBFS)
