"""PCM WAV input and output with the standard library only.

What it is: `read_wav` and `write_wav` turn a 16-bit PCM WAV file into a
float32 NumPy array in [-1, 1) and back, using stdlib `wave` and
`np.frombuffer(..., '<i2')`. `load_audio` also reads FLAC (LibriSpeech) via
soundfile. The soundfile library is only a cross-check for our own reader.

Why it exists in a voice agent: every audio byte that reaches an agent (a mic
capture, a Twilio frame, a TTS chunk) is a block of integers plus three facts
that are NOT stored in the samples themselves: sample rate, sample width and
byte order. Get any one wrong and you hear noise, chipmunks or silence, and
the bug looks like a model problem.

Tour stops: S1 (this whole file), S14 (the byte-order and overflow faults).
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

INT16_SCALE = 32_768          # 2**15: the int16 code -32768 maps to -1.0
INT16_MIN = -32_768
INT16_MAX = 32_767
LITTLE_ENDIAN_INT16 = "<i2"   # WAV files store samples little-endian
BIG_ENDIAN_INT16 = ">i2"      # used only by the byte-order fault
BYTES_PER_INT16 = 2


# [S1] int16 codes <-> float samples
def int16_to_float(codes: np.ndarray) -> np.ndarray:
    """Map int16 codes to float32 in [-1, 1).

    Dividing by 2**15 only changes the floating-point exponent, so the
    mapping is exact and reversible (that is why the round trip is bit-exact).
    """
    return np.asarray(codes).astype(np.float32) / INT16_SCALE


def float_to_int16(x: np.ndarray, clip: bool = True) -> np.ndarray:
    """Map float samples to int16 codes by scaling, rounding and clipping.

    clip=False is the classic bug: values at or above +1.0 wrap around to
    large negative numbers (a loud click) instead of saturating.
    """
    scaled = np.round(np.asarray(x, dtype=np.float64) * INT16_SCALE)
    if clip:
        # [S1] saturate: +1.0 would be code 32768, one past the largest code
        return np.clip(scaled, INT16_MIN, INT16_MAX).astype(np.int16)
    # Fault path (--inject overflow): int64 -> int16 wraps modulo 65536.
    return scaled.astype(np.int64).astype(np.int16)


# [S1] reading: header facts first, then bytes -> integers -> floats
def read_wav_int16(path: str | Path,
                   byte_order: str = LITTLE_ENDIAN_INT16) -> tuple[np.ndarray, int]:
    """Return the raw int16 codes (frames x channels, or 1-D for mono) and sample rate."""
    with wave.open(str(path), "rb") as wav:
        sample_rate_hz = wav.getframerate()
        n_channels = wav.getnchannels()
        sample_width_bytes = wav.getsampwidth()
        raw_bytes = wav.readframes(wav.getnframes())
    if sample_width_bytes != BYTES_PER_INT16:
        raise ValueError(f"{path}: expected 16-bit PCM, got {8 * sample_width_bytes}-bit")
    codes = np.frombuffer(raw_bytes, dtype=byte_order)
    if n_channels > 1:
        codes = codes.reshape(-1, n_channels)  # samples are interleaved L R L R ...
    return codes.astype(np.int16), sample_rate_hz


def read_wav(path: str | Path,
             byte_order: str = LITTLE_ENDIAN_INT16) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file as float32 in [-1, 1) plus its sample rate."""
    codes, sample_rate_hz = read_wav_int16(path, byte_order)
    return int16_to_float(codes), sample_rate_hz


# [S1] writing: floats -> integers -> little-endian bytes, header says the rate
def write_wav(path: str | Path, x: np.ndarray, sample_rate_hz: int) -> Path:
    """Write mono or (frames x channels) audio as 16-bit PCM WAV.

    Float input is scaled and clipped; int16 input is written unchanged.
    """
    x = np.asarray(x)
    codes = x if x.dtype == np.int16 else float_to_int16(x)
    n_channels = 1 if codes.ndim == 1 else codes.shape[1]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(n_channels)
        wav.setsampwidth(BYTES_PER_INT16)
        wav.setframerate(int(sample_rate_hz))
        wav.writeframes(codes.astype(LITTLE_ENDIAN_INT16).tobytes())
    return path


def to_mono(x: np.ndarray) -> np.ndarray:
    """Average the channels of a (frames x channels) array; mono passes through."""
    return x if x.ndim == 1 else x.mean(axis=1).astype(np.float32)


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Load any WAV or FLAC file as mono float32 plus its sample rate.

    16-bit WAV goes through our own reader; anything else (FLAC from
    LibriSpeech, 24-bit WAV) goes through soundfile.
    """
    path = Path(path)
    try:
        x, sample_rate_hz = read_wav(path)
    except (wave.Error, ValueError, EOFError):
        import soundfile  # verification and FLAC only

        x, sample_rate_hz = soundfile.read(str(path), dtype="float32", always_2d=False)
    return to_mono(np.asarray(x, dtype=np.float32)), int(sample_rate_hz)


def duration_s(x: np.ndarray, sample_rate_hz: int) -> float:
    """Length of a signal in seconds: samples divided by samples per second."""
    return len(x) / float(sample_rate_hz)
