"""Bit-exact G.711 mu-law: the actual bytes a phone network and Twilio carry.

What it is: an integer encoder (int16 PCM -> one byte) and decoder (byte ->
int16) for ITU-T G.711 mu-law. Instead of evaluating a logarithm, G.711
approximates the mu = 255 curve with 8 straight segments per sign. Each
segment doubles the step size of the one before it, and inside a segment 16
evenly spaced steps (4 bits) are used. A byte is:

    bit 7     : sign (stored inverted)
    bits 6..4 : segment number 0..7 ("exponent")
    bits 3..0 : position inside the segment ("mantissa")

and the whole byte is bit-inverted, so digital silence is 0xFF, not 0x00.

Why it exists in a voice agent: Twilio Media Streams deliver `audio/x-mulaw`
at 8 kHz, base64 encoded, and expect the same back. If your bytes differ from
G.711 by even one bit pattern convention, callers hear noise. We check our
encoder byte-for-byte against `ffmpeg -c:a pcm_mulaw`.

Tour stop: S13. Reused by P5 (capstone), P13 (telephony degradation), P18 (Twilio bridge).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

G711_BIAS = 0x84         # 132: added before the segment search, so the curve passes through 0
G711_CLIP = 32_635       # largest magnitude that still fits after adding the bias
SEGMENT_SHIFT = 4
MANTISSA_MASK = 0x0F
SEGMENT_MASK = 0x70
SIGN_BIT = 0x80
MULAW_SILENCE_BYTE = 0xFF  # encodes 0 (after the final bit inversion)


# [S13] classic encoder: sign, bias, find the segment, keep 4 mantissa bits, invert
def g711_ulaw_encode_classic(pcm: np.ndarray) -> np.ndarray:
    """int16 PCM -> mu-law bytes with the classic bias-and-shift recipe (shows the bit layout).

    Agrees with ffmpeg on about 98.7% of inputs; the rest differ by one step
    right at a decision boundary. Use g711_ulaw_encode for ffmpeg-identical bytes.
    """
    pcm = np.asarray(pcm, dtype=np.int32)
    sign = np.where(pcm < 0, SIGN_BIT, 0)
    magnitude = np.minimum(np.abs(pcm), G711_CLIP) + G711_BIAS   # 132 .. 32767
    # segment = position of the highest set bit above bit 7: 132..255 -> 0, 256..511 -> 1, ...
    segment = np.floor(np.log2(magnitude)).astype(np.int32) - 7
    mantissa = (magnitude >> (segment + 3)) & MANTISSA_MASK
    byte = sign | (segment << SEGMENT_SHIFT) | mantissa
    return (~byte & 0xFF).astype(np.uint8)


# [S13] decoder: invert, rebuild the segment's step, remove the bias
def g711_ulaw_decode(codes: np.ndarray) -> np.ndarray:
    """G.711 mu-law bytes -> int16 PCM samples (one of 255 distinct levels)."""
    inverted = ~np.asarray(codes, dtype=np.int32) & 0xFF
    segment = (inverted & SEGMENT_MASK) >> SEGMENT_SHIFT
    mantissa = inverted & MANTISSA_MASK
    magnitude = ((mantissa << 3) + G711_BIAS) << segment
    value = np.where(inverted & SIGN_BIT, G711_BIAS - magnitude, magnitude - G711_BIAS)
    return value.astype(np.int16)


# [S13] ffmpeg-identical encoder: pick the nearest level, decided on 14-bit values
@lru_cache(maxsize=1)
def _nearest_level_table() -> np.ndarray:
    """Byte for every 14-bit input (index 0..16383), built the way ffmpeg builds it.

    Thresholds sit halfway between neighbouring decoded levels (rounded, in
    14-bit units), so each input maps to the code whose level is nearest.
    """
    codes = np.arange(128)
    positive_levels = g711_ulaw_decode((codes ^ 0xFF).astype(np.uint8)).astype(np.int64)
    thresholds = (positive_levels[:-1] + positive_levels[1:] + 4) >> 3   # 127 halfway points
    magnitude_14 = np.arange(8192)
    code_index = np.searchsorted(thresholds, magnitude_14, side="right")
    table = np.empty(16384, dtype=np.uint8)
    table[8192:] = code_index ^ 0xFF                 # positive inputs (and zero)
    table[1:8192] = (code_index[1:] ^ 0x7F)[::-1]    # negative inputs, magnitude 8191..1
    table[0] = table[1]
    return table


def g711_ulaw_encode(pcm: np.ndarray) -> np.ndarray:
    """int16 PCM samples -> G.711 mu-law bytes, byte-identical to `ffmpeg -c:a pcm_mulaw`."""
    index_14bit = (np.asarray(pcm, dtype=np.int32) + 32_768) >> 2   # drop 2 bits, shift to 0..16383
    return _nearest_level_table()[index_14bit]


def g711_levels() -> np.ndarray:
    """All 256 decoded values, sorted: the staircase G.711 can represent."""
    return np.sort(g711_ulaw_decode(np.arange(256, dtype=np.uint8)).astype(np.int32))
