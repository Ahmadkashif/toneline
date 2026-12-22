"""Shared fixtures: the sample voice at 8, 16 and 48 kHz (loaded once per test session)."""
from __future__ import annotations

import numpy as np
import pytest

from p01_phoneline import io, samples
from p01_phoneline.resample import resample_to


@pytest.fixture(scope="session")
def voice_48k() -> np.ndarray:
    x, rate_hz = io.load_audio(samples.VOICE_48K)
    assert rate_hz == 48_000
    return x.astype(np.float64)


@pytest.fixture(scope="session")
def voice_16k() -> np.ndarray:
    x, rate_hz = io.load_audio(samples.librispeech_sample(samples.VOICE_UTTERANCE_ID))
    assert rate_hz == 16_000
    return x.astype(np.float64)


@pytest.fixture(scope="session")
def voice_8k(voice_48k) -> np.ndarray:
    return resample_to(voice_48k, 48_000, 8_000)
