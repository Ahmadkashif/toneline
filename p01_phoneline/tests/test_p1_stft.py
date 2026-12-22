"""M5 acceptance: [V] test_stft_matches_reference (< 1e-5 vs librosa and SciPy with matched parameters)."""
from __future__ import annotations

import librosa
import numpy as np
import scipy.signal

from p01_phoneline import quant, stft


def test_stft_matches_reference(voice_16k):
    ours = stft.stft(voice_16k, 400, 160)
    theirs = librosa.stft(voice_16k, n_fft=400, hop_length=160, window="hann", center=True, pad_mode="constant")
    assert ours.shape == theirs.shape
    assert np.max(np.abs(ours - theirs)) < 1e-5
    _, _, Z = scipy.signal.stft(voice_16k, nperseg=400, noverlap=240, window="hann", boundary="zeros", padded=True)
    Z = Z * scipy.signal.get_window("hann", 400).sum()
    n_common = min(Z.shape[1], ours.shape[1])
    assert np.max(np.abs(ours[:, :n_common] - Z[:, :n_common])) < 1e-5


def test_400_sample_window_in_512_point_fft(voice_16k):
    ours = stft.stft(voice_16k, 512, 160, win_length=400, engine="fft")
    theirs = librosa.stft(voice_16k, n_fft=512, hop_length=160, win_length=400, window="hann",
                          center=True, pad_mode="constant")
    assert np.max(np.abs(ours - theirs)) < 1e-5


def test_engines_agree(voice_16k):
    x = voice_16k[:16_000]
    matrix = stft.stft(x, 512, 128, engine="matrix")
    assert np.max(np.abs(matrix - stft.stft(x, 512, 128, engine="fft"))) < 1e-9
    assert np.max(np.abs(matrix - stft.stft(x, 512, 128, engine="numpy"))) < 1e-9


def test_frame_count_formula(voice_16k):
    assert stft.stft(voice_16k, 400, 160).shape[1] == 1 + len(voice_16k) // 160
    assert stft.n_frames_for(len(voice_16k), 400, 160) == 1 + len(voice_16k) // 160


def test_istft_roundtrip(voice_16k):
    x = voice_16k[:32_000]
    rebuilt = stft.istft(stft.stft(x, 400, 160), 160, length=len(x))
    assert quant.snr_db(x, rebuilt) > 100.0


def test_frame_is_a_view():
    x = np.arange(10.0)
    frames = stft.frame(x, 4, 2)
    assert frames.shape == (4, 4)
    assert np.shares_memory(frames, x)
    assert frames[1].tolist() == [2.0, 3.0, 4.0, 5.0]
