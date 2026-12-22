"""M4 acceptance: [V] the timing plot shows log-log slopes of about 2 (naive DFT) and about 1 (FFT), +-0.3.

Same method as the `timing` subcommand, on a smaller range so the test takes seconds:
CPU time of this process (not wall-clock time, so other programs running on the
machine do not distort it), best of several repeats, with the repeats interleaved
across sizes so a burst of background load hits every size alike.
"""
from __future__ import annotations

import numpy as np

from p01_phoneline import fourier
from p01_phoneline.demo_fourier import best_time_s, loglog_slope


def measure_slope(function, powers, repeats: int = 5) -> float:
    rng = np.random.default_rng(0)
    signals = {p: rng.standard_normal(2 ** p) for p in powers}
    best = {p: float("inf") for p in powers}
    for _ in range(repeats):
        for p in powers:
            best[p] = min(best[p], best_time_s(function, signals[p], 1, clock="cpu"))
    sizes = np.array([2.0 ** p for p in powers])
    return loglog_slope(sizes, np.array([best[p] for p in powers]))


def test_naive_dft_slope_is_about_two():
    assert abs(measure_slope(fourier.dft, range(9, 13)) - 2.0) <= 0.3


def test_fft_slope_is_about_one():
    assert abs(measure_slope(fourier.fft, range(8, 15)) - 1.0) <= 0.3
