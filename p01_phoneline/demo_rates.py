"""Milestone demo M6: aliasing, windowed-sinc filters and proper resampling.

What it is: the code behind three CLI subcommands:
  alias     (stop S9)   a 5 kHz tone decimated 48k -> 8k shows up at 3 kHz
  filter    (stop S10)  design a low-pass, plot its response, check vs SciPy
  resample  (stop S11)  resample speech, compare with scipy.signal.resample_poly
"""
from __future__ import annotations

import time

import numpy as np

from p01_phoneline import ASR_RATE_HZ, MIC_RATE_HZ, PHONE_RATE_HZ, io, quant, synth
from p01_phoneline.console import heading, kv, print_table, short_path
from p01_phoneline.filters import (convolve_direct, convolve_fft, frequency_response, gain_db,
                                   lowpass_taps)
from p01_phoneline.fourier import fft
from p01_phoneline.plots import (OUTPUT_DIR, SERIES_COLORS, magnitude_db, new_figure,
                                 plot_spectrogram, plot_spectrum, save_figure)
from p01_phoneline.resample import (default_num_taps, naive_decimate, rational_factors, resample,
                                    resample_simple, resample_to)
from p01_phoneline.stft import spectrogram_db, stft
from p01_phoneline.windows import hann

ANALYSIS_POINTS = 4096          # FFT size for measuring tone levels after decimation
FOLDING_TONES_HZ = [1000, 3000, 3900, 4100, 5000, 7000, 9000, 11000]
FILTER_PROBE_HZ = [0, 1000, 3000, 3400, 3800, 4000, 4200, 5000, 6000, 8000, 12000]


# [S9] where does a tone land after sampling at fs? Fold it into 0 .. fs/2.
def predicted_alias_hz(tone_hz: float, sample_rate_hz: float) -> float:
    """|f - fs * round(f / fs)|: distance to the nearest multiple of the sample rate."""
    return abs(tone_hz - sample_rate_hz * round(tone_hz / sample_rate_hz))


def tone_spectrum(x: np.ndarray, rate_hz: int) -> tuple[np.ndarray, np.ndarray]:
    """Hann-windowed FFT of a chunk from the middle: (freqs Hz, complex bins)."""
    start = max(0, len(x) // 2 - ANALYSIS_POINTS // 2)
    chunk = x[start:start + ANALYSIS_POINTS] * hann(ANALYSIS_POINTS)
    spectrum = fft(chunk)[: ANALYSIS_POINTS // 2 + 1]
    return np.arange(ANALYSIS_POINTS // 2 + 1) * rate_hz / ANALYSIS_POINTS, spectrum


def run_alias(args) -> None:
    up, down = rational_factors(args.from_sr, args.to_sr)
    tone = synth.sine(args.tone_hz, 1.0, args.from_sr, amplitude=0.5)
    naive = naive_decimate(tone, down) if up == 1 else resample(tone, up, down, antialias=False)
    proper = resample(tone, up, down, args.taps, args.window)
    heading(f"A {args.tone_hz:.0f} Hz tone sampled at {args.from_sr} Hz, converted to {args.to_sr} Hz")
    kv("new Nyquist frequency fs/2", args.to_sr / 2, "Hz")
    kv("predicted alias |f - fs*round(f/fs)|", predicted_alias_hz(args.tone_hz, args.to_sr), "Hz")
    freqs, naive_bins = tone_spectrum(naive, args.to_sr)
    _, proper_bins = tone_spectrum(proper, args.to_sr)
    peak = int(np.argmax(np.abs(naive_bins)))
    reference = float(np.max(np.abs(naive_bins)))
    naive_db = magnitude_db(naive_bins, reference)
    proper_db = magnitude_db(proper_bins, reference)
    kv("naive (keep every 6th): strongest frequency", float(freqs[peak]), "Hz")
    kv("naive: level there", float(naive_db[peak]), "dB")
    kv(f"filtered ({args.window}, {args.taps or default_num_taps(up, down)} taps): level there",
       float(proper_db[peak]), "dB")
    kv("alias attenuation, filtered vs naive", float(naive_db[peak] - proper_db[peak]), "dB")
    _folding_table(args)
    print("saved", short_path(_plot_alias(args, freqs, naive_db, proper_db)))


def _folding_table(args) -> None:
    heading(f"Folding: tones at {args.from_sr} Hz, naive decimation to {args.to_sr} Hz")
    rows = []
    for tone_hz in FOLDING_TONES_HZ:
        if tone_hz >= args.from_sr / 2:
            continue
        x = naive_decimate(synth.sine(tone_hz, 1.0, args.from_sr), args.from_sr // args.to_sr)
        freqs, bins = tone_spectrum(x, args.to_sr)
        rows.append((tone_hz, predicted_alias_hz(tone_hz, args.to_sr), float(freqs[np.argmax(np.abs(bins))]),
                     "ok" if tone_hz < args.to_sr / 2 else "ALIASED"))
    print_table(["input Hz", "predicted Hz", "measured Hz", "status"], rows)


def _plot_alias(args, freqs, naive_db, proper_db) -> str:
    fig, axes = new_figure(3, 1, row_height_in=2.5)
    ax = axes[0, 0]
    factor = args.from_sr // args.to_sr
    t_fine = np.arange(int(0.0015 * args.from_sr)) / args.from_sr
    tone = np.sin(2 * np.pi * args.tone_hz * t_fine)
    alias_hz = predicted_alias_hz(args.tone_hz, args.to_sr)
    sign = -1.0 if (args.tone_hz % args.to_sr) > args.to_sr / 2 else 1.0
    ax.plot(1000 * t_fine, tone, color=SERIES_COLORS[0], label=f"{args.tone_hz:.0f} Hz tone at {args.from_sr} Hz")
    ax.plot(1000 * t_fine[::factor], tone[::factor], "o", color=SERIES_COLORS[1], markersize=6,
            label=f"every {factor}th sample (naive {args.to_sr} Hz)")
    ax.plot(1000 * t_fine, sign * np.sin(2 * np.pi * alias_hz * t_fine), "--", color=SERIES_COLORS[2],
            label=f"a {alias_hz:.0f} Hz wave through the same dots")
    ax.set_xlabel("time (ms)")
    ax.set_ylim(-1.15, 1.9)
    ax.set_title("The kept samples cannot tell the two waves apart", loc="left")
    ax.legend(loc="upper center", ncol=3, fontsize=8)
    ax = axes[1, 0]
    plot_spectrum(ax, freqs, naive_db, "naive: every 6th sample", SERIES_COLORS[1])
    plot_spectrum(ax, freqs, proper_db, f"low-pass first ({args.window})", SERIES_COLORS[0])
    ax.set_ylim(-120, 5)
    ax.set_title(f"Spectrum after conversion to {args.to_sr} Hz", loc="left")
    ax.legend(loc="upper left")
    ax = axes[2, 0]
    inputs = np.linspace(0, args.from_sr / 2, 1000)
    ax.plot(inputs, [predicted_alias_hz(f, args.to_sr) for f in inputs], color=SERIES_COLORS[0])
    ax.plot([args.tone_hz], [alias_hz], "o", color=SERIES_COLORS[1], markersize=7)
    ax.annotate(f"{args.tone_hz:.0f} Hz -> {alias_hz:.0f} Hz", (args.tone_hz, alias_hz),
                xytext=(8, 4), textcoords="offset points")
    ax.set_xlabel(f"true frequency (Hz) at {args.from_sr} Hz")
    ax.set_ylabel("frequency heard (Hz)")
    ax.set_title(f"Folding: everything above {args.to_sr // 2} Hz reflects back into 0..{args.to_sr // 2} Hz",
                 loc="left")
    return str(save_figure(fig, "alias"))


# ---------------------------------------------------------------- filter (S10)
def run_filter(args) -> None:
    import scipy.signal  # verification only

    taps = lowpass_taps(args.taps, args.cutoff_hz, args.sr, args.window)
    heading(f"Windowed-sinc low-pass: {args.taps} taps, cutoff {args.cutoff_hz:.0f} Hz, "
            f"{args.window} window, fs {args.sr} Hz")
    kv("sum of taps (gain at 0 Hz)", f"{taps.sum():.6f}")
    kv("centre tap h[(K-1)/2] = 2 fc / sum", f"{taps[(args.taps - 1) // 2]:.6f}")
    kv("delay (K-1)/2", (args.taps - 1) // 2, f"samples = {1000 * (args.taps - 1) / 2 / args.sr:.3f} ms")
    freqs, response = frequency_response(taps, args.sr)
    level_db = gain_db(response)
    rows = [(f, f"{level_db[np.argmin(np.abs(freqs - f))]:.2f}") for f in FILTER_PROBE_HZ if f <= args.sr / 2]
    print_table(["frequency Hz", "gain dB"], rows)
    stop = freqs >= args.cutoff_hz * 1.25
    kv(f"worst gain at or above {args.cutoff_hz * 1.25:.0f} Hz", float(level_db[stop].max()), "dB")
    reference = scipy.signal.firwin(args.taps, args.cutoff_hz, window=_scipy_window(args.window), fs=args.sr)
    kv("max |ours - scipy.signal.firwin|", f"{np.max(np.abs(taps - reference)):.2e}")
    _, h_scipy = scipy.signal.freqz(taps, worN=freqs, fs=args.sr)
    kv("max |our response - scipy.signal.freqz|", f"{np.max(np.abs(response - h_scipy)):.2e}")
    _convolution_check(taps, args.sr)
    print("saved", short_path(_plot_filter(args, taps)))


def _scipy_window(name: str):
    return {"rect": "boxcar", "kaiser": ("kaiser", 5.0)}.get(name, name)


def _convolution_check(taps: np.ndarray, rate_hz: int) -> None:
    heading("Convolution four ways on 1 s of noise")
    x = synth.white_noise(1.0, rate_hz, seed=1)
    timings, outputs = {}, {}
    import scipy.signal  # verification only

    for name, function in [("direct (loop over taps)", convolve_direct), ("FFT (our fft)", convolve_fft),
                           ("np.convolve", np.convolve), ("scipy.signal.fftconvolve", scipy.signal.fftconvolve)]:
        start = time.perf_counter()
        outputs[name] = function(x, taps)
        timings[name] = 1000 * (time.perf_counter() - start)
    reference = outputs["np.convolve"]
    rows = [(name, len(y), f"{np.max(np.abs(y - reference)):.1e}", f"{timings[name]:.1f}")
            for name, y in outputs.items()]
    print_table(["method", "output samples", "max diff vs np.convolve", "ms"], rows)


def _plot_filter(args, taps: np.ndarray) -> str:
    fig, axes = new_figure(2, 1, row_height_in=2.8)
    ax = axes[0, 0]
    n = np.arange(len(taps)) - (len(taps) - 1) // 2
    ax.vlines(n, 0, taps, color=SERIES_COLORS[0], linewidth=1.0)
    ax.plot(n, taps, "o", color=SERIES_COLORS[0], markersize=2.5)
    ax.set_title(f"Impulse response: a windowed sinc ({args.window}, {args.taps} taps)", loc="left")
    ax.set_xlabel("tap index relative to centre")
    ax = axes[1, 0]
    for i, window in enumerate(["rect", "hann", "blackman"]):
        freqs, response = frequency_response(lowpass_taps(args.taps, args.cutoff_hz, args.sr, window), args.sr)
        plot_spectrum(ax, freqs, gain_db(response), window, SERIES_COLORS[i])
    ax.axvline(args.cutoff_hz, color="#9ca3af", linewidth=0.8, linestyle=":")
    ax.set_xlim(0, min(args.sr / 2, 4 * args.cutoff_hz))
    ax.set_ylim(-120, 5)
    ax.set_ylabel("gain (dB)")
    ax.set_title(f"Frequency response = FFT of the taps (cutoff {args.cutoff_hz:.0f} Hz dotted)", loc="left")
    ax.legend(loc="upper right")
    return str(save_figure(fig, "filter_response"))


# ---------------------------------------------------------------- resample (S11)
def band_energy_percent(x: np.ndarray, rate_hz: int, above_hz: float) -> float:
    """Share of the signal's energy above a frequency, from one big FFT."""
    n_fft = 1 << int(np.ceil(np.log2(len(x))))
    padded = np.zeros(n_fft)
    padded[:len(x)] = x
    power = np.abs(fft(padded)[: n_fft // 2 + 1]) ** 2
    freqs = np.arange(n_fft // 2 + 1) * rate_hz / n_fft
    return 100.0 * power[freqs > above_hz].sum() / power.sum()


def run_resample(args) -> None:
    import scipy.signal  # verification only

    x, rate_hz = io.load_audio(args.input)
    heading(f"Resampling {args.input.name} ({rate_hz} Hz, {io.duration_s(x, rate_hz):.2f} s)")
    rows, versions = [], {rate_hz: x}
    for target_hz in args.to_sr:
        up, down = rational_factors(rate_hz, target_hz)
        start = time.perf_counter()
        y = resample(x, up, down, args.taps, args.window, antialias=not args.no_antialias)
        elapsed_ms = 1000 * (time.perf_counter() - start)
        reference = scipy.signal.resample_poly(x.astype(np.float64), up, down)
        rows.append((target_hz, f"{up}/{down}", args.taps or default_num_taps(up, down), len(y),
                     f"{io.duration_s(y, target_hz):.3f}", f"{elapsed_ms:.1f}", quant.snr_db(reference, y),
                     f"{band_energy_percent(x, rate_hz, target_hz / 2):.2f}"))
        versions[target_hz] = y
        io.write_wav(OUTPUT_DIR / f"voice_{target_hz // 1000}k.wav", y, target_hz)
    print_table(["to Hz", "L/M", "taps", "samples", "seconds", "ms", "SNR vs resample_poly dB",
                 "% input energy above new Nyquist"], rows)
    print("wrote outputs/voice_<rate>k.wav for each rate (listen to them)")
    _simple_vs_polyphase(x, rate_hz, args)
    _no_restore(versions, args)
    print("saved", short_path(_plot_resample(versions)))


def _simple_vs_polyphase(x: np.ndarray, rate_hz: int, args) -> None:
    up, down = rational_factors(rate_hz, PHONE_RATE_HZ)
    start = time.perf_counter()
    simple = resample_simple(x, up, down, args.taps, args.window)
    simple_ms = 1000 * (time.perf_counter() - start)
    start = time.perf_counter()
    fast = resample(x, up, down, args.taps, args.window)
    fast_ms = 1000 * (time.perf_counter() - start)
    taps = args.taps or default_num_taps(up, down)
    heading(f"Same answer, two ways ({rate_hz} -> {PHONE_RATE_HZ} Hz)")
    kv("max |resample_simple - resample|", f"{np.max(np.abs(simple - fast)):.1e}")
    kv("multiplies: up-filter-down (K x N x L)", taps * len(x) * up)
    kv("multiplies: polyphase (K / L x outputs)", -(-taps // up) * len(fast))
    kv("time: up-filter-down vs polyphase", f"{simple_ms:.1f} ms vs {fast_ms:.1f} ms")


def _no_restore(versions: dict, args) -> None:
    if PHONE_RATE_HZ not in versions:
        return
    back_up = resample_to(versions[PHONE_RATE_HZ], PHONE_RATE_HZ, ASR_RATE_HZ, window=args.window)
    versions["8k->16k"] = back_up
    io.write_wav(OUTPUT_DIR / "voice_8k_to_16k.wav", back_up, ASR_RATE_HZ)
    heading("Does upsampling 8 kHz back to 16 kHz restore the lost band?")
    if ASR_RATE_HZ in versions:
        kv("energy above 4 kHz, 16 kHz version", f"{band_energy_percent(versions[ASR_RATE_HZ], ASR_RATE_HZ, 4000):.3f}", "%")
    kv("energy above 4 kHz, 8k -> 16k version", f"{band_energy_percent(back_up, ASR_RATE_HZ, 4000):.5f}", "%")


def _plot_resample(versions: dict) -> str:
    panels = [(k, v) for k, v in versions.items()]
    fig, axes = new_figure(len(panels), 1, row_height_in=2.0)
    for row, (label, y) in enumerate(panels):
        rate_hz = ASR_RATE_HZ if label == "8k->16k" else label
        hop = rate_hz // 100
        n_fft = 4 * hop
        power_db = spectrogram_db(stft(y, n_fft, hop, engine="numpy"))
        title = "8 kHz upsampled back to 16 kHz" if label == "8k->16k" else f"{rate_hz} Hz"
        plot_spectrogram(axes[row, 0], power_db, rate_hz, hop, title, fmax_hz=min(12000, MIC_RATE_HZ / 2))
        axes[row, 0].set_ylim(0, 8500)
        if row < len(panels) - 1:
            axes[row, 0].set_xlabel("")
    return str(save_figure(fig, "resample_compare"))
