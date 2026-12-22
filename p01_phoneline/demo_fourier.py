"""Milestone demos M3 to M5: the DFT as linear algebra, the FFT, windows and the STFT.

What it is: the code behind these CLI subcommands:
  dft        (M3, stop S5)  F^H F = N I, X = F x, projections, Parseval, top-k speech
  fft        (M4, stop S6)  trace a tiny FFT by hand; check against NumPy for N = 2..16384
  timing     (M4, stop S6)  naive DFT vs our FFT vs np.fft, log-log slopes
  leakage    (M5, stop S7)  integer vs non-integer bin, rectangular vs Hann, two tones
  stft       (M5, stop S8)  our STFT vs librosa and SciPy, any n_fft / hop / window
  tradeoff   (M5, stop S8)  chirp and speech at n_fft 128 vs 2048
  spectro    (deliverable 8) spectrogram of any file
  griffinlim (stretch, S15) rebuild a waveform from magnitudes only
"""
from __future__ import annotations

import time

import numpy as np

from p01_phoneline import ASR_RATE_HZ, io, quant, synth
from p01_phoneline.console import heading, kv, print_table, short_path
from p01_phoneline.fourier import (bin_freqs, dft, fft, fft_trace, fourier_matrix, idft, ifft,
                                   parseval_energies)
from p01_phoneline.plots import (DIVERGING_CMAP, OUTPUT_DIR, SERIES_COLORS, add_colorbar,
                                 magnitude_db, new_figure, plot_spectrogram, plot_spectrum,
                                 plot_waveform, save_figure)
from p01_phoneline.resample import resample_to
from p01_phoneline.stft import griffin_lim, istft, n_frames_for, spectrogram_db, stft
from p01_phoneline.windows import get_window

TOPK_SEGMENT_SAMPLES = 32_768   # 2.048 s at 16 kHz, a power of two for our FFT


def load_at_rate(path, rate_hz: int | None) -> tuple[np.ndarray, int]:
    """Load a file and, if asked, resample it with our resampler."""
    x, file_rate_hz = io.load_audio(path)
    if rate_hz and rate_hz != file_rate_hz:
        return resample_to(x, file_rate_hz, rate_hz), rate_hz
    return x.astype(np.float64), file_rate_hz


# ---------------------------------------------------------------- dft (S5)
def run_dft(args) -> None:
    n_points = args.n
    rng = np.random.default_rng(args.seed)
    F = fourier_matrix(n_points)
    heading(f"The Fourier matrix, N = {n_points}")
    kv("shape", F.shape)
    kv("F[1, 1] = exp(-2 pi i / N)", f"{F[1, 1]:.4f}")
    kv("max |F^H F - N I|", f"{np.max(np.abs(F.conj().T @ F - n_points * np.eye(n_points))):.2e}")
    x = rng.standard_normal(256) + 1j * rng.standard_normal(256)
    kv("max |dft(x) - np.fft.fft(x)|, N = 256", f"{np.max(np.abs(dft(x) - np.fft.fft(x))):.2e}")
    kv("max |idft(dft(x)) - x|, N = 256", f"{np.max(np.abs(idft(dft(x)) - x)):.2e}")
    _projections(n_points, args.bin)
    real_x = rng.standard_normal(n_points)
    time_energy, freq_energy = parseval_energies(real_x)
    heading("Parseval: energy is the same in time and frequency")
    kv("sum |x[n]|^2", f"{time_energy:.6f}")
    kv("(1/N) sum |X[k]|^2", f"{freq_energy:.6f}")
    _top_k(args)
    print("saved", short_path(_plot_fourier_matrix()))


def _projections(n_points: int, k_bin: int) -> None:
    n = np.arange(n_points)
    heading(f"X[k] is a dot product: x = cos(2 pi {k_bin} n / {n_points})")
    x = np.cos(2 * np.pi * k_bin * n / n_points)
    X = dft(x)
    row = np.exp(-2j * np.pi * k_bin * n / n_points)
    kv(f"X[{k_bin}] from dft()", f"{X[k_bin].real:.4f}{X[k_bin].imag:+.4f}i")
    kv(f"sum_n x[n] exp(-2 pi i {k_bin} n / N) by hand", f"{np.sum(x * row).real:.4f}")
    kv(f"X[{n_points - k_bin}] (the mirror bin)", f"{X[n_points - k_bin].real:.4f}")
    others = np.delete(np.abs(X), [k_bin, n_points - k_bin])
    kv("largest |X[k]| anywhere else", f"{np.max(others):.2e}")
    sine_X = dft(np.sin(2 * np.pi * k_bin * n / n_points))
    kv(f"same for a sine: X[{k_bin}]", f"{sine_X[k_bin].real:.4f}{sine_X[k_bin].imag:+.4f}i")


def keep_top_k(spectrum: np.ndarray, k: int) -> np.ndarray:
    """Zero all but the k largest one-sided bins (their mirror bins follow along)."""
    n_points = len(spectrum)
    one_sided = np.abs(spectrum[: n_points // 2 + 1])
    keep = np.argsort(one_sided)[::-1][:k]
    mask = np.zeros(n_points, dtype=bool)
    mask[keep] = True
    mask[(n_points - keep) % n_points] = True   # bin N - k is the conjugate of bin k
    return np.where(mask, spectrum, 0.0)


def top_fraction_per_frame(segment: np.ndarray, fraction: float, frame_len: int = 512) -> np.ndarray:
    """Same budget, spent per 32 ms frame: keep the largest bins of each frame separately."""
    frames = segment.reshape(-1, frame_len)
    spectra = fft(frames)
    k = max(1, int(round(fraction * (frame_len // 2 + 1))))
    kept = np.array([keep_top_k(spectrum, k) for spectrum in spectra])
    return ifft(kept).real.reshape(-1)


def _top_k(args) -> list[tuple[int, float]]:
    x, rate_hz = load_at_rate(args.input, ASR_RATE_HZ)
    segment = x[: TOPK_SEGMENT_SAMPLES]
    X = fft(segment)
    n_bins = len(segment) // 2 + 1
    heading(f"Rebuild {len(segment) / rate_hz:.3f} s of speech from its k largest bins (of {n_bins})")
    rows = []
    for k in args.top_k:
        rebuilt = ifft(keep_top_k(X, k)).real
        per_frame = top_fraction_per_frame(segment, k / n_bins)
        rows.append((k, 100.0 * k / n_bins, quant.snr_db(segment, rebuilt), quant.snr_db(segment, per_frame)))
        io.write_wav(OUTPUT_DIR / f"topk_{k}.wav", rebuilt, rate_hz)
    print_table(["k bins kept", "% of bins", "SNR dB, one 2 s DFT", "SNR dB, same % per 32 ms frame"], rows)
    print("wrote outputs/topk_<k>.wav for each k (listen to them)")
    return rows


def _plot_fourier_matrix(n_points: int = 16) -> str:
    F = fourier_matrix(n_points)
    fig, axes = new_figure(1, 3, row_height_in=3.3, layout="constrained")
    for ax, part, name in [(axes[0, 0], F.real, "real part = cos"), (axes[0, 1], F.imag, "imaginary part = -sin")]:
        image = ax.imshow(part, cmap=DIVERGING_CMAP, vmin=-1, vmax=1)
        ax.set_title(f"F (N = {n_points}): {name}", loc="left")
        ax.set_xlabel("n (time index)")
        ax.set_ylabel("k (frequency index)")
        ax.grid(False)
    add_colorbar(fig, image, axes[0, 1], "value")
    ax = axes[0, 2]
    fine = np.linspace(0, n_points, 400)
    for k, color in zip([1, 2, 3], SERIES_COLORS):
        ax.plot(fine, np.cos(2 * np.pi * k * fine / n_points), color=color, linewidth=1.0)
        ax.plot(np.arange(n_points), F[k].real, "o", color=color, markersize=4, label=f"row k = {k}")
    ax.set_title("Rows are sinusoids (real part)", loc="left")
    ax.set_xlabel("n")
    ax.set_ylim(-1.1, 1.8)
    ax.legend(loc="upper center", ncol=3, fontsize=7.5, handletextpad=0.2, columnspacing=0.8)
    return str(save_figure(fig, "fourier_matrix"))


# ---------------------------------------------------------------- fft (S6)
def run_fft(args) -> None:
    values = np.array(args.trace, dtype=float)
    heading(f"Trace of our recursive FFT on x = {list(args.trace)}")
    lines: list[str] = []
    ours = fft_trace(values, lines=lines)
    print("\n".join(lines))
    kv("our X", np.round(ours, 4).tolist())
    kv("np.fft.fft X", np.round(np.fft.fft(values), 4).tolist())
    heading(f"Check against NumPy for N = 2^1 .. 2^{args.max_pow} (random complex input)")
    rng = np.random.default_rng(0)
    rows = []
    for power in range(1, args.max_pow + 1):
        x = rng.standard_normal(2 ** power) + 1j * rng.standard_normal(2 ** power)
        reference = np.fft.fft(x)
        relative = np.max(np.abs(fft(x) - reference)) / np.max(np.abs(reference))
        round_trip = np.max(np.abs(ifft(fft(x)) - x))
        rows.append((power, 2 ** power, f"{relative:.1e}", f"{round_trip:.1e}",
                     (2 ** power) ** 2, (2 ** power // 2) * power))
    print_table(["p", "N", "rel. error vs NumPy", "ifft(fft(x)) error", "N^2 mults (DFT)",
                 "(N/2) log2 N mults (FFT)"], rows)


# ---------------------------------------------------------------- timing (S6)
# cpu = time this process spent computing (ignores time spent waiting while other programs run);
# wall = elapsed time on the clock (what a user waiting for the answer would feel).
CLOCKS = {"cpu": time.process_time, "wall": time.perf_counter}


def best_time_s(function, x: np.ndarray, repeats: int, clock: str = "cpu") -> float:
    """Fastest of `repeats` runs: the least disturbed by everything else on the machine."""
    read_clock = CLOCKS[clock]
    times = []
    for _ in range(repeats):
        start = read_clock()
        function(x)
        times.append(read_clock() - start)
    return min(times)


def loglog_slope(sizes: np.ndarray, seconds: np.ndarray) -> float:
    """Slope of log(time) vs log(N): 2 means N^2, 1 means about N."""
    return float(np.polyfit(np.log2(sizes), np.log2(seconds), 1)[0])


def run_timing(args) -> None:
    rng = np.random.default_rng(0)
    powers = np.arange(args.min_pow, args.max_pow + 1)
    rows, table = [], []
    for power in powers:
        x = rng.standard_normal(2 ** power)
        repeats = args.repeats if power < 13 else 1
        times = (best_time_s(dft, x, repeats, args.clock), best_time_s(fft, x, repeats, args.clock),
                 best_time_s(np.fft.fft, x, 20, args.clock))
        rows.append(times)
        table.append((2 ** power, *(f"{1000 * t:.3f}" for t in times), f"{times[0] / times[1]:.1f}x"))
    heading(f"Time per transform (ms, best of repeats, {args.clock} clock)")
    print_table(["N", "naive DFT ms", "our FFT ms", "np.fft ms", "DFT / FFT"], table)
    seconds = np.array(rows)
    sizes = 2.0 ** powers
    fit = powers >= args.fit_from
    heading(f"log-log slopes, fitted for N >= 2^{args.fit_from}")
    slopes = [loglog_slope(sizes[fit], seconds[fit, i]) for i in range(3)]
    for name, slope in zip(["naive DFT", "our FFT", "np.fft"], slopes):
        kv(f"slope ({name})", f"{slope:.2f}")
    print("saved", short_path(_plot_timing(sizes, seconds, slopes, args.clock)))


def _plot_timing(sizes, seconds, slopes, clock: str) -> str:
    fig, axes = new_figure(1, 1, row_height_in=3.6)
    ax = axes[0, 0]
    for i, name in enumerate(["naive DFT (matrix)", "our recursive FFT", "np.fft (C, pocketfft)"]):
        ax.loglog(sizes, seconds[:, i], "o-", color=SERIES_COLORS[i], markersize=5,
                  label=f"{name}: slope {slopes[i]:.2f}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("N (samples)")
    ax.set_ylabel(f"seconds per transform ({clock} clock)")
    ax.set_title("Naive DFT grows like N^2, the FFT like N log N", loc="left")
    ax.legend()
    return str(save_figure(fig, "fft_timing" if clock == "cpu" else f"fft_timing_{clock}"))


# ---------------------------------------------------------------- leakage (S7)
def leakage_stats(spectrum_db: np.ndarray, peak_bin: int) -> tuple[float, float]:
    """(energy outside peak +-1 bins as %, level 10 bins from the peak in dB re peak)."""
    power = 10 ** (spectrum_db / 10)
    near = slice(max(peak_bin - 1, 0), peak_bin + 2)
    outside = 100.0 * (1 - power[near].sum() / power.sum())
    far = min(peak_bin + 10, len(spectrum_db) - 1)
    return outside, float(spectrum_db[far] - spectrum_db[peak_bin])


def run_leakage(args) -> None:
    n_points = args.n
    n = np.arange(n_points)
    heading(f"One sine, N = {n_points} samples, bins 0..{n_points // 2}")
    rows, curves = [], {}
    for bin_position in args.bins:
        x = np.cos(2 * np.pi * bin_position * n / n_points)
        for window in args.windows:
            spectrum = fft(x * get_window(window, n_points))[: n_points // 2 + 1]
            level_db = magnitude_db(spectrum)
            peak = int(np.argmax(level_db))
            outside, far_db = leakage_stats(level_db, peak)
            rows.append((bin_position, window, peak, f"{outside:.2f}", f"{far_db:.1f}"))
            curves[(bin_position, window)] = level_db
    print_table(["sine at bin", "window", "peak bin", "% energy outside peak+-1",
                 "level 10 bins away dB"], rows)
    _peak_bin_check()
    two_tone = _two_tones(args.quiet_db)
    print("saved", short_path(_plot_leakage(curves, args, two_tone)))


def _peak_bin_check() -> None:
    heading("Which bin does 1 kHz land in? (16 kHz, n_fft 400)")
    x = synth.sine(1000.0, 0.025, ASR_RATE_HZ)
    spectrum = dft(x * get_window("hann", 400))[:201]
    peak = int(np.argmax(np.abs(spectrum)))
    kv("bin spacing fs / N", ASR_RATE_HZ / 400, "Hz")
    kv("peak bin", peak)
    kv("peak bin frequency", float(bin_freqs(400, ASR_RATE_HZ)[peak]), "Hz")


def _two_tones(quiet_db: float) -> dict:
    """Loud 1010 Hz tone plus a quiet 1520 Hz tone, 16 kHz, n_fft 400."""
    n_fft = 400
    t = np.arange(n_fft) / ASR_RATE_HZ
    quiet_amplitude = 10 ** (quiet_db / 20)
    x = np.cos(2 * np.pi * 1010 * t) + quiet_amplitude * np.cos(2 * np.pi * 1520 * t)
    loud_only = np.cos(2 * np.pi * 1010 * t)
    heading(f"Two tones: 1010 Hz at 0 dB and 1520 Hz at {quiet_db:.0f} dB (bin 38)")
    result, rows = {}, []
    for window in ["rect", "hann"]:
        w = get_window(window, n_fft)
        both = magnitude_db(dft(x * w)[:201])
        reference = np.max(np.abs(dft(x * w)[:201]))
        leak = magnitude_db(dft(loud_only * w)[:201], reference)
        rows.append((window, f"{both[38]:.1f}", f"{leak[38]:.1f}",
                     "yes" if both[38] - leak[38] > 6 else "no"))
        result[window] = both
    print_table(["window", "level at bin 38 dB", "leakage alone at bin 38 dB", "quiet tone visible?"], rows)
    return result


def _plot_leakage(curves: dict, args, two_tone: dict) -> str:
    fig, axes = new_figure(3, 1, row_height_in=2.4)
    for row, bin_position in enumerate(args.bins[:2]):
        ax = axes[row, 0]
        for i, window in enumerate(args.windows):
            level_db = curves[(bin_position, window)]
            ax.plot(np.arange(len(level_db)), np.maximum(level_db, -120), "o-", color=SERIES_COLORS[i],
                    markersize=3, linewidth=1.0, label=window)
        ax.set_ylim(-120, 5)
        ax.set_title(f"Sine at bin {bin_position} (N = {args.n})", loc="left")
        ax.set_xlabel("bin k")
        ax.set_ylabel("dB re peak")
        ax.legend(loc="upper right")
    ax = axes[2, 0]
    freqs = bin_freqs(400, ASR_RATE_HZ)
    for i, window in enumerate(["rect", "hann"]):
        plot_spectrum(ax, freqs, two_tone[window], window, SERIES_COLORS[i])
    ax.axvline(1520, color="#9ca3af", linewidth=0.8, linestyle=":")
    ax.set_xlim(0, 4000)
    ax.set_ylim(-140, 5)
    ax.set_title(f"Loud 1010 Hz + quiet 1520 Hz at {args.quiet_db:.0f} dB (dotted line)", loc="left")
    ax.legend(loc="upper right")
    return str(save_figure(fig, "leakage"))


# ---------------------------------------------------------------- stft (S8, S15)
def run_stft(args) -> None:
    import librosa  # verification only

    x, rate_hz = load_at_rate(args.input, ASR_RATE_HZ)
    win_length = args.win_length or args.n_fft
    heading(f"STFT of {args.input.name} at {rate_hz} Hz ({len(x)} samples)")
    kv("n_fft / win_length / hop", f"{args.n_fft} / {win_length} / {args.hop}", "samples")
    kv("window length", 1000 * win_length / rate_hz, "ms")
    kv("hop", 1000 * args.hop / rate_hz, "ms")
    kv("bin spacing fs / n_fft", rate_hz / args.n_fft, "Hz")
    kv("frames predicted 1 + floor(N / hop)", n_frames_for(len(x), args.n_fft, args.hop, not args.no_center))
    start = time.perf_counter()
    ours = stft(x, args.n_fft, args.hop, win_length, args.window, not args.no_center, args.engine)
    kv(f"our STFT shape (engine {args.engine})", ours.shape, f"in {1000 * (time.perf_counter() - start):.1f} ms")
    theirs = librosa.stft(x, n_fft=args.n_fft, hop_length=args.hop, win_length=win_length,
                          window=_librosa_window(args.window), center=not args.no_center,
                          pad_mode="constant")
    kv("librosa.stft shape", theirs.shape)
    kv("max |ours - librosa|", f"{np.max(np.abs(ours - theirs)):.2e}")
    _scipy_parity(x, ours, args, win_length)
    peak_bin = np.argmax(np.abs(stft(synth.sine(1000.0, 0.1, rate_hz), args.n_fft, args.hop,
                                     win_length, args.window)[:, 2]))
    kv("1 kHz test tone peaks at bin", int(peak_bin), f"= {peak_bin * rate_hz / args.n_fft:.2f} Hz")
    rebuilt = istft(ours, args.hop, win_length, args.window, not args.no_center, len(x))
    kv("istft(stft(x)) SNR (stretch)", quant.snr_db(x, rebuilt), "dB")


def _librosa_window(name: str):
    """Our window names in SciPy's spelling (librosa passes them to scipy.signal.get_window)."""
    if name == "rect":
        return "boxcar"
    if name == "kaiser":
        return ("kaiser", 5.0)
    return name


def _scipy_parity(x: np.ndarray, ours: np.ndarray, args, win_length: int) -> None:
    import scipy.signal  # verification only

    if args.no_center or win_length != args.n_fft or args.window == "kaiser":
        kv("max |ours - scipy.signal.stft|", "skipped (needs centring and win_length == n_fft)")
        return
    window = _librosa_window(args.window)
    _, _, Z = scipy.signal.stft(x, nperseg=args.n_fft, noverlap=args.n_fft - args.hop,
                                window=window, boundary="zeros", padded=True)
    Z = Z * scipy.signal.get_window(window, args.n_fft).sum()   # SciPy divides by sum(window)
    n_common = min(Z.shape[1], ours.shape[1])
    kv("max |ours - scipy.signal.stft x sum(w)|", f"{np.max(np.abs(ours[:, :n_common] - Z[:, :n_common])):.2e}")


# ---------------------------------------------------------------- tradeoff (S8)
def run_tradeoff(args) -> None:
    rate_hz = ASR_RATE_HZ
    test_chirp = synth.chirp(100.0, 7000.0, 2.0, rate_hz)
    voice, _ = load_at_rate(args.input, rate_hz)
    heading("Time vs frequency resolution at 16 kHz (hop = n_fft / 4)")
    rows = []
    for n_fft in args.n_ffts:
        rows.append((n_fft, 1000 * n_fft / rate_hz, rate_hz / n_fft, 1000 * (n_fft // 4) / rate_hz,
                     stft(test_chirp, n_fft, n_fft // 4, engine="numpy").shape[1]))
    print_table(["n_fft", "window ms", "bin spacing Hz", "hop ms", "chirp frames"], rows)
    fig, axes = new_figure(2, len(args.n_ffts), row_height_in=2.8)
    for col, n_fft in enumerate(args.n_ffts):
        for row, (signal, name) in enumerate([(test_chirp, "chirp 100 -> 7000 Hz"), (voice[: 3 * rate_hz], "speech")]):
            power_db = spectrogram_db(stft(signal, n_fft, n_fft // 4, engine="numpy"))
            plot_spectrogram(axes[row, col], power_db, rate_hz, n_fft // 4,
                             f"{name}, n_fft {n_fft} ({1000 * n_fft / rate_hz:.0f} ms)")
    print("saved", short_path(save_figure(fig, "stft_tradeoff")))


# ---------------------------------------------------------------- spectro (deliverable 8)
def run_spectro(args) -> None:
    x, rate_hz = load_at_rate(args.input, args.sr)
    win_length = args.win_length or args.n_fft
    spectrum = stft(x, args.n_fft, args.hop, win_length, args.window, True, args.engine)
    power_db = spectrogram_db(spectrum, args.top_db)
    heading(f"Spectrogram of {short_path(args.input)}")
    kv("sample rate", rate_hz, "Hz")
    kv("duration", io.duration_s(x, rate_hz), "s")
    kv("window / hop", f"{1000 * win_length / rate_hz:.1f} ms / {1000 * args.hop / rate_hz:.1f} ms")
    kv("bins x frames", spectrum.shape)
    kv("bin spacing", rate_hz / args.n_fft, "Hz")
    kv("dynamic range shown", args.top_db, "dB")
    fig, axes = new_figure(2, 1, row_height_in=2.4, gridspec_kw={"height_ratios": [1, 2]})
    plot_waveform(axes[0, 0], x, rate_hz, f"{getattr(args.input, 'name', args.input)} ({rate_hz} Hz)")
    image = plot_spectrogram(axes[1, 0], power_db, rate_hz, args.hop,
                             f"n_fft {args.n_fft}, hop {args.hop}, {args.window} window",
                             args.fmax, args.top_db)
    add_colorbar(fig, image, axes[1, 0])
    axes[0, 0].set_xlim(0, len(x) / rate_hz)
    print("saved", short_path(save_figure(fig, "spectro", args.out)))


# ---------------------------------------------------------------- griffinlim (S15)
def run_griffinlim(args) -> None:
    x, rate_hz = load_at_rate(args.input, ASR_RATE_HZ)
    x = x[: 3 * rate_hz]
    magnitude = np.abs(stft(x, args.n_fft, args.hop, engine="numpy"))
    rebuilt, convergence = griffin_lim(magnitude, args.iters, args.hop, length=len(x))
    heading(f"Griffin-Lim on 3 s of speech, n_fft {args.n_fft}, hop {args.hop}")
    rows = [(i, f"{convergence[i - 1]:.3f}") for i in [1, 2, 4, 8, 16, 32, 64] if i <= args.iters]
    print_table(["iteration", "spectral convergence"], rows)
    zero_phase = istft(magnitude.astype(complex), args.hop, length=len(x))
    path = io.write_wav(OUTPUT_DIR / "griffinlim.wav", rebuilt / max(1e-9, np.max(np.abs(rebuilt))) * 0.7, rate_hz)
    io.write_wav(OUTPUT_DIR / "zero_phase.wav", zero_phase / np.max(np.abs(zero_phase)) * 0.7, rate_hz)
    print(f"wrote {path.name} (phase recovered) and zero_phase.wav (phase thrown away): listen to both")
    fig, axes = new_figure(1, 1, row_height_in=3.0)
    axes[0, 0].plot(np.arange(1, args.iters + 1), convergence, "o-", color=SERIES_COLORS[0], markersize=3)
    axes[0, 0].set_xlabel("iteration")
    axes[0, 0].set_ylabel("|| |STFT(x)| - M || / ||M||")
    axes[0, 0].set_title("Griffin-Lim: magnitude error falls as the phase guess improves", loc="left")
    print("saved", short_path(save_figure(fig, "griffinlim")))
