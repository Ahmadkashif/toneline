"""Milestone demos M1 and M2: WAV round trips, test signals, quantization, bitrate.

What it is: the code behind four CLI subcommands, each printing labelled
numbers and saving a figure to outputs/:
  roundtrip  (M1, stop S1)  int16 <-> float <-> WAV bytes, checked against soundfile
  synth      (M1, stop S2)  sine, square, vowel, chirp, noise, speech-like
  quant      (M2, stop S3)  SNR vs bits against 6.02 N + 1.76 dB; 4-bit and 8-bit speech
  bitrate    (M2, stop S4)  bitrate table and 20 ms frame arithmetic

Why it exists: these are the experiments you run instead of writing code.
Every knob is a flag (see `python -m p01_phoneline <cmd> --help`).
"""
from __future__ import annotations

import numpy as np

from p01_phoneline import ASR_RATE_HZ, MIC_RATE_HZ, PHONE_RATE_HZ, TWILIO_FRAME_MS
from p01_phoneline import io, quant, synth
from p01_phoneline.console import heading, kv, print_table, short_path
from p01_phoneline.fourier import fft, next_power_of_two
from p01_phoneline.frames import (base64_chars, frame_bytes, message_json_bytes,
                                  pack_media_messages)
from p01_phoneline.plots import (OUTPUT_DIR, SERIES_COLORS, magnitude_db, new_figure,
                                 plot_spectrum, plot_waveform, save_figure)
from p01_phoneline.windows import hann

EDGE_VALUES = [-1.0, -0.5, 0.0, 0.5, 32767 / 32768, 1.0, 1.2]


# ---------------------------------------------------------------- roundtrip (S1)
def run_roundtrip(args) -> None:
    import soundfile  # verification only

    heading(f"Reading {short_path(args.input)}")
    codes, rate_hz = io.read_wav_int16(args.input)
    ours, _ = io.read_wav(args.input)
    theirs, _ = soundfile.read(str(args.input), dtype="float32")
    kv("sample rate", rate_hz, "Hz")
    kv("samples", len(codes))
    kv("duration", io.duration_s(codes, rate_hz), "s")
    loudest = int(np.argmax(np.abs(codes)))
    kv(f"int16 codes at samples {loudest}..{loudest + 3}", list(map(int, codes[loudest:loudest + 4])))
    kv("the same codes as little-endian bytes", codes[loudest:loudest + 4].astype("<i2").tobytes().hex(" "))
    kv("as floats (code / 32768)", [round(float(v), 6) for v in ours[loudest:loudest + 4]])
    kv("max |ours - soundfile|", f"{float(np.max(np.abs(ours - theirs))):.1e}")
    kv("peak level", quant.peak_dbfs(ours), "dBFS")
    kv("RMS level", quant.rms_dbfs(ours), "dBFS")
    kv("clipped samples (|x| >= 0.999)", quant.count_clipped(ours))
    _roundtrip_checks(codes, rate_hz)
    _edge_values()
    print("saved", short_path(_plot_waveform(ours, rate_hz, args.input)))


def _roundtrip_checks(codes: np.ndarray, rate_hz: int) -> None:
    heading("Round trips")
    every_code = np.arange(-32768, 32768).astype(np.int16)
    back = io.float_to_int16(io.int16_to_float(every_code))
    kv("int16 -> float -> int16, codes that changed", int(np.sum(back != every_code)), "of 65536")
    path = OUTPUT_DIR / "roundtrip.wav"
    io.write_wav(path, io.int16_to_float(codes), rate_hz)
    reread, _ = io.read_wav_int16(path)
    kv("write WAV -> read WAV, codes that changed", int(np.sum(reread != codes)), f"of {len(codes)}")


def _edge_values() -> None:
    heading("float -> int16 at the edges")
    rows = []
    for value in EDGE_VALUES:
        clipped = int(io.float_to_int16(np.array([value]))[0])
        wrapped = int(io.float_to_int16(np.array([value]), clip=False)[0])
        rows.append((f"{value:.5f}", clipped, wrapped))
    print_table(["float in", "int16 (clip)", "int16 (no clip: wraps)"], rows)


def _plot_waveform(x: np.ndarray, rate_hz: int, name) -> str:
    fig, axes = new_figure(2, 1)
    plot_waveform(axes[0, 0], x, rate_hz, f"Whole file: {getattr(name, 'name', name)}")
    start = int(np.argmax(np.abs(x)))
    window = x[start:start + int(0.004 * rate_hz)]
    t_ms = 1000.0 * (start + np.arange(len(window))) / rate_hz
    ax = axes[1, 0]
    ax.plot(t_ms, window, color=SERIES_COLORS[0], linewidth=1.0)
    ax.plot(t_ms, window, "o", color=SERIES_COLORS[0], markersize=3)
    ax.set_title(f"Zoom: 4 ms starting at the loudest sample, one dot per sample ({rate_hz} Hz)",
                 loc="left")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("amplitude")
    return str(save_figure(fig, "waveform"))


# ---------------------------------------------------------------- synth (S2)
def make_signal(kind: str, args) -> np.ndarray:
    if kind == "sine":
        return synth.sine(args.freq, args.seconds, args.sr, amplitude=0.5)
    if kind == "square":
        return synth.square(args.freq, args.seconds, args.sr)
    if kind == "chirp":
        return synth.chirp(100.0, 0.45 * args.sr, args.seconds, args.sr)
    if kind == "noise":
        return synth.white_noise(args.seconds, args.sr)
    if kind == "vowel":
        return synth.vowel(args.freq, args.seconds, args.sr)
    if kind == "speech":
        return synth.speechlike(args.sr)
    raise ValueError(kind)


def strongest_frequency(x: np.ndarray, rate_hz: int) -> float:
    """Frequency of the largest FFT bin of a Hann-windowed chunk (resolution fs / N)."""
    n_fft = min(next_power_of_two(len(x)) // 2, 65536)
    chunk = x[:n_fft] * hann(n_fft)
    spectrum = np.abs(fft(chunk)[: n_fft // 2 + 1])
    return float(np.argmax(spectrum) * rate_hz / n_fft)


def run_synth(args) -> None:
    kinds = ["sine", "square", "vowel", "chirp", "noise", "speech"] if args.kind == "all" else [args.kind]
    rows = []
    for kind in kinds:
        x = make_signal(kind, args)
        path = io.write_wav(OUTPUT_DIR / f"synth_{kind}.wav", x, args.sr)
        n_fft = min(next_power_of_two(len(x)) // 2, 65536)
        rows.append((kind, len(x), io.duration_s(x, args.sr), quant.peak_dbfs(x),
                     quant.rms_dbfs(x), strongest_frequency(x, args.sr), args.sr / n_fft, path.name))
    heading(f"Signals at {args.sr} Hz (freq {args.freq} Hz where it applies)")
    print_table(["kind", "samples", "seconds", "peak dBFS", "RMS dBFS", "strongest bin Hz",
                 "bin spacing Hz", "file"], rows)
    print("files are in", short_path(OUTPUT_DIR))
    print("saved", short_path(_plot_synth(args)))


def _plot_synth(args) -> str:
    rate_hz = args.sr
    fig, axes = new_figure(4, 2, row_height_in=2.0)
    for row, kind in enumerate(["sine", "square", "vowel", "speech"]):
        x = make_signal(kind, args)
        start = int(0.45 * rate_hz) if kind == "speech" else 0
        piece = x[start:start + int(0.010 * rate_hz)]
        plot_waveform(axes[row, 0], piece, rate_hz, f"{kind}: first 10 ms" if kind != "speech"
                      else "speech-like: 10 ms of the vowel 'a'", start_s=start / rate_hz)
        n_fft = 131072 if kind == "speech" else 16384      # speech: the whole 2.5 s clip
        chunk = np.zeros(n_fft)
        chunk[: min(n_fft, len(x))] = x[:n_fft]
        chunk = chunk * hann(n_fft)
        spectrum = fft(chunk)[: n_fft // 2 + 1]
        freqs = np.arange(n_fft // 2 + 1) * rate_hz / n_fft
        plot_spectrum(axes[row, 1], freqs, magnitude_db(spectrum), kind, SERIES_COLORS[0])
        axes[row, 1].set_xlim(0, min(12000, rate_hz / 2))
        axes[row, 1].set_ylim(-100, 5)
        axes[row, 1].set_title(f"{kind}: spectrum (dB re strongest bin)", loc="left")
    return str(save_figure(fig, "synth"))


# ---------------------------------------------------------------- quant (S3)
def measured_sine_snr(bits: int, freq_hz: float, amplitude: float | None) -> tuple[float, float]:
    """Quantize a 1 s sine at 48 kHz; return (amplitude used, SNR in dB)."""
    amplitude = quant.largest_code_amplitude(bits) if amplitude is None else amplitude
    x = synth.sine(freq_hz, 1.0, MIC_RATE_HZ, amplitude)
    return amplitude, quant.snr_db(x, quant.quantize(x, bits))


def run_quant(args) -> None:
    heading(f"Full-scale sine at {args.freq} Hz, 48 kHz, 1 s")
    rows, speech_rows = [], []
    speech, rate_hz = io.load_audio(args.input)
    for bits in args.bits:
        amplitude, snr = measured_sine_snr(bits, args.freq, args.amplitude)
        theory = quant.theoretical_snr_db(bits)
        rows.append((bits, 2 ** bits, f"{quant.step_size(bits):.2e}", f"{amplitude:.5f}",
                     snr, theory, snr - theory))
        speech_rows.append((bits, quant.snr_db(speech, quant.quantize(speech, bits))))
    print_table(["bits", "levels", "step", "amplitude", "measured SNR dB",
                 "6.02N+1.76 dB", "diff dB"], rows)
    heading(f"Speech: {args.input.name} (peak {quant.peak_dbfs(speech):.1f} dBFS, "
            f"RMS {quant.rms_dbfs(speech):.1f} dBFS)")
    print_table(["bits", "speech SNR dB"], speech_rows)
    for bits in args.listen_bits:
        path = io.write_wav(OUTPUT_DIR / f"speech_{bits}bit.wav", quant.quantize(speech, bits), rate_hz)
        print(f"wrote {path.name}: the same speech rounded to {bits} bits (listen to it)")
    print("saved", short_path(_plot_quant(rows, speech_rows, args.freq)))


def _plot_quant(rows, speech_rows, freq_hz: float) -> str:
    fig, axes = new_figure(1, 2, row_height_in=3.2)
    bits = [r[0] for r in rows]
    ax = axes[0, 0]
    ax.plot(bits, [r[5] for r in rows], color=SERIES_COLORS[1], linestyle="--", label="6.02 N + 1.76")
    ax.plot(bits, [r[4] for r in rows], "o-", color=SERIES_COLORS[0], markersize=5, label="sine, measured")
    ax.plot(bits, [r[1] for r in speech_rows], "s-", color=SERIES_COLORS[2], markersize=5,
            label="speech, measured")
    ax.set_xlabel("bits per sample (N)")
    ax.set_ylabel("SNR (dB)")
    ax.set_title("Each extra bit buys about 6 dB", loc="left")
    ax.legend()
    ax = axes[0, 1]
    t = np.arange(96) / MIC_RATE_HZ
    x = 0.875 * np.sin(2 * np.pi * freq_hz * 2 * t)
    ax.plot(1000 * t, x, color=SERIES_COLORS[0], label="sine")
    ax.step(1000 * t, quant.quantize(x, 3), where="mid", color=SERIES_COLORS[1], label="3-bit (8 levels)")
    ax.plot(1000 * t, x - quant.quantize(x, 3), color=SERIES_COLORS[2], linewidth=1.0,
            label="error (never more than half a step)")
    ax.set_xlabel("time (ms)")
    ax.set_title("Quantization = rounding to a staircase", loc="left")
    ax.legend(loc="lower left")
    return str(save_figure(fig, "quant_snr"))


# ---------------------------------------------------------------- bitrate (S4)
BITRATE_FORMATS = [
    ("G.711 mu-law (phone)", PHONE_RATE_HZ, 8, 1),
    ("PCM16 8 kHz mono", PHONE_RATE_HZ, 16, 1),
    ("PCM16 16 kHz mono (ASR)", ASR_RATE_HZ, 16, 1),
    ("PCM16 24 kHz mono (TTS)", 24_000, 16, 1),
    ("PCM16 48 kHz mono (mic)", MIC_RATE_HZ, 16, 1),
    ("PCM16 48 kHz stereo", MIC_RATE_HZ, 16, 2),
]


def run_bitrate(args) -> None:
    frame_ms = args.frame_ms
    heading("Bitrate = sample rate x bits per sample x channels")
    rows = [(name, rate, bits, ch, quant.bitrate_kbps(rate, bits, ch),
             int(quant.bitrate_kbps(rate, bits, ch) * 1000 / 8))
            for name, rate, bits, ch in BITRATE_FORMATS]
    print_table(["format", "Hz", "bits", "ch", "kbps", "bytes/s"], rows)
    heading(f"One {frame_ms} ms frame")
    rows = []
    for name, rate, bits, ch in BITRATE_FORMATS[:4]:
        n_bytes = frame_bytes(rate, frame_ms, bits // 8) * ch
        rows.append((name, rate * frame_ms // 1000, n_bytes, base64_chars(n_bytes),
                     1000 // frame_ms, base64_chars(n_bytes) * 8 * 1000 / frame_ms / 1000))
    print_table(["format", "samples", "bytes", "base64 chars", "frames/s", "base64 kbps"], rows)
    message = pack_media_messages(bytes([0xFF]) * frame_bytes(PHONE_RATE_HZ, frame_ms, 1), frame_ms)[0]
    json_bytes = message_json_bytes(message)
    heading("Twilio-shaped JSON message for one mu-law frame")
    kv("JSON text per message", json_bytes, "bytes")
    kv("messages per second", 1000 // frame_ms)
    kv("JSON text per second", json_bytes * 1000 / frame_ms * 8 / 1000, "kbps (one direction)")
    kv("overhead vs raw 64 kbps mu-law", 100.0 * (json_bytes * 8 * 1000 / frame_ms / 64000 - 1), "%")
