"""The phone line, end to end: 48 kHz mic -> 8 kHz mu-law -> 20 ms base64 frames -> 16 kHz.

What it is: `run_chain` pushes one recording through every conversion a
caller's voice suffers on its way to a phone agent's speech recognizer, and
measures bitrate and SNR at each stage:

  1 mic capture         48 kHz PCM16 (optionally re-levelled, or damaged by a fault)
  2 ASR copy            48k -> 16k: what a wideband (WebRTC) agent would hear
  3 phone band          48k -> 8k: the anti-aliasing low-pass plus decimation
  4 codec bytes         G.711 mu-law (or textbook mu-law, or linear 8-bit)
  5 Twilio frames       160-byte chunks, base64, JSON (lossless, unless frames drop)
  6 decoded at agent    bytes -> float, still 8 kHz
  7 back to 16k         what the ASR model actually receives

Faults (--inject) reproduce real production bugs: clipping, int16 overflow,
byte-swapped PCM, 8 kHz audio handed to a 16 kHz model, and dropped frames.

Why it exists in a voice agent: "it works on WebRTC but not on the phone" is
one of the most common voice-agent failures. This chain shows exactly which
stage costs what, in dB and in kbps.

Tour stop: S14 (and every entry in the "Break it" section).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from p01_phoneline import ASR_RATE_HZ, MIC_RATE_HZ, PHONE_RATE_HZ, TWILIO_FRAME_MS, io, quant
from p01_phoneline.console import heading, kv, print_table, short_path
from p01_phoneline.demo_codec import codec_roundtrip
from p01_phoneline.demo_rates import band_energy_percent
from p01_phoneline.frames import message_json_bytes, pack_media_messages, unpack_media_messages
from p01_phoneline.g711 import MULAW_SILENCE_BYTE, g711_ulaw_decode
from p01_phoneline.plots import new_figure, plot_spectrogram, save_figure
from p01_phoneline.resample import resample_to
from p01_phoneline.stft import spectrogram_db, stft

INJECTIONS = ("none", "clipping", "overflow", "byteswap", "wrong-rate", "drop-frames")
CODECS = ("g711", "mulaw", "linear8")
FAULT_GAIN_DB = 12.0       # a mic preamp turned up 4x too far
DROP_FRACTION = 0.10       # 10% of media messages lost
SILENCE_BYTE = {"g711": MULAW_SILENCE_BYTE, "mulaw": 128, "linear8": 128}


@dataclass
class ChainConfig:
    codec: str = "g711"
    level_dbfs: float | None = None
    antialias: bool = True
    frame_ms: int = TWILIO_FRAME_MS
    num_taps: int | None = None
    window: str = "hann"
    inject: str = "none"
    seed: int = 0


@dataclass
class ChainResult:
    rows: list = field(default_factory=list)       # one printed row per stage
    signals: dict = field(default_factory=dict)    # name -> (samples, rate Hz)
    notes: list = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)


def decode_bytes(codes: np.ndarray, codec: str) -> np.ndarray:
    if codec == "g711":
        return io.int16_to_float(g711_ulaw_decode(codes)).astype(np.float64)
    if codec == "mulaw":
        return quant.mulaw_decode(codes)
    return quant.linear8_decode(codes)


# [S14] stage 1: the microphone, where clipping and overflow faults happen
def intended_signal(x48: np.ndarray, config: ChainConfig) -> np.ndarray:
    """What the mic should capture: the input, 12 dB hotter when a gain fault is injected."""
    if config.inject in ("clipping", "overflow"):
        return x48 * 10 ** (FAULT_GAIN_DB / 20)
    return x48


def mic_stage(intended: np.ndarray, config: ChainConfig, result: ChainResult) -> np.ndarray:
    """Return the int16-quantized mic signal (damaged if a mic fault is injected)."""
    if config.inject == "clipping":
        mic = io.int16_to_float(io.float_to_int16(np.clip(intended, -1.0, 1.0)))
    elif config.inject == "overflow":
        mic = io.int16_to_float(io.float_to_int16(intended, clip=False))
    else:
        mic = io.int16_to_float(io.float_to_int16(intended))
    mic = mic.astype(np.float64)
    result.notes.append(f"mic: peak {quant.peak_dbfs(mic):.1f} dBFS, RMS {quant.rms_dbfs(mic):.1f} dBFS, "
                        f"{quant.count_clipped(mic)} samples at full scale")
    result.rows.append(("1 mic capture", MIC_RATE_HZ, "PCM16", quant.bitrate_kbps(MIC_RATE_HZ, 16),
                        quant.snr_db(intended, mic), "intended signal (before int16)"))
    return mic


# [S14] stages 2 and 3: two resampled copies, checked against SciPy
def resample_stages(mic: np.ndarray, config: ChainConfig, result: ChainResult) -> tuple[np.ndarray, np.ndarray]:
    asr16 = resample_to(mic, MIC_RATE_HZ, ASR_RATE_HZ, num_taps=config.num_taps, window=config.window)
    phone8 = resample_to(mic, MIC_RATE_HZ, PHONE_RATE_HZ, num_taps=config.num_taps,
                         window=config.window, antialias=config.antialias)
    check_start = time.perf_counter()   # SciPy references are checks, not part of the pipeline
    import scipy.signal  # verification only

    asr16_reference = scipy.signal.resample_poly(mic, 1, 3)
    phone8_reference = scipy.signal.resample_poly(mic, 1, 6)
    result.timings_ms["checks"] = result.timings_ms.get("checks", 0.0) + 1000 * (time.perf_counter() - check_start)
    result.rows.append(("2 ASR copy 48k->16k", ASR_RATE_HZ, "PCM16", quant.bitrate_kbps(ASR_RATE_HZ, 16),
                        quant.snr_db(asr16_reference, asr16), "scipy resample_poly of 1"))
    label = "3 phone band 48k->8k" + ("" if config.antialias else " NAIVE")
    result.rows.append((label, PHONE_RATE_HZ, "PCM16", quant.bitrate_kbps(PHONE_RATE_HZ, 16),
                        quant.snr_db(phone8_reference, phone8), "scipy resample_poly of 1"))
    return asr16, phone8


# [S14] stages 4 to 6: codec bytes, Twilio frames, decode at the agent
def codec_and_frames(phone8: np.ndarray, config: ChainConfig, result: ChainResult) -> np.ndarray:
    codes, decoded_direct = codec_roundtrip(phone8, config.codec)
    result.rows.append((f"4 {config.codec} bytes", PHONE_RATE_HZ, "8-bit codes", quant.bitrate_kbps(PHONE_RATE_HZ, 8),
                        quant.snr_db(phone8, decoded_direct), "stage 3 (codec noise)"))
    messages = pack_media_messages(codes.tobytes(), config.frame_ms, pad_byte=SILENCE_BYTE[config.codec])
    if config.inject == "drop-frames":
        messages = drop_messages(messages, config, result)
    received = np.frombuffer(unpack_media_messages(messages), dtype=np.uint8)[: len(codes)]
    wire_kbps = message_json_bytes(messages[0]) * 8 * (1000 / config.frame_ms) / 1000
    result.rows.append((f"5 frames {config.frame_ms} ms base64", PHONE_RATE_HZ, "JSON text", wire_kbps,
                        quant.snr_db(decoded_direct, decode_bytes(received, config.codec)),
                        f"stage 4 ({len(messages)} messages)"))
    decoded = decode_bytes(received, config.codec)
    result.rows.append(("6 decoded at agent", PHONE_RATE_HZ, "float", float("nan"),
                        quant.snr_db(phone8, decoded), "stage 3"))
    return decoded


def drop_messages(messages: list[dict], config: ChainConfig, result: ChainResult) -> list[dict]:
    """Replace a random 10% of frames with silence (what a jitter buffer plays for a lost packet)."""
    rng = np.random.default_rng(config.seed)
    lost = rng.random(len(messages)) < DROP_FRACTION
    frame_len = PHONE_RATE_HZ * config.frame_ms // 1000
    silence = pack_media_messages(bytes([SILENCE_BYTE[config.codec]]) * frame_len,
                                  config.frame_ms)[0]["media"]["payload"]
    for message, is_lost in zip(messages, lost):
        if is_lost:
            message["media"]["payload"] = silence
    result.notes.append(f"frames: {int(lost.sum())} of {len(messages)} messages lost and replaced by silence")
    return messages


# [S14] stage 7: back to 16 kHz for the recognizer (where rate and byte-order faults happen)
def output_stage(decoded8: np.ndarray, config: ChainConfig, result: ChainResult) -> tuple[np.ndarray, int]:
    if config.inject == "wrong-rate":
        result.notes.append("output: 8 kHz samples handed to a 16 kHz consumer WITHOUT resampling")
        return decoded8, ASR_RATE_HZ
    out16 = resample_to(decoded8, PHONE_RATE_HZ, ASR_RATE_HZ, num_taps=config.num_taps, window=config.window)
    if config.inject == "byteswap":
        little_endian_bytes = io.float_to_int16(out16).astype("<i2").tobytes()
        out16 = io.int16_to_float(np.frombuffer(little_endian_bytes, dtype=io.BIG_ENDIAN_INT16)).astype(np.float64)
        result.notes.append("output: PCM16 bytes read back as big-endian (wrong byte order)")
    return out16, ASR_RATE_HZ


def run_chain(x: np.ndarray, rate_hz: int, config: ChainConfig) -> ChainResult:
    result = ChainResult()
    start = time.perf_counter()
    x48 = resample_to(x, rate_hz, MIC_RATE_HZ) if rate_hz != MIC_RATE_HZ else np.asarray(x, dtype=np.float64)
    if rate_hz != MIC_RATE_HZ:
        result.notes.append(f"input was {rate_hz} Hz: upsampled to {MIC_RATE_HZ} Hz to play the 48 kHz mic "
                            f"(adds nothing above {rate_hz // 2} Hz)")
    if config.level_dbfs is not None:
        x48 = quant.set_peak_dbfs(x48, config.level_dbfs)
    x48 = intended_signal(x48, config)   # the clean reference every later SNR compares with
    mic = mic_stage(x48, config, result)
    asr16, phone8 = resample_stages(mic, config, result)
    decoded8 = codec_and_frames(phone8, config, result)
    out, out_rate_hz = output_stage(decoded8, config, result)
    result.timings_ms["chain"] = 1000 * (time.perf_counter() - start) - result.timings_ms.get("checks", 0.0)
    result.signals.update({"mic": (mic, MIC_RATE_HZ), "asr16": (asr16, ASR_RATE_HZ),
                           "decoded8": (decoded8, PHONE_RATE_HZ), "out": (out, out_rate_hz),
                           "clean48": (x48, MIC_RATE_HZ)})
    add_output_row(result, config)
    return result


def add_output_row(result: ChainResult, config: ChainConfig) -> None:
    out, _ = result.signals["out"]
    clean_asr16 = resample_to(result.signals["clean48"][0], MIC_RATE_HZ, ASR_RATE_HZ,
                              num_taps=config.num_taps, window=config.window)
    n = min(len(out), len(clean_asr16))
    result.rows.append(("7 back to 16k for ASR", ASR_RATE_HZ, "PCM16", quant.bitrate_kbps(ASR_RATE_HZ, 16),
                        quant.snr_db(clean_asr16[:n], out[:n]), "clean 16k copy (no phone line)"))
    result.signals["clean_asr16"] = (clean_asr16, ASR_RATE_HZ)


# [S14] where did the dB go? Split the end-to-end loss into band loss and codec noise.
def explain_losses(result: ChainResult, config: ChainConfig) -> None:
    clean48 = result.signals["clean48"][0]
    clean16 = result.signals["clean_asr16"][0]
    band_only = resample_to(resample_to(clean48, MIC_RATE_HZ, PHONE_RATE_HZ, num_taps=config.num_taps,
                                        window=config.window),
                            PHONE_RATE_HZ, ASR_RATE_HZ, num_taps=config.num_taps, window=config.window)
    out = result.signals["out"][0]
    n = min(len(out), len(band_only))
    heading("Where the dB went (stage 7 vs the clean 16 kHz copy)")
    kv("energy of the clean 16k copy above 4 kHz", band_energy_percent(clean16, ASR_RATE_HZ, 4000), "%")
    kv("band loss alone (16k vs 16k->8k->16k, no codec)", quant.snr_db(clean16, band_only), "dB SNR")
    kv("codec + frames + faults alone (vs that copy)", quant.snr_db(band_only[:n], out[:n]), "dB SNR")


def spectral_centroid_hz(x: np.ndarray, rate_hz: int) -> float:
    """Power-weighted mean frequency: doubles if every frequency doubles."""
    power = np.abs(stft(x, 512, 128, engine="numpy")) ** 2
    freqs = np.arange(power.shape[0]) * rate_hz / 512
    return float(np.sum(freqs[:, None] * power) / np.sum(power))


def report_wrong_rate(result: ChainResult) -> None:
    decoded8, _ = result.signals["decoded8"]
    clean48, _ = result.signals["clean48"]
    heading("Wrong-rate symptom")
    kv("input duration", io.duration_s(clean48, MIC_RATE_HZ), "s")
    kv("duration the 16 kHz model hears", io.duration_s(decoded8, ASR_RATE_HZ), "s")
    kv("spectral centroid, played at 8 kHz", spectral_centroid_hz(decoded8, PHONE_RATE_HZ), "Hz")
    kv("spectral centroid, played at 16 kHz", spectral_centroid_hz(decoded8, ASR_RATE_HZ), "Hz")


def plot_chain(result: ChainResult, out_path, fmax_hz: float) -> str:
    panels = [("mic", "1 mic capture"), ("asr16", "2 ASR copy (wideband 16 kHz)"),
              ("decoded8", "6 decoded at the agent (8 kHz)"), ("out", "7 back to 16 kHz for ASR")]
    fig, axes = new_figure(len(panels), 1, row_height_in=1.9)
    for row, (key, title) in enumerate(panels):
        x, rate_hz = result.signals[key]
        hop = rate_hz // 100                      # 10 ms
        power_db = spectrogram_db(stft(x, 4 * hop, hop, engine="numpy"))
        plot_spectrogram(axes[row, 0], power_db, rate_hz, hop, f"{title}, {rate_hz} Hz")
        axes[row, 0].set_ylim(0, fmax_hz)
        if row < len(panels) - 1:
            axes[row, 0].set_xlabel("")
    return str(save_figure(fig, "phoneline", out_path))


def run_phoneline(args) -> None:
    """CLI entry: python -m p01_phoneline phoneline in.wav out.wav [flags]."""
    x, rate_hz = io.load_audio(args.input)
    config = ChainConfig(codec=args.codec, level_dbfs=args.level_dbfs, antialias=not args.no_antialias,
                         frame_ms=args.frame_ms, num_taps=args.taps, window=args.window, inject=args.inject)
    result = run_chain(x, rate_hz, config)
    heading(f"phoneline: {args.input.name} ({rate_hz} Hz, {io.duration_s(x, rate_hz):.2f} s), "
            f"codec {config.codec}, inject {config.inject}")
    for note in result.notes:
        print("note:", note)
    rows = [(name, rate, fmt, "-" if np.isnan(kbps) else f"{kbps:.1f}", snr, versus)
            for name, rate, fmt, kbps, snr, versus in result.rows]
    print_table(["stage", "Hz", "format", "kbps", "SNR dB", "measured against"], rows)
    if config.inject == "wrong-rate":
        report_wrong_rate(result)
    else:
        explain_losses(result, config)
    out, out_rate_hz = result.signals["out"]
    io.write_wav(args.output, out, out_rate_hz)
    audio_s = io.duration_s(x, rate_hz)
    kv("processing time, stages 1-7 (checks excluded)", result.timings_ms["chain"], "ms")
    kv("real-time factor (processing / audio)", result.timings_ms["chain"] / 1000 / audio_s)
    print("wrote", short_path(args.output), f"({out_rate_hz} Hz)")
    print("saved", short_path(plot_chain(result, args.plot, args.fmax)))
