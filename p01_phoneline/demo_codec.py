"""Milestone demo M7: the telephone codec, bit-exact G.711, and Twilio-style frames.

What it is: the code behind three CLI subcommands:
  codec   (stop S12)  linear 8-bit vs mu-law at loud and quiet levels; histograms; entropy
  g711    (stop S13)  our G.711 bytes vs `ffmpeg -c:a pcm_mulaw`, byte for byte
  frames  (stop S13)  pack 20 ms frames into base64 JSON messages and back
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from p01_phoneline import PHONE_RATE_HZ, io, quant
from p01_phoneline.console import heading, kv, print_table, short_path
from p01_phoneline.frames import (base64_chars, message_json_bytes, pack_media_messages,
                                  unpack_media_messages)
from p01_phoneline.g711 import g711_ulaw_decode, g711_ulaw_encode, g711_ulaw_encode_classic
from p01_phoneline.plots import OUTPUT_DIR, SERIES_COLORS, new_figure, save_figure
from p01_phoneline.resample import resample_to

SWEEP_LEVELS_DBFS = np.arange(-60, 1, 3)
CODEC_COLORS = {"mulaw": SERIES_COLORS[0], "linear8": SERIES_COLORS[1], "g711": SERIES_COLORS[2]}
LISTEN_PEAK_DBFS = -3.0
EXAMPLE_PCM = [0, 1, 100, 1000, -1000, 8000, 32767, -32768]


def load_phone_rate(path) -> np.ndarray:
    """Any file -> mono float at 8 kHz, using our resampler."""
    x, rate_hz = io.load_audio(path)
    return resample_to(x, rate_hz, PHONE_RATE_HZ)


# [S12] one function per codec: encode to bytes, decode back to float
def codec_roundtrip(x: np.ndarray, codec: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (the 8-bit codes, the decoded float signal)."""
    if codec == "linear8":
        codes = quant.linear8_encode(x)
        return codes, quant.linear8_decode(codes)
    if codec == "mulaw":
        codes = quant.mulaw_encode(x)
        return codes, quant.mulaw_decode(codes)
    if codec == "g711":
        codes = g711_ulaw_encode(io.float_to_int16(x))
        return codes, io.int16_to_float(g711_ulaw_decode(codes)).astype(np.float64)
    raise ValueError(f"unknown codec {codec!r}")


def run_codec(args) -> None:
    x = load_phone_rate(args.input)
    heading(f"8-bit codecs on {args.input.name} at 8 kHz")
    rows = []
    for level_dbfs in args.levels:
        scaled = quant.set_peak_dbfs(x, level_dbfs)
        snrs = {}
        for codec in ["linear8", "mulaw", "g711"]:
            codes, decoded = codec_roundtrip(scaled, codec)
            snrs[codec] = quant.snr_db(scaled, decoded)
            rows.append((f"{level_dbfs:.0f}", f"{quant.rms_dbfs(scaled):.1f}", codec, snrs[codec],
                         len(np.unique(codes)), f"{quant.entropy_bits(codes):.2f}"))
            boost = 10 ** ((LISTEN_PEAK_DBFS - level_dbfs) / 20)
            io.write_wav(OUTPUT_DIR / f"codec_{codec}_{abs(int(level_dbfs))}dB.wav", decoded * boost, PHONE_RATE_HZ)
        rows.append(("", "", "mu-law minus linear8", snrs["mulaw"] - snrs["linear8"], "", ""))
    print_table(["peak dBFS", "RMS dBFS", "codec", "SNR dB", "codes used", "entropy bits"], rows)
    print("wrote outputs/codec_<codec>_<level>dB.wav (boosted back to -3 dBFS peak so you can hear the noise)")
    ramp = np.linspace(-1, 1, 20001)
    heading("Is decode(encode(x)) monotonic on a ramp from -1 to +1?")
    for codec in ["linear8", "mulaw", "g711"]:
        decoded = codec_roundtrip(ramp, codec)[1]
        kv(codec, "yes" if np.all(np.diff(decoded) >= 0) else "NO")
    print("saved", short_path(_plot_codec(x, args.levels)))


def sweep_snr(x: np.ndarray, codec: str) -> list[float]:
    return [quant.snr_db(quant.set_peak_dbfs(x, level), codec_roundtrip(quant.set_peak_dbfs(x, level), codec)[1])
            for level in SWEEP_LEVELS_DBFS]


def _plot_codec(x: np.ndarray, levels) -> str:
    fig, axes = new_figure(2, 2, row_height_in=3.0)
    ax = axes[0, 0]
    grid = np.linspace(-1, 1, 1001)
    ax.plot(grid, grid, color=CODEC_COLORS["linear8"], label="linear (no companding)")
    ax.plot(grid, quant.mulaw_compress(grid), color=CODEC_COLORS["mulaw"], label="mu-law, mu = 255")
    ax.set_xlabel("input x")
    ax.set_ylabel("value that gets quantized")
    ax.set_title("Companding curve", loc="left")
    ax.legend(loc="lower right")
    ax = axes[0, 1]
    levels_g711 = io.int16_to_float(np.unique(g711_ulaw_decode(np.arange(256, dtype=np.uint8))))
    positive = levels_g711[levels_g711 > 0]
    ax.semilogy(positive[1:], np.diff(positive), ".", color=CODEC_COLORS["g711"], label="G.711 mu-law step")
    ax.axhline(1 / 128, color=CODEC_COLORS["linear8"], label="linear 8-bit step (1/128)")
    ax.set_xlabel("signal amplitude |x|")
    ax.set_ylabel("step size (log scale)")
    ax.set_title("Mu-law spends small steps on quiet samples", loc="left")
    ax.legend(loc="lower right")
    ax = axes[1, 0]
    quiet = quant.set_peak_dbfs(x, min(levels))
    for codec in ["mulaw", "linear8"]:
        codes = codec_roundtrip(quiet, codec)[0].astype(int)
        ax.hist(codes, bins=np.arange(257) - 0.5, color=CODEC_COLORS[codec], alpha=0.85,
                label=f"{codec}: {len(np.unique(codes))} codes used")
    ax.set_yscale("log")
    ax.set_xlabel("8-bit code (byte value)")
    ax.set_title(f"Codes used by speech at {min(levels):.0f} dBFS peak", loc="left")
    ax.legend(loc="upper left")
    ax = axes[1, 1]
    for codec in ["mulaw", "linear8", "g711"]:
        ax.plot(SWEEP_LEVELS_DBFS, sweep_snr(x, codec), "o-", markersize=3.5, color=CODEC_COLORS[codec], label=codec)
    ax.set_xlabel("speech peak level (dBFS)")
    ax.set_ylabel("SNR (dB)")
    ax.set_title("SNR vs level: mu-law loses SNR far more slowly", loc="left")
    ax.legend(loc="lower right")
    return str(save_figure(fig, "mulaw_vs_linear"))


# ---------------------------------------------------------------- g711 vs ffmpeg (S13)
def ffmpeg_mulaw(raw_pcm: Path, out_path: Path) -> np.ndarray:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "s16le", "-ar", "8000",
                    "-ac", "1", "-i", str(raw_pcm), "-c:a", "pcm_mulaw", "-f", "mulaw", str(out_path)],
                   check=True)
    return np.fromfile(out_path, dtype=np.uint8)


def ffmpeg_decode(mulaw_path: Path, out_path: Path) -> np.ndarray:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "mulaw", "-ar", "8000",
                    "-ac", "1", "-i", str(mulaw_path), "-f", "s16le", str(out_path)], check=True)
    return np.fromfile(out_path, dtype="<i2")


def run_g711(args) -> None:
    _g711_examples()
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found on PATH: skipping the byte-for-byte check")
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        every_value = np.arange(-32768, 32768).astype("<i2")
        every_value.tofile(tmp_dir / "all.raw")
        theirs = ffmpeg_mulaw(tmp_dir / "all.raw", tmp_dir / "all.ul")
        heading("Encoder vs ffmpeg -c:a pcm_mulaw on all 65,536 int16 values")
        kv("g711_ulaw_encode: bytes that differ", int(np.sum(g711_ulaw_encode(every_value) != theirs)))
        kv("g711_ulaw_encode_classic: bytes that differ", int(np.sum(g711_ulaw_encode_classic(every_value) != theirs)))
        np.arange(256, dtype=np.uint8).tofile(tmp_dir / "codes.ul")
        decoded = ffmpeg_decode(tmp_dir / "codes.ul", tmp_dir / "codes.raw")
        kv("decoder vs ffmpeg on all 256 bytes: values that differ",
           int(np.sum(decoded != g711_ulaw_decode(np.arange(256, dtype=np.uint8)))))
        voice = io.float_to_int16(load_phone_rate(args.input))
        voice.astype("<i2").tofile(tmp_dir / "voice.raw")
        theirs_voice = ffmpeg_mulaw(tmp_dir / "voice.raw", tmp_dir / "voice.ul")
        kv(f"{args.input.name} at 8 kHz ({len(voice)} samples): bytes that differ",
           int(np.sum(g711_ulaw_encode(voice) != theirs_voice)))
    print("ffmpeg command used: ffmpeg -f s16le -ar 8000 -ac 1 -i in.raw -c:a pcm_mulaw -f mulaw out.ul")


def _g711_examples() -> None:
    heading("G.711 mu-law bytes for a few int16 samples")
    pcm = np.array(EXAMPLE_PCM, dtype=np.int16)
    codes = g711_ulaw_encode(pcm)
    decoded = g711_ulaw_decode(codes)
    rows = []
    for value, code, back in zip(pcm, codes, decoded):
        inverted = int(~int(code) & 0xFF)
        rows.append((int(value), f"0x{int(code):02X}", f"{int(code):08b}", "neg" if inverted & 0x80 else "pos",
                     (inverted >> 4) & 0x7, inverted & 0xF, int(back), int(back) - int(value)))
    print_table(["int16 in", "byte", "bits", "sign", "segment", "mantissa", "decoded", "error"], rows)


# ---------------------------------------------------------------- frames (S13)
def run_frames(args) -> None:
    x = load_phone_rate(args.input)
    payload = g711_ulaw_encode(io.float_to_int16(x)).tobytes()
    messages = pack_media_messages(payload, args.frame_ms)
    chunk_bytes = PHONE_RATE_HZ * args.frame_ms // 1000
    heading(f"{args.input.name} as Twilio-shaped media messages ({args.frame_ms} ms frames)")
    kv("mu-law bytes (1 byte per sample at 8 kHz)", len(payload))
    kv("messages", len(messages))
    kv("bytes per payload", chunk_bytes)
    kv("base64 characters per payload", len(messages[0]["media"]["payload"]),
       f"(formula 4 * ceil({chunk_bytes} / 3) = {base64_chars(chunk_bytes)})")
    kv("JSON bytes per message", message_json_bytes(messages[0]))
    total_json = sum(message_json_bytes(m) for m in messages)
    seconds = len(messages) * args.frame_ms / 1000
    kv("JSON text for the whole clip", total_json, f"bytes = {total_json * 8 / seconds / 1000:.1f} kbps")
    shown = json.loads(json.dumps(messages[10]))
    print("message #11:")
    print(json.dumps(shown, indent=2))
    restored = unpack_media_messages(messages)
    kv("bytes after unpacking == bytes before", restored[: len(payload)] == payload)
    kv("padding bytes added to the last frame", len(restored) - len(payload))
    out_path = Path(args.save) if args.save else OUTPUT_DIR / "frames.jsonl"
    out_path.write_text("\n".join(json.dumps(m, separators=(",", ":")) for m in messages) + "\n")
    print("wrote", short_path(out_path))
