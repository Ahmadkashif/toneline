"""Command-line interface: `python -m p01_phoneline <subcommand> [flags]` (run from voicelab/).

What it is: one argparse subcommand per milestone demo, plus the two tools
the spec asks for (`spectro`, `phoneline`), sample management (`samples`,
`record`) and `all`, which re-runs every demo and saves its printout to
outputs/log_<name>.txt.

    M1  roundtrip, synth          M5  leakage, stft, tradeoff, spectro
    M2  quant, bitrate            M6  alias, filter, resample
    M3  dft                       M7  codec, g711, frames
    M4  fft, timing               M8  phoneline, all     stretch: griffinlim

Why it exists: you change behaviour only through these flags, never by
editing code. `python -m p01_phoneline <subcommand> --help` lists them.
"""
from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

from p01_phoneline import ASR_RATE_HZ, MIC_RATE_HZ, PHONE_RATE_HZ, TWILIO_FRAME_MS
from p01_phoneline import demo, demo_codec, demo_fourier, demo_rates, demo_signals, phoneline, samples
from p01_phoneline.console import short_path
from p01_phoneline.plots import OUTPUT_DIR
from p01_phoneline.windows import WINDOW_NAMES

VOICE_16K = samples.librispeech_sample(samples.VOICE_UTTERANCE_ID)

VOICE = "p01_phoneline/samples/voice_48k.wav"
OUT = "p01_phoneline/outputs/"

# Every demo the tour shows, with its exact flags. `all` runs these in order and
# saves each printout to outputs/log_<name>.txt.
ALL_RUNS = [
    ("samples", ["samples"]),
    # Turn the knobs (run first, so the default runs below leave the default figures in outputs/)
    ("knob_amp", ["quant", "--amplitude", "1.0", "--bits", "8", "12", "16"]),
    ("knob_windows", ["leakage", "--bins", "10.25", "10.5", "--windows", "rect", "hann", "blackman"]),
    ("knob_alias3900", ["alias", "--tone-hz", "3900"]),
    ("knob_alias_taps", ["alias", "--taps", "31"]),
    ("knob_filter_rect", ["filter", "--window", "rect"]),
    ("knob_filter_blackman", ["filter", "--window", "blackman"]),
    ("knob_kaiser", ["resample", "--window", "kaiser"]),
    ("knob_linear8_quiet", ["phoneline", VOICE, OUT + "voice_phone_lin8.wav", "--codec", "linear8",
                            "--level-dbfs", "-30", "--plot", OUT + "phoneline_lin8.png"]),
    ("knob_g711_quiet", ["phoneline", VOICE, OUT + "voice_phone_g711q.wav", "--level-dbfs", "-30",
                         "--plot", OUT + "phoneline_g711q.png"]),
    ("knob_frame10", ["bitrate", "--frame-ms", "10"]),
    ("knob_pad512", ["stft", "--n-fft", "512", "--win-length", "400", "--engine", "fft"]),
    ("knob_wallclock", ["timing", "--clock", "wall", "--max-pow", "12"]),
    ("roundtrip", ["roundtrip"]),
    ("synth", ["synth"]),
    ("quant", ["quant"]),
    ("bitrate", ["bitrate"]),
    ("dft", ["dft"]),
    ("fft", ["fft"]),
    ("fft_trace8", ["fft", "--trace", "1", "1", "1", "1", "0", "0", "0", "0", "--max-pow", "3"]),
    ("timing", ["timing"]),
    ("leakage", ["leakage"]),
    ("stft", ["stft"]),
    ("tradeoff", ["tradeoff"]),
    ("spectro_voice", ["spectro", VOICE, "--sr", "16000", "--n-fft", "400", "--hop", "160",
                       "--out", OUT + "spec_voice.png"]),
    ("alias", ["alias"]),
    ("filter", ["filter"]),
    ("resample", ["resample"]),
    ("codec", ["codec"]),
    ("g711", ["g711"]),
    ("frames", ["frames"]),
    ("phoneline", ["phoneline", VOICE, OUT + "voice_phone.wav"]),
    ("griffinlim", ["griffinlim"]),
    # Break it
    ("break_noaa", ["phoneline", VOICE, OUT + "voice_phone_noaa.wav", "--no-antialias",
                    "--plot", OUT + "phoneline_noaa.png"]),
    ("break_synth_noaa", ["phoneline", "p01_phoneline/samples/synth_voice_48k.wav", OUT + "synth_phone_noaa.wav",
                          "--no-antialias", "--fmax", "12000", "--plot", OUT + "phoneline_synth_noaa.png"]),
    ("break_clipping", ["phoneline", VOICE, OUT + "voice_phone_clip.wav", "--inject", "clipping",
                        "--plot", OUT + "phoneline_clip.png"]),
    ("break_overflow", ["phoneline", VOICE, OUT + "voice_phone_overflow.wav", "--inject", "overflow",
                        "--plot", OUT + "phoneline_overflow.png"]),
    ("break_byteswap", ["phoneline", VOICE, OUT + "voice_phone_byteswap.wav", "--inject", "byteswap",
                        "--plot", OUT + "phoneline_byteswap.png"]),
    ("break_wrongrate", ["phoneline", VOICE, OUT + "voice_phone_wrongrate.wav", "--inject", "wrong-rate",
                         "--plot", OUT + "phoneline_wrongrate.png"]),
    ("break_drop", ["phoneline", VOICE, OUT + "voice_phone_drop.wav", "--inject", "drop-frames",
                    "--plot", OUT + "phoneline_drop.png"]),
    ("record", ["record"]),
]


def add_input(parser: argparse.ArgumentParser, default: Path) -> None:
    parser.add_argument("--input", type=Path, default=default,
                        help=f"audio file (WAV or FLAC); default samples/{default.name}")


def add_resampler_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--taps", type=int, default=None,
                        help="low-pass filter length (odd); default 20 * max(L, M) + 1")
    parser.add_argument("--window", choices=WINDOW_NAMES, default="hann", help="filter window (default hann)")


def build_signal_commands(sub) -> None:
    p = sub.add_parser("roundtrip", help="M1: int16 <-> float <-> WAV, checked against soundfile")
    add_input(p, samples.VOICE_48K)
    p = sub.add_parser("synth", help="M1: generate sine, square, vowel, chirp, noise, speech-like")
    p.add_argument("--kind", default="all", choices=["all", "sine", "square", "vowel", "chirp", "noise", "speech"])
    p.add_argument("--freq", type=float, default=440.0, help="tone / vowel pitch in Hz (default 440)")
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--sr", type=int, default=MIC_RATE_HZ, help="sample rate in Hz (default 48000)")
    p = sub.add_parser("quant", help="M2: SNR vs bits against 6.02 N + 1.76 dB")
    p.add_argument("--bits", type=int, nargs="+", default=[4, 6, 8, 10, 12, 14, 16])
    p.add_argument("--freq", type=float, default=997.0, help="test tone in Hz (default 997)")
    p.add_argument("--amplitude", type=float, default=None,
                   help="sine amplitude (default: the largest code, 1 - step; try 1.0)")
    p.add_argument("--listen-bits", type=int, nargs="*", default=[4, 8])
    add_input(p, samples.VOICE_48K)
    p = sub.add_parser("bitrate", help="M2: bitrate table and per-frame bytes / base64 characters")
    p.add_argument("--frame-ms", type=int, default=TWILIO_FRAME_MS)


def build_fourier_commands(sub) -> None:
    p = sub.add_parser("dft", help="M3: Fourier matrix, projections, Parseval, top-k speech")
    p.add_argument("--n", type=int, default=64, help="matrix size N (default 64)")
    p.add_argument("--bin", type=int, default=5, help="frequency bin for the dot-product demo")
    p.add_argument("--top-k", type=int, nargs="+", default=[50, 500, 2000, 8000])
    p.add_argument("--seed", type=int, default=0)
    add_input(p, VOICE_16K)
    p = sub.add_parser("fft", help="M4: trace a tiny FFT; check vs NumPy for N = 2..2^14")
    p.add_argument("--trace", type=float, nargs="+", default=[1, 2, 3, 4],
                   help="input values (length 2, 4 or 8) to trace by hand")
    p.add_argument("--max-pow", type=int, default=14)
    p = sub.add_parser("timing", help="M4: naive DFT vs FFT vs np.fft, log-log slopes")
    p.add_argument("--min-pow", type=int, default=6)
    p.add_argument("--max-pow", type=int, default=14)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--fit-from", type=int, default=8, help="fit slopes for N >= 2^this")
    p.add_argument("--clock", choices=["cpu", "wall"], default="cpu",
                   help="cpu = this process's compute time (default); wall = elapsed time")
    p = sub.add_parser("leakage", help="M5: spectral leakage, rectangular vs Hann")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--bins", type=float, nargs="+", default=[10.0, 10.5])
    p.add_argument("--windows", nargs="+", choices=WINDOW_NAMES, default=["rect", "hann"])
    p.add_argument("--quiet-db", type=float, default=-60.0, help="level of the quiet second tone")
    p = sub.add_parser("stft", help="M5: our STFT vs librosa and SciPy")
    add_stft_flags(p)
    add_input(p, VOICE_16K)
    p = sub.add_parser("tradeoff", help="M5: chirp and speech at n_fft 128 vs 2048")
    p.add_argument("--n-ffts", type=int, nargs="+", default=[128, 2048])
    add_input(p, VOICE_16K)
    p = sub.add_parser("spectro", help="spectrogram of any WAV/FLAC file")
    p.add_argument("input", type=Path)
    p.add_argument("--sr", type=int, default=None, help="resample to this rate first (default: keep)")
    add_stft_flags(p)
    p.add_argument("--top-db", type=float, default=80.0)
    p.add_argument("--fmax", type=float, default=None, help="top of the frequency axis in Hz")
    p.add_argument("--out", type=Path, default=OUTPUT_DIR / "spectro.png")
    p = sub.add_parser("griffinlim", help="stretch: rebuild a waveform from STFT magnitude only")
    p.add_argument("--iters", type=int, default=32)
    p.add_argument("--n-fft", type=int, default=512)
    p.add_argument("--hop", type=int, default=128)
    add_input(p, VOICE_16K)


def add_stft_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--n-fft", type=int, default=400, help="FFT size in samples (default 400 = 25 ms)")
    p.add_argument("--hop", type=int, default=160, help="hop in samples (default 160 = 10 ms)")
    p.add_argument("--win-length", type=int, default=None, help="window length (default n_fft)")
    p.add_argument("--window", choices=WINDOW_NAMES, default="hann")
    p.add_argument("--engine", choices=["matrix", "fft", "numpy"], default="matrix",
                   help="matrix = DFT matrix (any n_fft); fft = our radix-2 (power of two)")
    p.add_argument("--no-center", action="store_true", help="do not pad n_fft/2 zeros at both ends")


def build_rate_commands(sub) -> None:
    p = sub.add_parser("alias", help="M6: 5 kHz tone, 48k -> 8k, naive vs filtered")
    p.add_argument("--tone-hz", type=float, default=5000.0)
    p.add_argument("--from-sr", type=int, default=MIC_RATE_HZ)
    p.add_argument("--to-sr", type=int, default=PHONE_RATE_HZ)
    add_resampler_flags(p)
    p = sub.add_parser("filter", help="M6: windowed-sinc low-pass design and response")
    p.add_argument("--taps", type=int, default=121)
    p.add_argument("--cutoff-hz", type=float, default=4000.0)
    p.add_argument("--sr", type=int, default=MIC_RATE_HZ)
    p.add_argument("--window", choices=WINDOW_NAMES, default="hann")
    p = sub.add_parser("resample", help="M6: resample speech, compare with scipy resample_poly")
    p.add_argument("--to-sr", type=int, nargs="+", default=[ASR_RATE_HZ, PHONE_RATE_HZ])
    p.add_argument("--no-antialias", action="store_true", help="skip the low-pass (aliasing!)")
    add_resampler_flags(p)
    add_input(p, samples.VOICE_48K)


def build_codec_commands(sub) -> None:
    p = sub.add_parser("codec", help="M7: linear 8-bit vs mu-law at loud and quiet levels")
    p.add_argument("--levels", type=float, nargs="+", default=[-3.0, -30.0], help="peak levels in dBFS")
    add_input(p, samples.VOICE_48K)
    p = sub.add_parser("g711", help="stretch: our G.711 bytes vs ffmpeg -c:a pcm_mulaw")
    add_input(p, samples.VOICE_48K)
    p = sub.add_parser("frames", help="M7: Twilio-style 20 ms base64 media messages")
    p.add_argument("--frame-ms", type=int, default=TWILIO_FRAME_MS)
    p.add_argument("--save", default=None, help="JSONL path for all messages (default outputs/frames.jsonl)")
    add_input(p, samples.VOICE_48K)
    p = sub.add_parser("phoneline", help="the whole chain: 48k mic -> 8k mu-law frames -> 16k")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--codec", choices=phoneline.CODECS, default="g711")
    p.add_argument("--level-dbfs", type=float, default=None, help="set the input peak level first")
    p.add_argument("--no-antialias", action="store_true", help="48k -> 8k by keeping every 6th sample")
    p.add_argument("--frame-ms", type=int, default=TWILIO_FRAME_MS)
    p.add_argument("--inject", choices=phoneline.INJECTIONS, default="none", help="fault to inject")
    p.add_argument("--plot", type=Path, default=OUTPUT_DIR / "phoneline.png")
    p.add_argument("--fmax", type=float, default=8000.0, help="top of the spectrogram axis in Hz")
    add_resampler_flags(p)


def build_tool_commands(sub) -> None:
    p = sub.add_parser("demo", help="LIVE DEMO: one voice through the whole phone line, step by step, with audio")
    p.add_argument("--input", type=Path, default=samples.VOICE_48K, help="any WAV or FLAC (default: sample voice)")
    p.add_argument("--no-pause", action="store_true", help="do not wait for Enter between steps")
    p.add_argument("--no-play", action="store_true", help="write the audio files but do not play them")
    sub.add_parser("samples", help="(re)build the sample voices in p01_phoneline/samples/")
    p = sub.add_parser("record", help="record your voice (needs PortAudio; optional)")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--sr", type=int, default=MIC_RATE_HZ)
    p.add_argument("--out", type=Path, default=samples.SAMPLES_DIR / "my_voice.wav")
    p = sub.add_parser("all", help="run every demo and save each printout to outputs/log_<name>.txt")
    p.add_argument("--only", nargs="*", default=None, help="run only demos whose name starts with these")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m p01_phoneline", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build_signal_commands(sub)
    build_fourier_commands(sub)
    build_rate_commands(sub)
    build_codec_commands(sub)
    build_tool_commands(sub)
    return parser


def run_samples(_args) -> None:
    from p01_phoneline.console import heading, print_table

    rows = samples.build_samples()
    heading(f"Sample audio in {short_path(samples.SAMPLES_DIR)}")
    print_table(["file", "Hz", "seconds", "source"], [(n, r, d, s) for n, r, d, s in rows])
    print(samples.TRANSCRIPTS.read_text().rstrip())


def run_record(args) -> int:
    from p01_phoneline import io

    try:
        import sounddevice
    except OSError as error:   # raised when the PortAudio C library is missing
        from p01_phoneline import player

        print(f"recording {args.seconds:.0f} s at {args.sr} Hz, speak now ...")
        if player.record(args.out, args.seconds, args.sr):   # fall back to ALSA's arecord
            print(f"recorded {args.seconds:.0f} s at {args.sr} Hz with arecord")
            print("wrote", short_path(args.out))
            return 0
        print(f"cannot record: {error}, and arecord is not available.")
        print("Install it with: sudo apt install libportaudio2   (then run this command again)")
        print(f"Every step also works with the sample voice: {short_path(samples.VOICE_48K)}")
        return 1
    print(f"recording {args.seconds:.1f} s at {args.sr} Hz, speak now ...")
    audio = sounddevice.rec(int(args.seconds * args.sr), samplerate=args.sr, channels=1, dtype="int16")
    sounddevice.wait()
    io.write_wav(args.out, audio[:, 0], args.sr)
    print("wrote", short_path(args.out))
    return 0


class Tee:
    """Write to the terminal and to a log file at the same time."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def run_all(args) -> None:
    for name, argv in ALL_RUNS:
        if args.only and not any(name.startswith(prefix) for prefix in args.only):
            continue
        log_path = OUTPUT_DIR / f"log_{name}.txt"
        with open(log_path, "w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
            print("$ .venv/bin/python -m p01_phoneline " + " ".join(argv))
            main(argv)


HANDLERS = {
    "roundtrip": demo_signals.run_roundtrip, "synth": demo_signals.run_synth,
    "quant": demo_signals.run_quant, "bitrate": demo_signals.run_bitrate,
    "dft": demo_fourier.run_dft, "fft": demo_fourier.run_fft, "timing": demo_fourier.run_timing,
    "leakage": demo_fourier.run_leakage, "stft": demo_fourier.run_stft,
    "tradeoff": demo_fourier.run_tradeoff, "spectro": demo_fourier.run_spectro,
    "griffinlim": demo_fourier.run_griffinlim,
    "alias": demo_rates.run_alias, "filter": demo_rates.run_filter, "resample": demo_rates.run_resample,
    "codec": demo_codec.run_codec, "g711": demo_codec.run_g711, "frames": demo_codec.run_frames,
    "phoneline": phoneline.run_phoneline, "demo": demo.run_demo,
    "samples": run_samples, "record": run_record, "all": run_all,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return HANDLERS[args.command](args) or 0


if __name__ == "__main__":
    sys.exit(main())
