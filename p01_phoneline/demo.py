"""Live demo: follow one voice through a phone call, one stage at a time.

What it is: a guided run of the whole project in seven steps. Each step does
one conversion, prints what changed in plain numbers, writes the audio to
outputs/demo/ and (unless you pass --no-play) plays it so you can hear it.

    ./vl -m p01_phoneline demo                       pause after each step, play audio
    ./vl -m p01_phoneline demo --no-pause --no-play  print everything in one go
    ./vl -m p01_phoneline demo --input p01_phoneline/samples/my_voice.wav

Why it exists in a voice agent: before any model runs, a caller's voice is
resampled, quantized, companded, framed and decoded. This is that journey,
with a number and a sound at every stop.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from p01_phoneline import ASR_RATE_HZ, MIC_RATE_HZ, PHONE_RATE_HZ, TWILIO_FRAME_MS, io, player, quant, samples
from p01_phoneline.console import heading, kv, print_table, short_path
from p01_phoneline.demo_codec import codec_roundtrip
from p01_phoneline.demo_rates import band_energy_percent
from p01_phoneline.frames import message_json_bytes, pack_media_messages
from p01_phoneline.phoneline import ChainConfig, plot_chain, run_chain
from p01_phoneline.plots import OUTPUT_DIR
from p01_phoneline.resample import naive_decimate, resample_to

DEMO_DIR = OUTPUT_DIR / "demo"
LISTEN_PEAK_DBFS = -3.0      # quiet test signals are boosted back to this level before playback
QUIET_PEAK_DBFS = -30.0      # a soft-spoken caller far from the phone
ALIAS_TONE_HZ = 5_000.0      # above the phone band's 4 kHz Nyquist limit
DECIMATE_48K_TO_8K = MIC_RATE_HZ // PHONE_RATE_HZ


class Stepper:
    """Prints a step banner, plays files, and waits for Enter between steps."""

    def __init__(self, pause: bool, play: bool, total: int):
        self.pause = pause and sys.stdin.isatty()
        self.play_audio = play and player.can_play()
        self.total = total
        self.number = 0

    def start(self, title: str, what: str) -> None:
        self.number += 1
        print()
        print("=" * 78)
        print(f" STEP {self.number} of {self.total}  {title}")
        print("=" * 78)
        print(what)

    def listen(self, label: str, path: Path) -> None:
        print(f"  audio: {short_path(path)}   ({label})")
        if self.play_audio:
            print(f"  playing: {label} ...")
            player.play(path)

    def wait(self) -> None:
        if self.pause:
            input("\n  press Enter for the next step ")


def peak_frequency_hz(x: np.ndarray, rate_hz: int) -> tuple[float, np.ndarray, np.ndarray]:
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1.0 / rate_hz)
    return float(freqs[np.argmax(spectrum)]), freqs, spectrum


def step_mic(step: Stepper, x48: np.ndarray, source: str) -> None:
    step.start("The caller speaks into a 48 kHz microphone",
               "A microphone measures air pressure 48,000 times a second and stores each\n"
               "measurement as a 16-bit integer. That stream is the raw material of everything.")
    kv("source", source)
    kv("duration", io.duration_s(x48, MIC_RATE_HZ), "s")
    kv("samples", len(x48))
    kv("loudest sample (peak)", quant.peak_dbfs(x48), "dBFS")
    kv("average level (RMS)", quant.rms_dbfs(x48), "dBFS")
    kv("bitrate, 48 kHz x 16 bits", quant.bitrate_kbps(MIC_RATE_HZ, 16), "kbps")
    kv("energy above 4 kHz (lost on a phone line)", band_energy_percent(x48, MIC_RATE_HZ, 4000), "%")
    step.listen("the original, full band", io.write_wav(DEMO_DIR / "1_mic_48k.wav", x48, MIC_RATE_HZ))
    step.wait()


def step_phone_band(step: Stepper, x48: np.ndarray) -> np.ndarray:
    step.start("The phone network keeps only 0 to 4 kHz",
               "Telephony samples at 8 kHz. A sampled signal can only hold frequencies up to\n"
               "half its sample rate (the Nyquist frequency), so everything above 4 kHz must go.\n"
               "A low-pass filter removes it first, then we keep every 6th sample.")
    phone8 = resample_to(x48, MIC_RATE_HZ, PHONE_RATE_HZ)
    kv("new sample rate", PHONE_RATE_HZ, "Hz")
    kv("Nyquist frequency (the ceiling)", PHONE_RATE_HZ / 2, "Hz")
    kv("samples kept", f"{len(phone8)} of {len(x48)} (1 in {DECIMATE_48K_TO_8K})")
    kv("bitrate at 16 bits", quant.bitrate_kbps(PHONE_RATE_HZ, 16), "kbps")
    step.listen("phone band: listen for the muffled 's' and 'f' sounds",
                io.write_wav(DEMO_DIR / "2_phone_band_8k.wav", phone8, PHONE_RATE_HZ))
    step.wait()
    return phone8


def step_alias(step: Stepper) -> None:
    step.start("Skip the low-pass filter and high frequencies fold back as ghosts",
               f"A {ALIAS_TONE_HZ:.0f} Hz tone cannot exist at 8 kHz. Keep every 6th sample without\n"
               f"filtering first and it does not vanish: it reappears at |5000 - 8000| = 3000 Hz.\n"
               f"That false tone is called an alias, and no later step can remove it.")
    t = np.arange(MIC_RATE_HZ) / MIC_RATE_HZ
    tone48 = 0.5 * np.sin(2 * np.pi * ALIAS_TONE_HZ * t)
    naive = naive_decimate(tone48, DECIMATE_48K_TO_8K)
    filtered = resample_to(tone48, MIC_RATE_HZ, PHONE_RATE_HZ)
    naive_peak_hz, freqs, naive_spectrum = peak_frequency_hz(naive, PHONE_RATE_HZ)
    _, _, filtered_spectrum = peak_frequency_hz(filtered, PHONE_RATE_HZ)
    bin_3k = int(np.argmin(np.abs(freqs - 3000)))
    attenuation_db = 20 * np.log10(naive_spectrum[bin_3k] / max(filtered_spectrum[bin_3k], 1e-12))
    kv("tone going in", ALIAS_TONE_HZ, "Hz")
    kv("strongest frequency after naive decimation", naive_peak_hz, "Hz")
    kv("ghost at 3 kHz, filtered vs naive", -attenuation_db, "dB")
    step.listen("NAIVE: a 3 kHz ghost tone", io.write_wav(DEMO_DIR / "3a_tone_naive_8k.wav", naive, PHONE_RATE_HZ))
    step.listen("FILTERED: the tone is gone, as it should be",
                io.write_wav(DEMO_DIR / "3b_tone_filtered_8k.wav", filtered, PHONE_RATE_HZ))
    synth48, _ = io.load_audio(samples.SAMPLES_DIR / "synth_voice_48k.wav")
    synth_naive = naive_decimate(synth48, DECIMATE_48K_TO_8K)
    synth_filtered = resample_to(synth48, MIC_RATE_HZ, PHONE_RATE_HZ)
    print("  The same mistake on a synthetic voice with energy up to 11 kHz:")
    step.listen("NAIVE voice: harsh, metallic", io.write_wav(DEMO_DIR / "3c_voice_naive_8k.wav", synth_naive, PHONE_RATE_HZ))
    step.listen("FILTERED voice: muffled but clean",
                io.write_wav(DEMO_DIR / "3d_voice_filtered_8k.wav", synth_filtered, PHONE_RATE_HZ))
    step.wait()


def step_codec(step: Stepper, phone8: np.ndarray) -> np.ndarray:
    step.start("Squeeze each sample into 8 bits: linear vs mu-law",
               "The phone line carries 8 bits per sample (64 kbps). Linear 8-bit spaces its 256\n"
               "levels evenly, so a quiet voice uses only a handful of them. Mu-law spaces them\n"
               "on a log curve: fine steps near zero, coarse steps for loud sounds.")
    quiet = quant.set_peak_dbfs(phone8, QUIET_PEAK_DBFS)
    rows = []
    for codec, filename in (("linear8", "4a_linear8_quiet.wav"), ("g711", "4b_mulaw_quiet.wav")):
        codes, decoded = codec_roundtrip(quiet, codec)
        rows.append((codec, len(np.unique(codes)), quant.snr_db(quiet, decoded)))
        io.write_wav(DEMO_DIR / filename, quant.set_peak_dbfs(decoded, LISTEN_PEAK_DBFS), PHONE_RATE_HZ)
    print(f"  A quiet caller (peak {QUIET_PEAK_DBFS:.0f} dBFS), both codecs at 8 bits per sample:")
    print_table(["codec", "codes used (of 256)", "SNR dB"], rows)
    kv("mu-law advantage on a quiet voice", rows[1][2] - rows[0][2], "dB")
    kv("bitrate either way, 8 kHz x 8 bits", quant.bitrate_kbps(PHONE_RATE_HZ, 8), "kbps")
    step.listen("LINEAR 8-bit, boosted so you can hear the noise", DEMO_DIR / "4a_linear8_quiet.wav")
    step.listen("MU-LAW (G.711), boosted the same way", DEMO_DIR / "4b_mulaw_quiet.wav")
    step.wait()
    codes, _ = codec_roundtrip(phone8, "g711")
    return codes


def step_frames(step: Stepper, codes: np.ndarray) -> None:
    step.start("Pack the bytes into 20 ms Twilio-style messages",
               "Twilio Media Streams send the call as JSON over a WebSocket: one message per\n"
               "20 ms, carrying 160 mu-law bytes encoded as base64 text.")
    messages = pack_media_messages(codes.tobytes(), TWILIO_FRAME_MS)
    shown = json.loads(json.dumps(messages[1]))
    shown["media"]["payload"] = shown["media"]["payload"][:32] + "..."
    print("  one message (payload shortened):")
    print("   ", json.dumps(shown))
    payload_chars = len(messages[1]["media"]["payload"])
    json_bytes = message_json_bytes(messages[1])
    kv("messages for this call", len(messages))
    kv("audio bytes per message (8000 x 0.020)", PHONE_RATE_HZ * TWILIO_FRAME_MS // 1000)
    kv("base64 characters per message (160 x 4/3, rounded up)", payload_chars)
    kv("JSON bytes per message", json_bytes)
    kv("messages per second", 1000 // TWILIO_FRAME_MS)
    kv("on the wire, one direction", json_bytes * 8 * (1000 / TWILIO_FRAME_MS) / 1000, "kbps")
    step.wait()


def step_agent(step: Stepper, x48: np.ndarray) -> object:
    step.start("Arrive at the agent: decode, then resample 8 kHz back to 16 kHz for ASR",
               "The agent decodes the bytes and upsamples to 16 kHz because that is what speech\n"
               "recognizers expect. Upsampling cannot bring back what the phone band removed.")
    result = run_chain(x48, MIC_RATE_HZ, ChainConfig())
    rows = [(name, rate, fmt, "-" if np.isnan(kbps) else f"{kbps:.1f}", snr)
            for name, rate, fmt, kbps, snr, _ in result.rows]
    print_table(["stage", "Hz", "format", "kbps", "SNR dB"], rows)
    out, _ = result.signals["out"]
    clean16, _ = result.signals["clean_asr16"]
    kv("energy above 4 kHz after the round trip", band_energy_percent(out, ASR_RATE_HZ, 4000), "%")
    kv("processing time for all 7 stages", result.timings_ms["chain"], "ms")
    kv("real-time factor (processing / audio length)",
       result.timings_ms["chain"] / 1000 / io.duration_s(x48, MIC_RATE_HZ))
    step.listen("WIDEBAND: what a WebRTC agent hears (16 kHz)",
                io.write_wav(DEMO_DIR / "5a_webrtc_16k.wav", clean16, ASR_RATE_HZ))
    step.listen("PHONE: what a phone agent hears (16 kHz, but only 4 kHz of content)",
                io.write_wav(DEMO_DIR / "5b_phone_agent_16k.wav", out, ASR_RATE_HZ))
    step.wait()
    return result


def step_picture(step: Stepper, result) -> None:
    step.start("See it: four spectrograms of the same sentence",
               "A spectrogram shows time left to right, frequency bottom to top, loudness as\n"
               "brightness. Compare the top (mic) with the bottom (what ASR receives).")
    path = plot_chain(result, DEMO_DIR / "phoneline_demo.png", fmax_hz=8000)
    kv("saved", short_path(path))
    print(f"  open it with:  xdg-open {path}")


def run_demo(args) -> int:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    x, rate_hz = io.load_audio(args.input)
    x48 = resample_to(x, rate_hz, MIC_RATE_HZ) if rate_hz != MIC_RATE_HZ else x.astype(np.float64)
    step = Stepper(pause=not args.no_pause, play=not args.no_play, total=7)
    heading("P1 Phone Line Lab: one voice, from a microphone to a phone agent")
    if not args.no_play and not player.can_play():
        print("note: aplay not found, so audio is written to files but not played")
    step_mic(step, x48, short_path(args.input))
    phone8 = step_phone_band(step, x48)
    step_alias(step)
    codes = step_codec(step, phone8)
    step_frames(step, codes)
    result = step_agent(step, x48)
    step_picture(step, result)
    print("\nDone. Every file from this run is in", short_path(DEMO_DIR))
    return 0
