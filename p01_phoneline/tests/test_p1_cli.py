"""End-to-end: `phoneline` runs on the sample voice and prints per-stage SNR and bitrate; `spectro`
accepts the exact command line from the spec; faults run; `record` fails politely without PortAudio."""
from __future__ import annotations

import numpy as np
import pytest

from p01_phoneline import io, samples
from p01_phoneline.__main__ import main
from p01_phoneline.phoneline import INJECTIONS


def test_phoneline_end_to_end(tmp_path, capsys):
    out = tmp_path / "out.wav"
    assert main(["phoneline", str(samples.VOICE_48K), str(out), "--plot", str(tmp_path / "p.png")]) == 0
    printed = capsys.readouterr().out
    for stage in ["1 mic capture", "3 phone band", "4 g711 bytes", "5 frames 20 ms base64", "7 back to 16k"]:
        assert stage in printed
    y, rate_hz = io.read_wav(out)
    x, _ = io.read_wav(samples.VOICE_48K)
    assert rate_hz == 16_000
    assert abs(len(y) / 16_000 - len(x) / 48_000) < 0.01


@pytest.mark.parametrize("fault", [f for f in INJECTIONS if f != "none"])
def test_every_fault_runs(tmp_path, fault, voice_48k):
    clip = io.write_wav(tmp_path / "clip.wav", voice_48k[48_000:120_000], 48_000)   # 1.5 s is enough
    out = tmp_path / f"{fault}.wav"
    assert main(["phoneline", str(clip), str(out), "--inject", fault, "--plot", str(tmp_path / "p.png")]) == 0
    assert out.exists()


def test_spectro_spec_command(tmp_path):
    png = tmp_path / "spec.png"
    assert main(["spectro", str(samples.VOICE_48K), "--sr", "16000", "--n-fft", "400", "--hop", "160",
                 "--out", str(png)]) == 0
    assert png.stat().st_size > 10_000


def test_record_without_portaudio_does_not_crash(tmp_path, monkeypatch):
    try:
        import sounddevice  # noqa: F401
    except OSError:
        from p01_phoneline import player

        # Never touch the real microphone in a test: pretend arecord is missing, then present.
        monkeypatch.setattr(player, "record", lambda *args: False)
        assert main(["record", "--out", str(tmp_path / "me.wav")]) == 1
        monkeypatch.setattr(player, "record", lambda *args: True)
        assert main(["record", "--out", str(tmp_path / "me.wav")]) == 0
    else:
        pytest.skip("PortAudio is installed; recording would need a microphone")


def test_demo_runs_end_to_end_without_audio(capsys):
    assert main(["demo", "--no-pause", "--no-play"]) == 0
    printed = capsys.readouterr().out
    assert "STEP 7 of 7" in printed and "3000.00 Hz" in printed and "216" in printed


def test_bitrate_prints_the_twilio_numbers(capsys):
    main(["bitrate"])
    printed = capsys.readouterr().out
    assert "216" in printed and "640" in printed and "64.00" in printed
