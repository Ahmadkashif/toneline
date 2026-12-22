"""Play and record audio through the system's ALSA tools (aplay, arecord).

What it is: two thin wrappers around the command-line tools that ship with
Linux, so the live demo can play each stage out loud and you can record your
own voice without installing the PortAudio C library that `sounddevice` needs.

Why it exists in a voice agent: you judge audio quality with your ears first
and with numbers second. Hearing the phone band, an alias or 4-bit noise makes
every number in this project concrete.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def can_play() -> bool:
    return shutil.which("aplay") is not None


def can_record() -> bool:
    return shutil.which("arecord") is not None


def play(path: str | Path) -> bool:
    """Play a WAV file and wait until it finishes. Returns False if playback is unavailable."""
    if not can_play():
        return False
    result = subprocess.run(["aplay", "-q", str(path)], check=False)
    return result.returncode == 0


def record(path: str | Path, seconds: float, sample_rate_hz: int) -> bool:
    """Record mono 16-bit audio from the default microphone into a WAV file."""
    if not can_record():
        return False
    command = ["arecord", "-q", "-f", "S16_LE", "-c", "1", "-r", str(sample_rate_hz),
               "-d", str(max(1, round(seconds))), str(path)]
    result = subprocess.run(command, check=False)
    return result.returncode == 0
