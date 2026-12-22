"""Sample audio shipped with the project, so no step ever waits for a recording.

What it is: paths to the files in p01_phoneline/samples/ and a builder that
(re)creates them from the shared datasets in voicelab/data/:

  voice_48k.wav        LibriSpeech dev-clean 652-129742-0000 ("ASPARAGUS SALAD
                       COOK THE ASPARAGUS IN SALTED WATER DRAIN AND CHILL"),
                       upsampled 16 kHz -> 48 kHz with our resampler. It plays
                       the role of "your voice from a 48 kHz mic". Because the
                       original was 16 kHz, it holds nothing above 8 kHz.
  synth_voice_48k.wav  synth.speechlike(): five syllables with real energy up to 11 kHz.
  libri_<id>.flac      four original 16 kHz LibriSpeech utterances (2 female, 2 male).
  fsdd_7_jackson_0.wav one Free Spoken Digit Dataset recording (8 kHz, already phone band).
  transcripts.txt      the LibriSpeech transcripts and the dataset licences.

LibriSpeech is CC BY 4.0 (https://www.openslr.org/12); FSDD is CC BY-SA 4.0
(https://github.com/Jakobovski/free-spoken-digit-dataset).

Why it exists: the learner records their own voice later with `record`;
until then every command works on these files.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from p01_phoneline import MIC_RATE_HZ
from p01_phoneline.io import duration_s, load_audio, write_wav
from p01_phoneline.resample import resample_to
from p01_phoneline.synth import speechlike

PACKAGE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = PACKAGE_DIR / "samples"
DATA_DIR = PACKAGE_DIR.parent / "data"
LIBRISPEECH_DIR = DATA_DIR / "LibriSpeech" / "dev-clean"
FSDD_DIR = DATA_DIR / "fsdd" / "recordings"

VOICE_UTTERANCE_ID = "652-129742-0000"
LIBRISPEECH_IDS = [VOICE_UTTERANCE_ID, "1272-128104-0000", "2412-153947-0002", "6313-66125-0001"]
FSDD_FILE = "7_jackson_0.wav"

VOICE_48K = SAMPLES_DIR / "voice_48k.wav"
SYNTH_VOICE_48K = SAMPLES_DIR / "synth_voice_48k.wav"
FSDD_SAMPLE = SAMPLES_DIR / f"fsdd_{FSDD_FILE}"
TRANSCRIPTS = SAMPLES_DIR / "transcripts.txt"


def librispeech_source(utterance_id: str) -> Path:
    speaker, chapter, _ = utterance_id.split("-")
    return LIBRISPEECH_DIR / speaker / chapter / f"{utterance_id}.flac"


def librispeech_sample(utterance_id: str) -> Path:
    return SAMPLES_DIR / f"libri_{utterance_id}.flac"


def librispeech_transcript(utterance_id: str) -> str:
    speaker, chapter, _ = utterance_id.split("-")
    listing = LIBRISPEECH_DIR / speaker / chapter / f"{speaker}-{chapter}.trans.txt"
    for line in listing.read_text().splitlines():
        if line.startswith(utterance_id + " "):
            return line.split(" ", 1)[1]
    raise KeyError(utterance_id)


def build_samples() -> list[tuple[str, int, float, str]]:
    """(Re)create every sample file; returns (file, rate Hz, seconds, source) rows."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    write_wav(SYNTH_VOICE_48K, speechlike(MIC_RATE_HZ), MIC_RATE_HZ)
    lines = ["LibriSpeech dev-clean (CC BY 4.0, https://www.openslr.org/12)"]
    if LIBRISPEECH_DIR.exists():
        for utterance_id in LIBRISPEECH_IDS:
            shutil.copyfile(librispeech_source(utterance_id), librispeech_sample(utterance_id))
            lines.append(f"{utterance_id} {librispeech_transcript(utterance_id)}")
        voice_16k, rate_hz = load_audio(librispeech_sample(VOICE_UTTERANCE_ID))
        write_wav(VOICE_48K, resample_to(voice_16k, rate_hz, MIC_RATE_HZ), MIC_RATE_HZ)
    else:
        print(f"note: {LIBRISPEECH_DIR} not found; keeping existing LibriSpeech samples")
    if (FSDD_DIR / FSDD_FILE).exists():
        shutil.copyfile(FSDD_DIR / FSDD_FILE, FSDD_SAMPLE)
    lines.append("FSDD (CC BY-SA 4.0, https://github.com/Jakobovski/free-spoken-digit-dataset): "
                 f"{FSDD_FILE} = the digit 7 spoken by speaker 'jackson'")
    TRANSCRIPTS.write_text("\n".join(lines) + "\n")
    return describe_samples()


def describe_samples() -> list[tuple[str, int, float, str]]:
    rows = []
    for path in sorted(SAMPLES_DIR.glob("*")):
        if path.suffix in (".wav", ".flac"):
            x, rate_hz = load_audio(path)
            rows.append((path.name, rate_hz, duration_s(x, rate_hz), _source(path.name)))
    return rows


def _source(name: str) -> str:
    if name == VOICE_48K.name:
        return f"LibriSpeech {VOICE_UTTERANCE_ID}, upsampled 16k -> 48k"
    if name == SYNTH_VOICE_48K.name:
        return "synth.speechlike(), seed 7"
    if name.startswith("libri_"):
        return "LibriSpeech dev-clean (original FLAC)"
    if name.startswith("fsdd_"):
        return "FSDD digit recording"
    return "your recording"
