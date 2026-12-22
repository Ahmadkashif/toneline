"""Twilio-style 20 ms media frames: bytes -> base64 -> JSON messages, and back.

What it is: helpers that cut a stream of 8 kHz mu-law bytes into 20 ms
chunks (160 bytes each), base64 encode each chunk (216 characters) and wrap
it in a JSON message shaped like a Twilio Media Streams "media" event; plus
the reverse.

Why it exists in a voice agent: a phone agent's websocket receives about 50
of these messages per second per call and must send the same shape back.
Knowing the arithmetic (8000 samples/s x 1 byte x 0.020 s = 160 bytes,
4 * ceil(160 / 3) = 216 base64 characters) lets you size buffers, spot a
wrong codec instantly, and estimate bandwidth per call.

Message shape reference: https://www.twilio.com/docs/voice/media-streams/websocket-messages

Tour stops: S4 (arithmetic), S13 (packing and unpacking).
"""
from __future__ import annotations

import base64
import json
import math

from p01_phoneline import PHONE_RATE_HZ, TWILIO_FRAME_MS
from p01_phoneline.g711 import MULAW_SILENCE_BYTE

BASE64_INPUT_BYTES = 3    # base64 turns every 3 input bytes ...
BASE64_OUTPUT_CHARS = 4   # ... into 4 ASCII characters (6 bits each)
DEMO_STREAM_SID = "MZ" + "0" * 32   # placeholder id, same shape as Twilio's


# [S4] how many bytes is one frame?
def frame_bytes(sample_rate_hz: int, frame_ms: int, bytes_per_sample: int) -> int:
    """samples per frame x bytes per sample: 8000 x 0.020 x 1 = 160."""
    return sample_rate_hz * frame_ms // 1000 * bytes_per_sample


# [S4] base64 overhead
def base64_chars(n_bytes: int) -> int:
    """4 characters per started group of 3 bytes: 160 bytes -> 54 groups -> 216 chars."""
    return BASE64_OUTPUT_CHARS * math.ceil(n_bytes / BASE64_INPUT_BYTES)


# [S13] pack: chunk, pad the last chunk with silence, base64, wrap in JSON
def pack_media_messages(payload: bytes, frame_ms: int = TWILIO_FRAME_MS,
                        sample_rate_hz: int = PHONE_RATE_HZ,
                        pad_byte: int = MULAW_SILENCE_BYTE) -> list[dict]:
    """Split mu-law bytes into Twilio-shaped inbound media messages."""
    chunk_len = frame_bytes(sample_rate_hz, frame_ms, 1)
    messages = []
    for chunk_index, start in enumerate(range(0, len(payload), chunk_len)):
        chunk = payload[start:start + chunk_len]
        chunk = chunk + bytes([pad_byte]) * (chunk_len - len(chunk))  # last frame: pad
        messages.append({
            "event": "media",
            "sequenceNumber": str(chunk_index + 2),   # 1 is the "start" event
            "media": {
                "track": "inbound",
                "chunk": str(chunk_index + 1),
                "timestamp": str(chunk_index * frame_ms),
                "payload": base64.b64encode(chunk).decode("ascii"),
            },
            "streamSid": DEMO_STREAM_SID,
        })
    return messages


# [S13] unpack: base64 decode every payload, in chunk order, and join
def unpack_media_messages(messages: list[dict]) -> bytes:
    """Reverse of pack_media_messages (any padding stays at the end)."""
    ordered = sorted(messages, key=lambda message: int(message["media"]["chunk"]))
    return b"".join(base64.b64decode(message["media"]["payload"]) for message in ordered)


def message_json_bytes(message: dict) -> int:
    """Size of one message on the wire as compact JSON text (before websocket framing)."""
    return len(json.dumps(message, separators=(",", ":")).encode("utf-8"))
