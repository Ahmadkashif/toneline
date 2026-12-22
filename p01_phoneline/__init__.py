"""P1 Phone Line Lab: a NumPy-only audio library that follows a voice into a phone call.

What it is: small modules for WAV I/O, test signals, quantization and mu-law,
FIR filters, resampling, the DFT/FFT, the STFT, G.711 bytes and Twilio-style
20 ms frames, plus a CLI (`python -m p01_phoneline ...`) with one subcommand
per milestone demo.

Why it exists in a voice agent: every agent hears audio that has been sampled,
resampled, quantized and companded before any model sees it. Telephony audio
arrives as 8 kHz mu-law bytes in base64 frames, while ASR models expect 16 kHz
float audio. This package builds each conversion from scratch so you can
explain, measure and debug every one of them.

Tour: study-track/tours/p01.html (stops S1 to S15). Later projects import
`p01_phoneline.io`, `.stft`, `.resample`, `.quant` and `.g711`.
"""

# Sample rates used across the voice loop, in hertz.
MIC_RATE_HZ = 48_000    # a laptop or phone microphone
ASR_RATE_HZ = 16_000    # what most speech recognizers expect
PHONE_RATE_HZ = 8_000   # narrowband telephony (G.711)

# Twilio Media Streams send one message per 20 ms of audio.
TWILIO_FRAME_MS = 20
