# Customer brief: P1 Phone Line Lab (Toneline)

Written 22 Dec 2026. The customer problem was picked from a research vault of real-world problems; this brief aims the build at it.

**Scope:** Add-on to a finished build

**Customer:** Alarm contractors, building owners and telecom resellers moving alarm panels off copper phone lines

**The problem, as the customer would put it** (a paraphrase from research notes, not a quote from a real person): "The alarm line passed the dial-tone test, but the panel's signals don't reach the central station."

**Evidence:** Line backed by a URL. Research vault entry `niches/telecom-resellers/pots-line-replacement/fix.md`.

## What changes in the build

- P1 is built. This is a 2 hour add-on and needs your go.
- New `alarm` subcommand: synthesise the DTMF digit bursts alarm panels report with (formats such as Contact ID are DTMF based).
- Send them through four paths with ffmpeg, which on this machine encodes all of them: G.711 μ-law (already in P1), G.726 ADPCM, AMR-NB and G.723.1 (compressed speech codecs), then the worst one again with packet loss.
- Decode the digits with a Goertzel detector, a one-frequency DFT, which is new P1 math and a short deck stop.

## The demo you show

Play the tones before and after each path, then print a table with the path, the digits sent, the digits decoded and the error count.

## The number that answers the pain

Digit error rate per codec path, measured when built. Theory says μ-law keeps DTMF and the speech codecs can bend it; the run decides.

## Interview line

> An alarm line can pass a dial-tone test and still fail, because a compressed voice path keeps the dial tone and mangles the panel's DTMF report. Here is my digit error table per codec.

## Limits and guardrails

- The vault gives no count of failed alarm lines, so quote no failure rate.
- The source is a vendor announcement about POTS replacement. Don't say any named vendor has the fault.
