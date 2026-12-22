# Toneline

Checks whether alarm-panel tones survive the trip over a VoIP line.

P1 of the voice AI study track: **Phone Line Lab**. Private repo.

**Customer:** Alarm contractors, building owners and telecom resellers moving alarm panels off copper phone lines.

**Their pain:** "The alarm line passed the dial-tone test, but the panel's signals don't reach the central station."

**Status:** Built: the P1 core (demo, deck, tests). The alarm-tone add-on in docs/BRIEF.md is not built yet and needs the user's go.

## Run it

From this folder, once it is built:

```
./vl -m p01_phoneline demo
./vl -m pytest p01_phoneline -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p01.html`
- `CLAUDE.md`: the rules the building agent follows.
