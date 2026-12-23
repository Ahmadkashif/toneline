# Toneline

Checks whether alarm-panel tones survive the trip over a VoIP line.

P1 of a 20-build voice AI portfolio: **Phone Line Lab**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Alarm contractors, building owners and telecom resellers moving alarm panels off copper phone lines.

**The problem, in their words** (paraphrased from research notes): "The alarm line passed the dial-tone test, but the panel's signals don't reach the central station."

**Status:** Built: the P1 core (demo, deck, 75 passing tests). The alarm-tone add-on in docs/BRIEF.md is not built yet.

## Run it

From this folder, once it is built:

```
./vl -m p01_phoneline demo
./vl -m pytest p01_phoneline -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p01.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
