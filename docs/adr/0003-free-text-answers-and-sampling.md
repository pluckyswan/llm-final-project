# ADR 0003: Free-text answers, ranked by sampled frequency

- **Status:** Accepted
- **Date:** 2026-12-20
- **Provenance:** Defaults proposed by Claude (decisions D2 and D3); accepted by Bella ("go").

## Context

The model has to name an artist. There is no fixed list of artists, and the rubric asks for an appropriate
sampling method in the inference pipeline.

## Decision

- The model answers with free text (the artist name).
- At inference time we draw N samples, count how often each distinct answer appears, and return the answers
  ranked by frequency. The top answer is the prediction for hit@1, and the top five for hit@5.
- We compare three settings: greedy decoding (temperature 0) and temperature sampling at 0.7 and 1.0.
  The setting served by default is chosen from the measured results, not in advance.

## Options considered

| Option | For | Against |
|---|---|---|
| **Free text, sample N, rank by frequency** (chosen) | Needs no artist list; gives a ranked list for hit@k; sampling has a measurable effect | The model can invent artists or vary spelling |
| Constrain the answer to a fixed candidate list | No invented artists | Needs a vocabulary of artists and extra tooling; more time than we have |
| Single greedy answer only | Simplest and fastest | No ranked list, so no hit@5; no sampling story |

## Consequences

- Higher temperature adds variety but is expected to lower hit@1. The comparison shows the size of that trade-off.
- Answers are normalized before matching (ADR 0006).
- Cost grows with N, so N is chosen from measured generation speed.

## Bella's reasoning

_To be added by Bella._
