# ADR 0001: Predict the next artist, not the next track

- **Status:** Accepted
- **Date:** 2026-12-20
- **Provenance:** Default proposed by Claude (decision D1 in the design draft); accepted by Bella ("go").

## Context

The task is next-listen prediction from a listener's recent history. An exploratory pass over one
ListenBrainz 24-hour dump (8,834,317 listens, 35,167 users) measured simple rules on 1,471 ordinary
listeners (30 to 500 listens that day, 103,736 predictions, history of the last 50 listens):

- the exact track already appeared in the last 50 listens 21.1% of the time on average (median 9.1%);
- the artist appeared anywhere in the last 50 listens 56.3% of the time (median 57.4%);
- the next artist had not been heard earlier that day 42.4% of the time (median 40.0%).

## Decision

The model predicts the **artist name** of the next listen.

## Options considered

| Option | For | Against |
|---|---|---|
| **A. Next artist** (chosen) | Realistic target; artist repeats are common, so there is a baseline to beat and a new-artist slice to learn from | Less specific than a track |
| B. Next track | Most useful to a listener | Track names are open-ended with many near-duplicates; exact repeats are rare (median 9.1% in the last 50) |
| C. Both | Complete | Doubles prompt and evaluation work, with a one-day deadline |

## Consequences

- Evaluation scores artist strings (see ADR 0006).
- Collaboration credits can be written in a different order ("A, B & C" vs. "A, C & B"), so exact string
  matching will miss some correct answers. This is a known limitation.

## Bella's reasoning

_To be added by Bella._
