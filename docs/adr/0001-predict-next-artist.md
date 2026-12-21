# ADR 0001: Predict the next artist, not the next track

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

The task is next-listen prediction from a listener's recent history. An exploratory pass over one
ListenBrainz 24-hour dump (8,834,317 listens, 35,167 users) measured simple rules on 1,471 ordinary
listeners (30 to 500 listens that day, 103,736 predictions, history of the last 50 listens):

- the exact track already appeared in the last 50 listens 21.1% of the time on average (median 9.1%);
- the artist appeared anywhere in the last 50 listens 56.3% of the time (median 57.4%);
- the next artist had not been heard earlier that day 42.4% of the time (median 40.0%).

A separate check on track titles (`scripts/same_title_check.py`, `results/same_title_check.txt`) read a 2-million-listen
slice of the same dump. 10.4% of its distinct titles were used by two or more different artists, and those titles
covered 42.4% of listens (for example "Intro" under 340 artists; the same figure as the last bullet above by
coincidence, and a different measure). So a title alone does not identify a track. The
slice is not a random sample, December covers such as "Silent Night" inflate the figure, and the artist grouping is
approximate.

## Decision

The model predicts the **artist name** of the next listen.

## Options considered

| Option | For | Against |
|---|---|---|
| **A. Next artist** (chosen) | Realistic target; artist repeats are common, so there is a baseline to beat and a new-artist slice to learn from | Less specific than a track |
| B. Next track | Most useful to a listener | Track names are open-ended with many near-duplicates; exact repeats are rare (median 9.1% in the last 50); a title alone does not identify a track (see Context) |
| C. Both | Complete | Doubles prompt and evaluation work |

## Consequences

- Evaluation scores artist strings (see ADR 0006).
- Collaboration credits can be written in a different order ("A, B & C" vs. "A, C & B"), so exact string
  matching will miss some correct answers. This is a known limitation.

## Bella's reasoning

**At the time of the decision:** Predicting the next track would have to infer the next artist as well.

**Something I considered later, while we were working:** Based on our dataset, we didn't have enough tag data. I
think tags would help more with predicting the next track.
