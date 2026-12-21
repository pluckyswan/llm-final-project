# ADR 0003: Free-text answers, ranked by sampled frequency

- **Status:** Accepted
- **Date:** 2026-12-20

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
| Constrain the answer to a fixed candidate list | No invented artists | Needs a vocabulary of artists and extra tooling |
| Single greedy answer only | Simplest and fastest | No ranked list, so no hit@5; no sampling story |

## Consequences

- Higher temperature adds variety but is expected to lower hit@1. The comparison shows the size of that trade-off.
- Answers are normalized before matching (ADR 0006).
- Cost grows with N. N = 8 was used for every sampled run, and no other value was compared.

## Outcome (measured 2026-12-20, 500 test examples, [details](../evaluation.md))

| Setting | hit@1 | hit@5 | Time for 500 prompts |
|---|---|---|---|
| Greedy (T=0) | 33.6% | 33.6% (one answer only) | 191 s |
| T=0.7, 8 samples | 33.2% | 38.0% | 886 s |
| T=1.0, 8 samples | 33.0% | 36.6% | 946 s |

- Sampling did not change hit@1 beyond noise, and it bought a few points of hit@5 at roughly 4.6 times the time.
- T=0.7 had the best hit@5 with hit@1 tied to greedy, so **0.7 is the served default** (changed from the 0.8
  in the first draft of the API, which was never measured).
- The prediction that higher temperature lowers hit@1 held only weakly: 33.6%, 33.2%, 33.0% is inside the noise.
- Higher temperature did push the model off the prompt's artists (top answer from the prompt: 80.2% at T=0,
  59.6% at T=1.0), but those new guesses were almost never right (1 of 248 new-artist examples).
- Later check on a fixed candidate list: among the 1,597 new-artist test examples, the right artist appeared anywhere
  in other listeners' data 73.7% of the time with one day of data and 78.1% with two, so a list built from that data
  would miss 26.3% and 21.9% of them. Restricting answers to the prompt's artists gained at most about 4 points
  ([technique fit](../technique-fit.md)).

## Bella's reasoning

**At the time of the decision:** A fixed list would put limits on the model and confine it to that list, so I
inferred that free-text answers were the better choice.

**Looking back:** Much of my reasoning at the time was inference, and later results confirmed it, as with the
free-text choice. Sampling also gave us a confidence signal.
