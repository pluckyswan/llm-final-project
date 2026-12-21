# ADR 0006: Evaluate hit@k against rule baselines, split by repeat vs. new

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

The rubric treats a thoughtful evaluation with our own dataset as central. Simple rules can repeat artists but
can never name an artist that is not in the history, so the "new artist" cases are where a model can add value.

## Decision

- **Test set:** `data/test.jsonl`, from 332 users never seen in training (3,320 examples). Generation is slow, so
  a fixed random subset is scored; its size is set after measuring generation speed and recorded with the results.
- **Metrics:** hit@1 and hit@5 on the normalized artist string (lowercase, collapsed whitespace, punctuation removed).
- **Slices:** (a) *repeat*: the true artist appears in the 20 listens shown in the prompt; (b) *new*: it does not;
  (c) *low-variety histories*: prompts with only one distinct artist.
- **Systems compared:** rule "same as previous artist", rule "most frequent artist in the prompt", the untuned
  base model, and the LoRA model at each sampling setting (ADR 0003).

The "repeat vs. new" split is defined against the prompt's 20 listens. The exploratory numbers in ADR 0001 used
the whole day, so they are context only and not directly comparable.

## Options considered

| Option | For | Against |
|---|---|---|
| **hit@k by slice with rule baselines** (chosen) | Shows where the model helps, not only an average | Several numbers to explain |
| One overall accuracy | Simple | Hides that repeats are easy and new artists are the real test |
| Perplexity or loss only | Cheap | Does not measure what a user sees |

## Consequences

- Normalized string matching misses spelling variants and reordered collaboration credits, so scores are a lower bound.
- A model that copies the previous artist can score well overall; the new-artist slice guards against over-crediting it.

## Outcome (2026-12-20, [details](../evaluation.md))

- The slices changed the conclusion. On the 500-example subset the LoRA model (33.6% hit@1) looked like a small
  gain over the "previous artist" rule (32.6%); that gap was inside the noise, and on the full 3,320-example test
  set it reversed (34.8% vs. 35.4%). The new-artist slice shows the real picture: 0 of 248 right on the subset
  and 3 of 1,597 on the full set at greedy decoding, against 0 for the rules by design.
- The low-variety slice caught a defect that the overall number hid: the rule is always right on prompts with
  one repeated artist, while the model got 36 of 40 (all four misses were one rare name copied with a letter dropped).
- The test subset was 500 of 3,320 examples (252 repeat, 248 new, 40 low-variety), fixed by a seed so every
  system saw the same prompts.
- Examples from one listener are correlated, so the confidence intervals in the evaluation write-up are
  optimistic.

## Bella's reasoning

**At the time of the decision:** A simple rule is easy to understand, and it gives the accuracy number meaning right
away.

**Looking back:** Accuracy on its own can hide things like the shortcut we discovered the model using.
