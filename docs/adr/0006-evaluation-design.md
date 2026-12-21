# ADR 0006: Evaluate hit@k against rule baselines, split by repeat vs. new

- **Status:** Accepted
- **Date:** 2026-12-20
- **Provenance:** Proposed by Claude as part of the design draft; accepted by Bella ("go").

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

## Bella's reasoning

_To be added by Bella._
