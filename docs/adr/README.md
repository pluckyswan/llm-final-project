# Architecture decision records

One short file per decision that shapes the project. Each record says what was decided, what else was
considered, and why it matters, so a reader can follow the reasoning without the chat history.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-predict-next-artist.md) | Predict the next artist, not the next track | Accepted |
| [0002](0002-lora-on-qwen-with-mlx.md) | Fine-tune Qwen2.5-1.5B-Instruct with LoRA on MLX | Accepted (second-model comparison open) |
| [0003](0003-free-text-answers-and-sampling.md) | Free-text answers, ranked by sampled frequency | Accepted |
| [0004](0004-data-source-filter-and-split.md) | ListenBrainz 24h dump, human filter, split by user | Accepted |
| [0005](0005-serve-with-fastapi.md) | Serve with FastAPI and an in-process model | Accepted |
| [0006](0006-evaluation-design.md) | Evaluate hit@k against rule baselines, split by repeat vs. new | Accepted |

## Provenance

Every record has a **Provenance** line. On 2026-12-20 Bella reviewed the design draft (`docs/design.md`)
and replied "go" to all proposed defaults. Where a default was Claude's proposal, the record says so.
The **Bella's reasoning** field is left for Bella to fill in with her own words.

## Template

```
# ADR NNNN: Title
Status / Date / Provenance
## Context
## Decision
## Options considered
## Consequences
## Bella's reasoning
```
