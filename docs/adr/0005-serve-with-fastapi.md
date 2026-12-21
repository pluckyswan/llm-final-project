# ADR 0005: Serve with FastAPI and an in-process model

- **Status:** Accepted
- **Date:** 2026-12-20
- **Provenance:** Default proposed by Claude (decision D6); accepted by Bella ("go").

## Context

The rubric asks for the model to be reachable through an API endpoint and for a documented inference pipeline.
The class assignments A9 to A11 already used FastAPI. `mlx-lm` can load a base model plus a LoRA adapter
directly in Python. Serving a fine-tuned MLX model through Ollama is untested on this machine.

## Decision

A small **FastAPI** app loads the model and adapter once at startup, exposes one prediction endpoint that takes a
listening history and sampling settings, and returns ranked artist guesses.

## Options considered

| Option | For | Against |
|---|---|---|
| **FastAPI + in-process `mlx-lm`** (chosen) | Full control over sampling and ranking; free interactive docs page at `/docs`; same stack as earlier work | We own the request and response handling |
| `mlx_lm.server` (OpenAI-style) | Less code | Ranking by sampled frequency would live in the client; less control |
| Ollama | Familiar from earlier work | The MLX-to-Ollama adapter route is untested; risky on a deadline |

## Consequences

- One process, one model in memory, local only, no authentication.
- Requests are handled one at a time.
- The demo can run against the `/docs` page.

## Bella's reasoning

_To be added by Bella._
