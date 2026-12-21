# ADR 0005: Serve with FastAPI and an in-process model

- **Status:** Accepted
- **Date:** 2026-12-20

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
| Ollama | Familiar from earlier work | The MLX-to-Ollama adapter route is untested, so it is risky |

## Consequences

- One process, one model in memory, local only, no authentication.
- Requests are handled one at a time.
- The demo can run against the `/docs` page.

## Outcome (running the service; numbers checked 2026-12-21, [deployment guide](../deployment.md))

- With the model already cached, the service answered `/health` about 2 seconds after starting and held about 3.1 GB
  in memory.
- An 8-sample request took about 1.5 to 1.8 seconds, and a greedy request about 0.3 seconds. A bad `ADAPTER_PATH`
  stops startup with an error, and an empty history returns a 422.
- The first version failed with a 500 error ("There is no Stream(cpu, 0) in current thread") once the adapter was
  loaded. MLX keeps its compute streams per thread, and FastAPI runs ordinary endpoints in a thread pool. The model
  now loads and generates on one dedicated thread, with a regression test (`tests/test_predictor.py`). That also makes
  requests wait in line, as the Consequences say.
- The service was not load-tested, and the Ollama route was never tried.

## Bella's reasoning

**At the time of the decision:** I wanted full control over sampling and ranking, and I was familiar with FastAPI
from previous assignments.
