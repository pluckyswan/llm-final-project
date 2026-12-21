# Architecture

## Request flow (inference)
```
listening history (1 to 100 listens, oldest first; the last 20 are used)
  -> prompt.build_messages            src/prompt.py          same prompt format as training
  -> ArtistPredictor.sample_answers   src/predictor.py       N sampled answers from Qwen2.5-1.5B + LoRA (MLX)
  -> artist_scoring.rank_by_frequency src/artist_scoring.py  group spellings, rank by how often sampled
  -> POST /predict response           src/api.py             top 5 guesses with vote counts and shares
```

## Training and evaluation flow
```
ListenBrainz dump -> src/prep_data.py -> data/{train,valid,test}.jsonl (+ *_meta.jsonl)
data/train.jsonl  -> scripts/train.sh (mlx_lm.lora) -> adapters/<name>/
data/test*.jsonl  -> src/evaluate.py (rules + model) -> results/<label>.json
```

## Modules
| Module | Responsibility | Depends on |
|---|---|---|
| `src/prompt.py` | The single definition of the prompt and text cleaning | nothing |
| `src/artist_scoring.py` | Name normalization, frequency ranking, rule baselines, hit@k, slices | nothing |
| `src/predictor.py` | Load the model (plus adapter) and sample answers; rank them | prompt, scoring, `mlx_lm` |
| `src/prep_data.py` | Turn a dump into training and test files | prompt |
| `src/evaluate.py` | Score rules and the model on held-out users | scoring, predictor |
| `src/api.py` | HTTP interface | predictor, prompt |

`prompt` and `artist_scoring` are pure and import no ML library, so they are fast to test. MLX is
imported only inside `ArtistPredictor`, so the API tests and the evaluation helpers run with a fake
predictor. Training and serving share `src/prompt.py`; if they used different prompts, the tuned model
would be given a format it was never trained on.

## API
| Endpoint | Purpose |
|---|---|
| `GET /health` | Reports the loaded model and adapter |
| `POST /predict` | Body: `history` (1 to 100 `{artist, track}` items), `samples` (1 to 32, default 8), `temperature` (0 to 2, default 0.8). Returns up to 5 guesses with `votes` and `share`, plus `answers_used`, `model` and `adapter` |

Errors: `422` for an invalid body, `502` when the model produces no usable answer. The model loads once at
startup, requests are served one at a time, and there is no authentication, because the service is local.

Run: `uv run uvicorn api:create_app --factory --app-dir src --port 8000`, then open `/docs`.
`ADAPTER_PATH=none` serves the untuned base model for comparison.

## Sampling
With temperature 0 the model decodes greedily and returns one answer. With a higher temperature it draws
`samples` answers in one batch; answers that normalize to the same artist are grouped, and groups are ranked
by count (ties keep first-seen order). Hit@5 therefore needs temperature above 0. See
[ADR 0003](adr/0003-free-text-answers-and-sampling.md).

## Decisions
See [`docs/adr/`](adr/README.md).
