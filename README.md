# Next-artist prediction

Given a listener's last 20 listens, predict the artist they will play next. A small language model
(Qwen2.5-1.5B-Instruct) is fine-tuned with LoRA on a laptop using MLX, trained on public ListenBrainz
listening data, and served behind a local API. The model is compared against simple rules, with results
split into artists the listener already played and brand-new ones.

Class final project. The design and the reasoning behind each choice are in [`docs/`](docs/).

## Quickstart
Needs an Apple-silicon Mac, [`uv`](https://docs.astral.sh/uv/) and `zstd` (`brew install zstd`).

```bash
uv sync
```

**1. Prepare data.** Download one ListenBrainz daily dump from
<https://data.metabrainz.org/pub/musicbrainz/listenbrainz/incremental/> (this project used dump 2861), then
stream it into the prep script. Nothing is unpacked to disk.

```bash
DUMP=listenbrainz-listens-dump-2861-20261220-000003-incremental
zstd -dc $DUMP.tar.zst | tar -xOf - $DUMP/listens/0.listens | uv run python src/prep_data.py
```

**2. Train.** About an hour on an M3 Pro for the 1.5B model (the exact settings are in `scripts/train.sh`).

```bash
scripts/train.sh
```

**3. Evaluate.**

```bash
uv run python src/evaluate.py --baselines-only                                  # rules, full test set
uv run python src/evaluate.py --label base --n-examples 300                     # untuned model
uv run python src/evaluate.py --label lora --adapter adapters/qwen2.5-1.5b --n-examples 300
```

**4. Serve.**

```bash
uv run uvicorn api:create_app --factory --app-dir src --port 8000
```

Open <http://127.0.0.1:8000/docs>, or call it directly:

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{
  "history": [{"artist": "Pixies", "track": "Debaser"}, {"artist": "Deftones", "track": "Change"}],
  "samples": 8, "temperature": 0.7 }'
```

## Results
On all 3,320 held-out test examples (332 listeners never seen in training), first-guess accuracy (hit@1):

| System | All | Artist was in the prompt (1,723) | Artist was new (1,597) |
|---|---|---|---|
| Rule: guess the previous artist | 35.4% | 68.1% | 0.0% |
| **LoRA-tuned Qwen2.5-1.5B** | 34.8% | 66.9% | 0.2% (3 right) |

Fine-tuning clearly worked: on a 500-example subset the untuned model scored 18.0% and the tuned model 33.6%. But
the tuned model does not beat the one-line rule (34.8% vs. 35.4% on the full test set; the difference is within
noise), and it gets 3 of the 1,597 new-artist examples right. It learned to copy recent artists; discovering new
ones is unsolved here. Details, intervals and caveats: [docs/evaluation.md](docs/evaluation.md). What else was
tried, and what fits: [docs/technique-fit.md](docs/technique-fit.md).

One offline experiment looks at the part the model cannot do. Artist vectors learned only from which artists the
same listeners play name the next new artist within their top 5 for 3.1% of new-artist examples with one day of data
and 3.9% with two, against 2.1% and 2.8% for co-occurrence counts. That is a small number in absolute terms, and it is
not part of the served model: [docs/embedding-experiment.md](docs/embedding-experiment.md).

## Layout
| Path | What |
|---|---|
| `src/prompt.py` | The prompt format, shared by training and inference |
| `src/artist_scoring.py` | Name matching, ranking, rule baselines, hit@k |
| `src/predictor.py` | Model loading and sampling |
| `src/prep_data.py` | Dump to training and test files |
| `src/evaluate.py` | Evaluation runner |
| `src/api.py` | FastAPI service |
| `src/artist_embeddings.py` | Artist vectors from co-listening (offline experiment, not used by the API) |
| `scripts/train.sh` | LoRA training command |
| `scripts/embedding_baseline.py` | The embedding experiment ([write-up](docs/embedding-experiment.md)) |
| `tests/` | pytest suite (no model needed) |
| `docs/` | Design, ADRs, data card, architecture |

## Documentation
- [Design overview](docs/design.md)
- [Architecture decision records](docs/adr/README.md)
- [Data card](docs/data.md)
- [Architecture](docs/architecture.md)
- [Deployment](docs/deployment.md)
- [Training notes](docs/training.md)
- [Evaluation](docs/evaluation.md)
- [Related work](docs/related-work.md)
- [Technique fit](docs/technique-fit.md)
- [Embedding experiment](docs/embedding-experiment.md)
- [Retrieval direction](docs/retrieval-direction.md) (what we would build next, and its measured ceiling)
- [Rubric map](docs/rubric-mapping.md)
- [Demo script](docs/demo.md)
- [Demo slides](docs/slides.html) (open in a browser; arrow keys to move, N for speaker notes)

## Development
Work happens on short-lived branches and reaches `main` through pull requests. Run `uv run ruff check .`
and `uv run pytest` before opening one. Decisions that shape the project get an ADR in `docs/adr/`.
`data/`, training checkpoints and personal Spotify exports are git-ignored.
