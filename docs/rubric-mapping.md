# Rubric map

Where the evidence for each rubric row lives, and the gaps. This lists evidence and is not a self-score; the
grader decides. Rubric: `Final Project Rubric.pdf` (100 points).

## I. Model and inference (40)
### Model functionality (20)
Rubric asks for a trained model that runs and gives meaningful output, a LoRA if trained, and a thoughtful
evaluation with an evaluation dataset.
- **Trained LoRA:** Qwen2.5-1.5B-Instruct, rank 8, 1,500 steps, about 59 minutes on an M3 Pro. The final adapter is
  committed (`adapters/qwen2.5-1.5b`). See [training notes](training.md).
- **Evaluation dataset:** 3,320 test examples from 332 listeners never seen in training; 500 scored with a fixed seed.
  See the [data card](data.md) and [ADR 0006](adr/0006-evaluation-design.md).
- **Evaluation process:** two rule baselines, the untuned model, three sampling settings, three checkpoints, slices
  (repeat, new, low-variety), 95% intervals and an analysis of what the model answers. See [evaluation](evaluation.md).
- **Gaps:** the tuned model does not beat the "previous artist" rule (34.8% vs. 35.4% on the full test set) and
  gets 3 of 1,597 new-artist examples right. Examples from one listener are correlated, so intervals are optimistic.
  One training run, one day of data.

### Innovation and creativity (20)
Rubric asks for a real stretch and an understanding of where the field sits.
- **Evidence:** the project moved to an open CC0 source after finding that Spotify's Developer Policy forbids
  training on its content ([ADR 0004](adr/0004-data-source-filter-and-split.md)); the data-quality finding that 1.2%
  of users made 82.3% of listens; slicing by repeat and new artists, which showed the model mostly copies; the
  observation that validation loss was a poor guide to hit@1; and an offline experiment that targets the model's weak
  spot, artist embeddings learned from co-listening, which beat co-occurrence counts on new artists (3.13% vs. 2.07%
  hit@5 with one day of data, 3.94% vs. 2.76% with two), tuned on held-back listeners and scored once on the test set
  ([embedding experiment](embedding-experiment.md)); and a measured ceiling for the next step the evidence points to,
  retrieving candidates and letting the model choose ([retrieval direction](retrieval-direction.md)). See
  [related work](related-work.md) and [technique fit](technique-fit.md), which tests seven ideas on our own data.
- **Gaps:** next-listen prediction with a language model is not new, and the model did not beat the baseline. The
  embedding result is small in absolute terms, is not in the served model, and its intervals are optimistic because
  examples from one listener are correlated. Only a handful of papers' abstracts were read, not the full texts. A
  second model size was not tried.

## II. Production environment and programmability (30)
### Environment setup (15)
- **Evidence:** a local FastAPI service that loads the model and adapter once (`src/api.py`, `GET /health`,
  `POST /predict`, interactive `/docs`), run live with the tuned adapter. CI runs lint and tests on every pull
  request. See [deployment](deployment.md), [architecture](architecture.md) and
  [ADR 0005](adr/0005-serve-with-fastapi.md). The deployment steps were run end to end on 2026-12-21.
- **Real problem found and fixed:** MLX streams are per thread, so the first version crashed with a 500 once an
  adapter was loaded. The model now runs on one dedicated thread, with a regression test.
- **Gaps:** local only (Apple silicon), no authentication, one request at a time, no cloud deployment.

### Inference pipeline (15)
- **Evidence:** history, prompt, N sampled answers, ranking by frequency (`src/predictor.py`,
  `src/artist_scoring.py`). Sampling was chosen from measurements: greedy 33.6% hit@1; T=0.7 33.2% hit@1 and 38.0%
  hit@5; T=1.0 33.0% and 36.6% ([ADR 0003](adr/0003-free-text-answers-and-sampling.md)). Measured speed on an M3 Pro:
  about 0.3 s per greedy request, about 1.4 to 1.9 s with 8 samples. The model is loaded once, and the samples come
  from one batched call.
- **Gaps:** no prompt-prefix caching. Sampled runs can be seeded (`--seed`), but the sampled rows in the main
  results table were run before that existed.

## III. Documentation and presentation (30)
### Technical documentation (15)
Rubric lists model, inference pipeline, API, deployment process and sampling method.
- [README](../README.md) (run steps), [architecture](architecture.md) (pipeline, API, sampling), [data card](data.md),
  [training notes](training.md), [evaluation](evaluation.md), [ADRs](adr/README.md), `docs/design.md`.
- Each ADR's "Bella's reasoning" section is in Bella's own words, labeled "at the time" or "looking back."

### Demo and presentation (15)
- **Evidence:** [demo script](demo.md) with ready-to-paste requests in `docs/demo/`.
- **Gap:** the recording is not made yet.
