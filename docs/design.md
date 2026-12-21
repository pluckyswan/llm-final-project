# Next-artist prediction: design

Status: approved by Bella on 2026-12-20 ("go"). Due: afternoon of 2026-12-21.
Scope: model, local API endpoint, evaluation, documentation, demo.
Decisions live in [`docs/adr/`](adr/README.md); this page is the overview.

## What Bella has said (her words)
- Dropped the gym-routine idea: "Limited data and I'm not inspired by it. There's not a lot to show there for evaluation and decision making."
- Likes the music direction: "music sounds cool"; unsure how to make it innovative.
- Chose the music path (next-artist prediction) over extending the meeting-card service.
- Wants clean development: PRs into `main`, and documentation beyond the README, including ADRs. Private repo for now.

## Goal
Given a listener's last 20 listens (artist and track), predict the next artist. Fine-tune a small language
model with LoRA on a laptop (MLX), serve it behind a local API with sampling controls, and compare it to
rule baselines, with results split into repeat and brand-new artists.

## Non-goals
- Predicting the exact track ([ADR 0001](adr/0001-predict-next-artist.md)).
- Using Bella's own Spotify export: the extended history can take up to 30 days, and Spotify's Developer Policy
  forbids training on Spotify content. Mentioned as future work.
- Serving through Ollama ([ADR 0005](adr/0005-serve-with-fastapi.md)).

## Verified facts (checked 2026-12-20)
- Data: ListenBrainz daily incremental dump 2861 (2026-12-19 00:00 to 2026-12-20 00:00 UTC), SHA-256 verified.
  8,834,317 listens from 35,167 users. ListenBrainz publishes listens as CC0.
- 427 users (1.2%) have over 500 listens in the 24h and make up 82.3% of listens, so they are excluded.
- Rule baselines on 1,471 ordinary listeners (103,736 predictions, history of the last 50, whole-day definition of "new"):
  same artist as previous 37.0% (median 28.3%); artist in last 10 47.9%; artist in last 50 56.3%;
  most frequent in last 50 21.4%; global top-10 artists 2.2%; next artist new that day 42.4% (median 40.0%).
- Prepared data: 6,930 train / 306 validation / 3,320 test examples from 2,310 / 306 / 332 users.
  Token lengths: median 313, 99th percentile 605.

## Schedule (estimates, not measured)
- Tonight: data prep, baselines on test users, start the LoRA run.
- Tomorrow morning: evaluation and sampling comparison, API.
- Tomorrow late morning: documentation and demo recording, with at least an hour of buffer.

## Risks
- The model may not beat the rules. The rubric rewards a thoughtful evaluation either way, so results are reported honestly.
- Artist names are free text with no IDs, so matching uses normalized strings and will miss some spelling variants.
- A single day of data may over-represent seasonal music.
