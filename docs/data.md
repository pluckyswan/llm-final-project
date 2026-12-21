# Data card

## Source
Public listening data from [ListenBrainz](https://listenbrainz.org), a listening-history service run by
the MetaBrainz Foundation. ListenBrainz publishes user listens under CC0 in downloadable dumps.

We use one daily incremental dump: `listenbrainz-dump-2861-20261220-000003-incremental`, covering
2026-12-19 00:00 to 2026-12-20 00:00 UTC. Its SHA-256 matched the published checksum. It contains
8,834,317 listens from 35,167 users. One listen is one JSON line with a username, a timestamp, and the
artist, track and release names as submitted by the listener's music player.

Spotify is not used. Its Developer Policy forbids training models on Spotify content, and a personal
export can take up to 30 days. See [ADR 0004](adr/0004-data-source-filter-and-split.md).

## What we keep
| Step | Rule | Why |
|---|---|---|
| Sample users | 1 in 5, by a stable hash of the username | Enough data for a laptop run |
| Drop automated accounts | Keep users with 30 to 500 listens in the 24 hours | 427 users (1.2%) had over 500 listens and made up 82.3% of all listens |
| Drop incomplete listens | Artist and track must both be present | Needed to build a prompt line |
| Split | By hash of the username: 80% train, 10% validation, 10% test | A user never appears in two splits |
| Examples | Per user: up to 3 (train), 1 (validation), 10 (test), at evenly spaced positions | Avoid near-duplicate windows from one listener |

Each example is the **previous 20 listens** (artist and track, oldest first) and the **next artist**.
Artist and track text is shortened to 60 characters and flattened to one line.

## Resulting dataset
| Split | Users | Examples |
|---|---|---|
| Train | 2,310 | 6,930 |
| Validation | 306 | 306 |
| Test | 332 | 3,320 |

Token lengths with the Qwen chat template: train median 313, 90th percentile 408, 99th percentile 605,
maximum 1,199. Training uses a maximum sequence length of 768, so the few longer examples are truncated.

The test set splits into 1,723 *repeat* examples (the true artist is in the 20-listen prompt), 1,597 *new*
examples (it is not) and 212 *low-variety* examples (the prompt contains a single distinct artist).

## Files
`data/` is not committed (it is regenerable with `src/prep_data.py`; see the README):
`train.jsonl`, `valid.jsonl`, `test.jsonl` (chat-format messages for `mlx_lm.lora`), matching
`*_meta.jsonl` files (history artists and target, for evaluation) and `stats.json`.

## Privacy
Usernames are used only in memory, to sample and split users. They are never written to disk. The files
contain artist and track names from public CC0 listens, with no user identifiers.

## Known limitations
- **One day only.** The dump is a single December day, so seasonal music may be over-represented. Not measured.
- **Free-text names.** Artist names come from players, with no IDs. Spellings and collaboration credits vary
  ("A, B & C" vs. "A, C & B"), so exact matching undercounts correct answers.
- **Heavy repetition.** Many prompts repeat one artist. The evaluation reports a separate low-variety slice.
- **Population.** ListenBrainz users are not a random sample of music listeners.
