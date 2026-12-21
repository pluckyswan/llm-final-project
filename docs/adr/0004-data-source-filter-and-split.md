# ADR 0004: ListenBrainz 24-hour dump, human filter, split by user

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

The data source follows from the project's direction, music listening, which Bella chose. The filter and
sampling rules below were set in the design draft, not by Bella.

ListenBrainz publishes listening data under CC0 as daily incremental dumps, so no API key is needed. Spotify's
Developer Policy bans training models on Spotify content, and a personal Spotify export can take up to 30 days,
so neither is used. One dump (`listenbrainz-dump-2861`, 2026-12-19 00:00 to 2026-12-20 00:00 UTC, SHA-256
verified) holds 8,834,317 listens from 35,167 users.

In that dump, 427 users (1.2%) have more than 500 listens in the 24 hours and account for 82.3% of all
listens. One account has 262,081. These are not human listening patterns.

## Decision

- Keep users with **30 to 500 listens** in the window. Rule of thumb from the design draft: about 480 three-minute tracks
  fit in a day, so 500 is a generous human ceiling.
- Sample **1 in 5 users** by a stable hash.
- Assign each user to train, validation or test by a hash of the username (80%, 10%, 10%), independent of the
  sampling hash. A user never appears in two splits.
- Build up to 3 (train), 1 (validation) and 10 (test) examples per user from evenly spaced positions. Each
  example is the previous 20 listens and the next artist.
- Write no usernames to disk.

Resulting sizes: 2,310 / 306 / 332 users and 6,930 / 306 / 3,320 examples (train / validation / test).

## Options considered

| Option | For | Against |
|---|---|---|
| **Filter heavy accounts, split by user** (chosen) | Removes automated accounts; test users are new to the model | Does not measure learning one person's taste over time |
| Use all users | More data | 82.3% of listens come from 1.2% of users, which would dominate training |
| Split by listen or by time | Matches a real "future listens" setting | Leaks a user's habits into the test set unless done carefully |
| Several days of dumps | More variety | More download and processing time |

## Consequences

- The data is a single December day, so seasonal music may be over-represented. This is not measured.
- Many prompts have little variety: some histories contain a single artist repeated 20 times. The evaluation
  reports a separate slice for these (ADR 0006).
- Sampling 1 in 5 users left 332 test listeners behind the 3,320 test examples, and no other rate was tried. Examples
  from one listener are correlated, so the evaluation's intervals are optimistic ([evaluation](../evaluation.md)).
- The dump is regenerable with `src/prep_data.py`, so `data/` is not committed.

## Bella's reasoning

**At the time of the decision:**

- I wanted to look at the available data before choosing an idea, so we wouldn't commit to one and then run into
  the same data problem, which would waste time.
- Spotify's policy ruled it out on its own.
- Filtering made sense to clean up the data instead of trusting it blindly.
- 1 in 5 seemed like a reasonable number, and it gave us a good range of listeners. Choosing users with a stable
  hash is what made the sample reproducible.
- Splitting by user keeps the model from taking a shortcut by remembering the same user.

**Looking back:**

- I hadn't considered that listener behavior can change with the calendar, such as holidays or personal events.
  Spotify's daylist is a similar idea: the mood of listening changes with the time of day.
