# Experiment: artist embeddings for new-artist discovery

An offline experiment, run on 2026-12-21. It changes nothing in the served model or the API.

## The question
The tuned model names a brand-new artist (one not among the prompt's 20 listens) in 3 of 1,597 test examples, and
those examples are 48% of the test set ([evaluation](evaluation.md)). Counting which artists the same listeners
play ("co-occurrence") reached 2.07% to 2.76% hit@5 on them ([technique fit](technique-fit.md)). Does a vector for
each artist, learned from the same listening data, do better than the counts?

## Does the language model already do this?
Only in a different sense. A language model has an embedding for each token, and Qwen's vocabulary has 151,643
subword pieces. There is no vector for an artist: "Pixies" is 2 pieces, "Deftones" is 3 and "Sleigh Bells" is 4
(checked with Qwen's tokenizer on 2026-12-21). Whatever the model knows about related artists would come from text it
read in pretraining, not from what listeners play next, and our fine-tuning (6,930 examples from 2,310 listeners,
covering 31,582 distinct artists) is too small to add that signal, as the 3 of 1,597 new-artist hits suggest. An embedding trained on co-listening supplies it
directly.

## Method
1. **Data.** The same listeners as `scripts/cooccurrence_baseline.py`: ordinary listeners (30 to 500 listens) in the
   dump, minus the test listeners, who never contribute. One day is 14,640 listeners; two days is 23,793.
2. **Count and factorize.** Count how many listeners played each pair of artists, turn the counts into positive
   pointwise mutual information (PPMI), and factorize that matrix with a randomized SVD. Each artist becomes a
   unit-length vector. The vocabulary is artists with at least 2 listeners, capped at the 40,000 most-listened. Two
   ways of counting a pair were tried: **basket** (both artists are among a listener's 40 most-played) and
   **window** (the two were played within 10 listens of each other).
3. **Recommend.** Average the vectors of the prompt's artists and return the 5 nearest artists that are not in
   the prompt.

The code is `src/artist_embeddings.py` (pure numpy, 11 unit tests) and the runner is
`scripts/embedding_baseline.py`.

**Why PPMI plus SVD, and not training word2vec.** It needs only numpy, it is deterministic, and one fit takes about
13 seconds here. Levy and Goldberg showed that skip-gram with negative sampling implicitly factorizes a shifted PMI
matrix, and that SVD on a shifted PPMI matrix did at least as well as skip-gram on word similarity but worse on
analogies. Item2vec's
abstract reports results comparable to an SVD-based item similarity method ([related work](related-work.md#methods-behind-the-embedding-experiment)).
We did not train a skip-gram model, so this is item2vec-style, not item2vec.

**Fixed, not tuned:** smoothing exponent 0.75, window of 10 listens, 2-listener minimum, 40,000-artist cap, 4
power iterations in the SVD, seed 0.

## How it was evaluated
- **Tuning used held-back listeners.** Pair builder, dimension (32, 64, 128, 256) and singular-value weighting
  (0 or 0.5) are 16 settings. They were scored on 3,000 new-artist examples built from validation-split listeners
  (the way `prep_data.py` builds them), with those listeners' listens left out of the statistics.
- **The test set was scored once.** The chosen setting was fitted on all listeners except the test listeners and
  scored on the same 1,597 new-artist test examples as the co-occurrence baseline.
- **Paired comparison.** The co-occurrence baseline is re-run inside the same script, so both methods use the same
  listeners and examples. The same setting won in both runs: window, weighting 0.5, 256 dimensions.

## Results
Next artist is new to the prompt, 1,597 test examples, 95% Wilson intervals:

| Data | Method | hit@1 | hit@5 |
|---|---|---|---|
| One day | Most popular | 0.31% (0.13 to 0.73) | 0.81% (0.48 to 1.39) |
| One day | Co-occurrence | 0.56% (0.30 to 1.07) | 2.07% (1.48 to 2.89) |
| One day | **Embedding** | **1.25%** (0.81 to 1.93) | **3.13%** (2.38 to 4.10) |
| Two days | Most popular | 0.31% (0.13 to 0.73) | 0.94% (0.57 to 1.54) |
| Two days | Co-occurrence | 0.88% (0.52 to 1.47) | 2.76% (2.06 to 3.68) |
| Two days | **Embedding** | **1.57%** (1.06 to 2.30) | **3.94%** (3.10 to 5.02) |

Examples where exactly one of the two methods has the artist in its top 5:

| Data | Both right | Only embedding | Only co-occurrence | Sign test |
|---|---|---|---|---|
| One day | 17 | 33 | 16 | p = 0.021 |
| Two days | 25 | 38 | 19 | p = 0.016 |

In hit@5 the embedding is ahead by about 1.1 points with one day of data (50 right against 33) and 1.2 points with two
days (63 against 44). The two methods overlap only partly: together they get 66 and 82 examples.

**What drove the settings** (validation hit@5, window pairs, weighting 0.5, one day then two days):

| Dimension | 32 | 64 | 128 | 256 |
|---|---|---|---|---|
| One day | 1.90% | 2.50% | 3.07% | 3.33% |
| Two days | 1.70% | 2.53% | 3.20% | 3.80% |

Window pairs beat basket pairs at 256 dimensions (3.33% vs. 2.77% and 3.80% vs. 3.27%), and weighting 0.5 beat 0 (3.33%
vs. 2.73% and 3.80% vs. 3.23%). Full tables: `results/embedding_baseline_1day.txt`, `results/embedding_baseline_2days.txt`.

**Coverage.** The target artist is inside the 40,000-artist vocabulary in 65.0% (one day) and 67.3% (two days) of
examples, so about a third of new targets cannot be recommended at all. At least one prompt artist is in the vocabulary
in 98.6% of examples.

**Sanity check: nearest neighbors** (two days; the embedding recovers recognizable taste neighborhoods):

| Artist | Five nearest |
|---|---|
| Metallica | Iron Maiden, Ozzy Osbourne, Megadeth, Judas Priest, Black Sabbath |
| Kendrick Lamar | Kanye West, J. Cole, A$AP Rocky, Tyler, the Creator, Mac Miller |
| Taylor Swift | Sabrina Carpenter, Olivia Rodrigo, Ariana Grande, Miley Cyrus, Ed Sheeran |
| Daft Punk | Gorillaz, Justice, Modjo, Jamiroquai, Tame Impala |

With one day of data, Daft Punk's neighbors were a credit variant of the same act ("daft punk feat giorgio moroder")
and names that are not obviously related, so more data visibly helped. That is one example, not a measurement.

## What it means
- **The embedding is a better discovery signal than counts**, in both runs, at both hit@1 and hit@5. At hit@5 it is
  about 4 times the popularity baseline (3.13% vs. 0.81%, 3.94% vs. 0.94%), and at hit@1 it is 6 to 8 times the tuned
  model's 0.2% (3 of 1,597) on these same examples.
- **It is still small.** At 3.1% and 3.9% it finds the next artist in its top 5 for about 1 new-artist example in 32
  (one day) and 1 in 25 (two days). We cannot know in advance whether the next listen is new, so this does not raise the headline hit@1. It would fit
  as a "you might also like" suggestion, which is not built.
- **A rule on the listener's own earlier listens does as well or better.** About 10% of "new" targets had been played
  earlier the same day, and ranking the listener's own earlier artists (outside the 20-listen window) reached 4.45% to
  4.70% hit@5 on the same examples, against 3.13% for the embedding with one day of data
  ([technique fit](technique-fit.md#is-new-really-new-to-the-listener)). The intervals overlap and no paired test was
  run. The embedding adds a different source, other listeners' taste, and whether the two add up was not tested.
- **This is a data-volume effect more than a model-class result.** The embedding used 14,640 to 23,793 listeners' statistics and
  the tuned model saw 2,310. It does not show that embeddings beat language models in general.
- **More data helps**, as with the counts: two days beat one for both the counts and the embedding, at both cutoffs.
  (Popularity's hit@1 did not change, and its hit@5 moved from 0.81% to 0.94%.)

## Reproduction check
The script re-runs the existing co-occurrence baseline, so it doubles as a check on the pipeline.
- **Matches:** co-occurrence hit@5 is 2.07% (one day) and 2.76% (two days), and two-day hit@1 is 0.88%, all as recorded
  in [technique fit](technique-fit.md).
- **Differs by one example:** one-day co-occurrence hit@1 came out 0.56% (9 of 1,597) here against 0.63% (10 of 1,597)
  recorded earlier. Two more runs under different Python hash seeds (`PYTHONHASHSEED=1` and `2`, saved as
  `results/embedding_baseline_1day_hashseed1.txt` and `..._hashseed2.txt`) gave 0.63% and 0.56%. So that number depends
  on the hash seed. The likely cause is that equal candidate scores are ordered by the iteration order of a set of
  strings, which changes between runs; this was not traced further. It does not touch hit@5 in any run, and no
  conclusion here uses co-occurrence hit@1 on its own.
- **The embedding is not affected.** In all three one-day runs every embedding number, and every other line of the
  output except that one, was identical.

## Follow-up: larger vectors (exploratory)
In the main run the best dimension on validation was 256, the largest tried, so the curve might still have been
rising. A follow-up added 512 and 1,024 (`--dims 32 64 128 256 512 1024`). The rule was fixed before running: tune
on validation listeners only (`--tune-only`, which cannot score the test set), and look at the test set only if a
setting above 256 dimensions had the best validation hit@5, judged separately for each data size.

| Validation hit@5 (window, weighting 0.5) | 32 | 64 | 128 | 256 | 512 | 1,024 |
|---|---|---|---|---|---|---|
| One day | 1.90% | 2.57% | **3.30%** | 3.13% | 3.13% | 3.20% |
| Two days | 1.70% | 2.50% | 2.93% | 3.43% | 3.87% | **3.97%** |

- **One day: stop.** The best setting was 128 dimensions, and the curve is flat from 128 to 1,024. Larger vectors did not
  help, so the test set was not scored again for one day.
- **Two days: the rule triggered.** The best setting was 1,024 dimensions, so the test set was scored once more. **This
  makes the test set used twice, so the result below is exploratory** and does not replace the numbers in the main
  table.

| Two days, exploratory | hit@1 | hit@5 |
|---|---|---|
| Co-occurrence | 0.88% (0.52 to 1.47) | 2.76% (2.06 to 3.68) |
| Embedding, 256 dimensions (main run) | 1.57% (1.06 to 2.30) | 3.94% (3.10 to 5.02) |
| Embedding, 1,024 dimensions | 1.13% (0.71 to 1.77) | 4.45% (3.54 to 5.57) |

Against the counts, the 1,024-dimension embedding had 41 examples only it got right and 14 only the counts got right
(both right: 30; exact sign test p = 0.0004, optimistic for the reason below). Against the 256-dimension version it is
8 examples better at hit@5 (71 right against 63) and 7 examples worse at hit@1 (18 against 25).

**What it means.** Larger vectors do not change the conclusion. The embedding beats the counts at hit@5 by about 1.2
points at 256 dimensions and 1.7 at 1,024, and the exact figure depends on the dimension. The gap between 256 and
1,024 is a handful of examples, with hit@5 up and hit@1 down, so I would quote "about 4%" for two days and not read
1,024 as better.

**The tuning table is noisy.** Adding larger sizes changes the random sketch inside the SVD (the sketch had 276
columns before and 1,044 now), and the 256-dimension validation scores moved: 3.33% to 3.13% (one day) and 3.80% to
3.43% (two days). That is the likely cause, though it was not isolated. Differences below about 0.4 points on 3,000
validation examples should be read as noise. This also weakens "256 was the peak" in the main run: with one day of data
the curve is flat from 128 on. Outputs: `results/embedding_dims_1day.txt`, `results/embedding_dims_2days.txt` and
`results/embedding_dims_2days_exploratory.txt`.

## Staleness check: does yesterday's data work for today's listens? (exploratory)
Training, validation and test examples all come from the same 24 hours, split by listener and not by time, so none of
the results above say how quickly a fitted system goes stale. We have two consecutive dumps, so the statistics could
be fitted on the earlier one (dump 2859, dated Dec 19) and scored on the same 1,597 new-artist test examples from the
later one (dump 2861, dated Dec 20). The test listeners are excluded from the statistics on both days. The setting was
fixed in advance to the main run's choice (window, weighting 0.5, 256 dimensions), with no tuning (`--fixed-setting`).
The test set is used again here, for this one comparison, so the result is exploratory.

| New-artist examples, 1,597 | hit@1, same-day fit | hit@1, earlier-day fit | hit@5, same-day fit | hit@5, earlier-day fit |
|---|---|---|---|---|
| Most popular | 0.31% | 0.31% | 0.81% | 1.06% |
| Co-occurrence counts | 0.56% | 0.56% | 2.07% | 2.63% |
| Embedding | 1.25% | 0.75% | 3.13% | 3.26% |
| Listeners in the statistics | 14,640 | 15,564 | 14,640 | 15,564 |

The target artist was inside the 40,000-artist vocabulary for 65.0% of examples with the same-day fit and 65.4% with the
earlier-day fit. Output: `results/embedding_staleness_prev_day.txt`.

**Reading it.** Over a one-day gap there is no sign of staleness. At hit@5 the earlier-day fit did as well as the
same-day fit, or slightly better, for all three methods (counts 42 examples right against 33; popularity 17 against
13; embedding 52 against 50). That fits the earlier day having 6% more listeners and is within noise. The embedding's hit@1 was lower
(12 examples against 20), which I would not read much into at these counts. The share of targets covered by the
vocabulary did not change either, so one day of new artists did not show up as a gap.

**Against the embedding:** with the earlier-day fit its advantage over the counts is not clear. It got 29 examples
only it got right and the counts got 19 (both right: 23; sign test p = 0.19). The direction matches the main runs, but
this comparison is weaker.

**Limits.** One pair of days. Both dump dates fall on a weekend (a Saturday and a Sunday), so this says nothing about
weekday against weekend. The same community of listeners appears on both days, which favors persistence. A one-day
gap says nothing about weeks, or about new releases. The language model's staleness was not tested; that needs a day
after the one it trained on.

## Limits
- **Examples from one listener are correlated.** The 1,597 examples come from 332 test listeners. The intervals and the
  sign test treat examples as independent, so they are optimistic, and p = 0.02 should be read as suggestive. Usernames
  are not saved, so the test cannot be redone by listener.
- **The two runs are not independent replications.** The two-day data contains the one-day data, and both score the same
  test examples.
- **The choice of dimension is noisy.** Validation picked 256 in the main run, and 128 (one day) and 1,024 (two days)
  when the grid was extended. The test set was scored a second time for the two-day 1,024 setting, so it has been used
  twice; see the follow-up above.
- **Several choices were not tuned** (smoothing, window length, vocabulary cap, minimum listeners). The 40,000-artist
  cap leaves about a third of new targets unreachable.
- **Artist names are text, not identities.** Collaboration credits are separate strings ("daft punk feat giorgio
  moroder"), and a correct artist under another credit counts as a miss, so scores are a lower bound.
- **Co-occurrence is the only baseline besides popularity.** No published embedding-based music recommender was
  re-run, and the results cannot be compared with published numbers (different data and task).

## Reproduce
From the project root, with `data/test*.jsonl` built by `src/prep_data.py` (the dense 40,000 by 40,000 matrix alone is
6.4 GB, so close memory-hungry apps first):

```bash
DUMP=listenbrainz-listens-dump-2861-20261220-000003-incremental
zstd -dc $DUMP.tar.zst | tar -xOf - $DUMP/listens/0.listens | uv run python scripts/embedding_baseline.py
```

For two days, send both dumps' `listens/0.listens` (2859 and 2861) through the same stream. On the development machine
(M3 Pro) the runs took about 1.5 and 2 minutes. The follow-up adds `--dims 32 64 128 256 512 1024` (with `--tune-only` to
skip the test set), and takes 3 to 5 minutes because the factorization is larger. The staleness check streams only
dump 2859 and adds `--fixed-setting window 0.5 256` (about 45 seconds).

## Not tried
A vocabulary cap above 40,000; a real skip-gram model; merging collaboration credits; embeddings as candidates inside the
prompt, so the language model chooses among them (the "retrieve, then rank" pattern, which would need retraining; its
ceiling was measured in [retrieval direction](retrieval-direction.md)); combining the embedding with the counts.
