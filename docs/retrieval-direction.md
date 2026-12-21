# Direction: retrieve candidates, then let the model choose

Nothing here is built. This page records what we measured about the idea, what it would take, and why it is
documented and not implemented. It was measured on 2026-12-21.

## The idea
The tuned model has to recall an artist name from memory, and for new artists it almost never can (3 of 1,597 test
examples). The alternative is two stages, the same shape as retrieval-augmented generation:
1. **Retrieve** a shortlist of candidate artists cheaply, from sources that carry the missing signal: the artist
   embedding (other listeners' taste) and the listener's own earlier listens.
2. **Choose.** Put the shortlist in the prompt and have the model pick one, using what it can see that the sources
   cannot: the order and recency of the last 20 listens.

Choosing from a list is easier than recalling a name. Spotify's pipeline is described as candidates then ranking, and
the production systems we found split the work the same way ([related work](related-work.md#how-production-systems-split-the-work)).

## What limits it: the ceiling
A model that chooses from a shortlist can never be right when the target is missing from it. So the first number to
know is **recall@K**: how often the next new artist is among the top K candidates.
`scripts/candidate_recall.py` measures that on **validation-split listeners only** (3,000 new-artist examples, their
listens left out of the statistics, the test set never read), with the embedding fixed to the main run's setting.

Share of new targets inside the top K candidates, one day of data, then two days:

| Source | K=5 | K=10 | K=20 | K=30 | K=50 | K=100 |
|---|---|---|---|---|---|---|
| Embedding | 3.3% / 3.8% | 5.3% / 6.3% | 8.1% / 9.7% | 10.5% / 11.8% | 14.3% / 15.0% | 19.2% / 20.9% |
| Other listeners' counts | 2.8% / 2.8% | 4.3% / 4.3% | 5.9% / 6.3% | 7.5% / 8.4% | 10.0% / 11.2% | 14.1% / 16.1% |
| Listener's own earlier listens | 5.2% / 5.5% | 6.9% / 7.5% | 8.7% / 9.7% | 9.4% / 10.7% | 10.0% / 11.5% | 10.2% / 12.0% |
| Most popular | 0.8% / 0.6% | 1.3% / 1.2% | 2.4% / 2.3% | 3.5% / 3.1% | 4.9% / 4.5% | 7.6% / 7.7% |
| **Embedding merged with own earlier listens** | 5.4% / 5.6% | 8.9% / 9.3% | 12.5% / 14.0% | **15.4% / 17.2%** | 19.8% / 21.5% | 25.0% / 27.3% |

The standard error is about 0.4 points near 5% and 0.7 near 15%. Outputs: `results/candidate_recall_1day.txt` and
`results/candidate_recall_2days.txt`.

## How to read it
- **The ceiling is much higher than the top-5 numbers suggest.** The best top-5 list contains the target 5.4% to 5.6%
  of the time, but a 30-name list contains it 15.4% to 17.2% of the time. The two sources complement each other:
  with one day of data at K=30 the embedding alone gets 10.5% and own history 9.4%, and merging them gets 15.4%
  (two days: 11.8%, 10.7% and 17.2%).
- **The listener's own history saturates early** (about 10% to 12%) because it can only name artists they already
  played that day. The embedding keeps growing with K because it can name artists they have not played.
- **The ceiling is not the accuracy.** It is the best a chooser could do with a perfect pick. Reaching a hit@1 of 5%
  on new-artist examples from a 30-name list would need the model to pick correctly in about one case in three where
  the target is present (5% / 15.4% to 17.2%). Whether a 1.5B model can do that is unknown, and the best
  single-source hit@1 so far is about 2% (the listener's own earlier artists: 1.94% to 2.07% on the test set).
- **If it worked at that level, the headline would move by about 2 points.** New-artist examples are 48% of the test
  set, so 5% on that slice instead of 0.2% adds about 0.48 x 4.8 = 2.3 points of overall hit@1. This is arithmetic on a
  scenario, not a forecast.
- **Long lists are costly.** 100 names is a long prompt. K between 30 and 50 looks like the realistic range.

## What building it would take
Estimates, not measurements (the training and scoring times are scaled from the 59-minute and 21-minute runs):

| Step | Estimate |
|---|---|
| Build candidates for train, validation and test, without a listener's own data leaking into their candidates | 1 to 1.5 hours |
| New prompt format, with training and serving kept identical, plus tests | 30 to 45 minutes |
| Retrain (longer prompts) | about 1.5 hours of machine time |
| Full-test scoring | about 30 minutes |
| API changes (load the embedding, add the candidate step), tests, deployment doc | about 1 hour |
| Docs, an ADR, pull requests | about 1 hour |

Roughly 5 to 7 hours, mostly in sequence.

## Risks
- **The model may keep copying.** Copying the previous artist is right about a third of the time, and nothing in the
  prompt format removes that. Training would have to teach when to deviate, and the candidate list gives it a reason to,
  but this was not tested.
- **The listener's own earlier listens only exist within the 24-hour dump**, so the own-history ceiling is a lower bound
  on what a longer history would give.
- **The test set has not been touched.** These numbers are on validation listeners. A built system would be scored on
  the test set once, as the main results were.
- **Staleness is not a strong reason to prefer this.** A one-day check found no sign that yesterday's co-listening
  statistics go stale ([embedding experiment](embedding-experiment.md#staleness-check-does-yesterdays-data-work-for-todays-listens-exploratory)).
  The case for retrieval here is the missing taste signal, not freshness.

## Decision
Not built before the deadline. This page is the case for building it next. A sensible first step would be a smaller
test than the full pipeline: prompt a few hundred validation examples with candidates and see whether the untuned or
tuned model uses them, before retraining anything.
