# Which techniques fit this project?

After reviewing a classmate's public final project (a retrieval-augmented chatbot with QLoRA fine-tuning; I read its
README, architecture page, ADRs on evaluation, training and sampling, file list and CI file, not its source code),
this page asks of each technique: does it fit next-artist prediction? Each technique got a cheap test on our own
data, and the scripts are in `scripts/`. Where a technique does not transfer, the page says why.

Scale note: that project is roughly ten weeks old. This one is about a day old, so depth is not a fair comparison.

## Results at a glance
| Technique | Test we ran | Result | Fit |
|---|---|---|---|
| Let the evaluation choose between alternatives | Auditioned several ideas on the same test data (rows below) | Each was rejected or sized by a number | Fits; this is the method |
| Stratified evaluation | Already used: repeat, new, low-variety slices | Slices exposed that the model only copies | Fits; done |
| Check generalization (their trained-on vs. held-out recall check) | Scored 500 training-listener examples | Tuned model 39.6% vs. rule 37.2% on training listeners; 33.6% vs. 32.6% on test listeners. New artists 0.0% on both | Fits; small gap, not memorized |
| Abstain when unsure (their refusal training) | Used agreement among 8 sampled answers as confidence | See "Confidence" | Fits for the product; the model is not uniquely good at it |
| Two stages: candidates, then ranking (their retrieval plus reranking) | Co-occurrence candidates from other listeners | See "Collaborative candidates" | Fits weakly; improves with data |
| Learned vectors for candidates (not in their project) | Artist embeddings from co-listening, [separate experiment](embedding-experiment.md) | 3.13% hit@5 on new artists with one day of data and 3.94% with two, against 2.07% and 2.76% for counts | Fits; the best new-artist signal measured, still small |
| Deployment doc | Written and checked by running the steps ([deployment](deployment.md)) | Ready in about 2 s with a warm cache, 3.1 GB resident | Fits; done |
| Coverage gate, architecture diagram | Not tested; no model effect | n/a | Fits, cheap, not done |
| Synthetic training data with a faithfulness gate | n/a | Our data is real listening history | Does not fit |

## Confidence (abstaining)
Run: sampled decoding at T=0.7, 8 answers, seed 0, on the same 500 test examples (`scripts/analyze_confidence.py`).
The seeded run reproduced the earlier unseeded one (hit@1 33.0% vs. 33.2%).

| Agreement among the 8 sampled answers | Examples | hit@1 |
|---|---|---|
| under 0.50 | 218 | 3.2% |
| 0.50 to under 0.75 | 72 | 16.7% |
| 0.75 to under 1.00 | 69 | 40.6% |
| all 8 agree | 141 | 83.7% |

Answering only when agreement is at least 1.00 covers 28.2% of prompts and is right 83.7% of the time; at least
0.75 covers 42.0% and is right 69.5%. Agreement separates right from wrong answers better than a history-only signal
(AUC 0.917 vs. 0.837). But the "previous artist" rule with its own history-only confidence does about as well at
similar coverage: 67.7% right at 40.2% coverage and 86.3% at 23.4%, against the model's 69.5% at 42.0%. So abstaining
is valuable, and the model is not uniquely good at it. On repeat examples the answers fully agree 48.4% of the time;
on new-artist examples, 7.7%.

## Collaborative candidates (listeners who played X also played Y)
Co-occurrence counts were built from listeners who are not in our test set, with no language model
(`scripts/cooccurrence_baseline.py`). Evaluated on the 1,597 test examples where the next artist is new to the prompt:

| Data used | Listeners | Target seen anywhere | Reachable from a prompt artist | hit@1 | hit@5 | Popularity hit@5 |
|---|---|---|---|---|---|---|
| One day | 14,640 | 73.7% | 52.3% | 0.63% | 2.07% | 0.81% |
| Two days | 23,793 | 78.1% | 59.7% | 0.88% | 2.76% | 0.94% |

The one-day hit@1 of 0.63% moves between 0.56% and 0.63% depending on Python's hash seed (ties between equal scores);
the other figures did not change across runs ([embedding experiment](embedding-experiment.md#reproduction-check)).

There is a real but small signal, and it grows with data. The tuned model's new-artist hit@5 on 248 examples was
0.0% to 0.8% across settings, which is too few examples to separate from 2%. The comparison is not like for like:
these statistics use far more listeners than the model's 2,310 training listeners. Even at 2.76%, the new-artist
share of the test set (about half) means a gain of roughly one point in overall hit@5.

## Other techniques tried
| Idea | Test | Result | Fit |
|---|---|---|---|
| Constrain answers to artists in the prompt | Sorted the model's 500 answers into kinds of mistake (`scripts/analyze_errors.py`) | Copy slips are 0.8% of examples; right artist in the prompt but the model named one outside it: 3.0% | Little to gain (about 4 points at most) |
| Learned ranker over the prompt's artists | Logistic regression on recency, counts, run length, variety, trained on training listeners (`scripts/history_ranker_baseline.py`) | 68.1% on repeat examples, identical to "previous artist"; overall hit@1 35.4% | No gain over the rule |
| Pause length as a signal | Same-artist rate by time since the previous listen | 38.6% under 6 min, 32.5% at 6 to 30 min, 24.2% at 30 min to 2 h, 20.1% beyond; but 87.9% of listens fall under 6 min | Small: touches about 12% of listens |
| Look further back than the 20-listen window | Two rules that use only the listener's own earlier listens (`scripts/earlier_listens_check.py`, [below](#is-new-really-new-to-the-listener)) | 4.45% to 4.70% hit@5 on new-artist examples | Fits; the best new-artist signal measured, not yet combined with the others |

Where the model's mistakes come from (greedy, 500 examples): correct 33.6%; new-artist example where it named an
artist from the prompt 33.6%; new-artist example where it named another artist 16.0%; right artist in the prompt but
it picked a different prompt artist 13.0%; right artist in the prompt but it named an outside artist 3.0%; near-miss
spelling 0.8%.

## Is "new" really new to the listener?
An example counts as "new" when its target is not among the 20 listens in the prompt. That is not the same as new to
the listener, who may have played the artist 30 listens ago. `scripts/earlier_listens_check.py` rebuilds the test
examples exactly as `prep_data.py` did (all 3,320 matched the saved test file) and keeps every listen before the
window. Results on the 1,597 new-artist test examples (`results/earlier_listens_check.txt`):

| Measure | Result |
|---|---|
| Examples with any listens before the window | 1,430 (89.5%) |
| Target was already played before the window | 159, which is **9.96%** (95% interval 8.58% to 11.52%); 11.1% of the examples that have earlier listens |
| How often they had played it | Once: 60%; 2 to 4 times: 35%; 5 or more: 6% |
| Listens since the last play | Median 30 (quartiles 24 and 49), so mostly just beyond the window edge |

Two rules that use only the listener's own earlier listens, ranking artists that are not in the window:

| Rule | hit@1 | hit@5 |
|---|---|---|
| Most-played earlier artist | 1.94% (1.37 to 2.74) | 4.70% (3.76 to 5.85) |
| Most recent earlier artist | 2.07% (1.48 to 2.89) | 4.45% (3.54 to 5.57) |

About one "new" target in ten is a returning artist, so the new-artist slice mixes discovery with recall of taste. A
rule that needs no other listeners and no model reaches 4.5% to 4.7% hit@5 on it. For comparison, on the same
examples, other listeners' co-occurrence counts reached 2.07% and the embedding 3.13% with one day of data. Those
intervals overlap, and no paired test was run, so read it as "at least as good", not "better".

Limits: the dump covers 24 hours, so "earlier" misses anything the listener played on other days, and the 10% is a
lower bound on how many targets they already knew. Examples from one listener are correlated, so the intervals are
optimistic. The earlier-listens rules and the embedding were not combined; whether they add up is untested.

## What this adds up to
- On examples where the next artist is in the prompt, nothing we tried beats "guess the previous artist" by more than
  noise: not the tuned model (34.8% vs. 35.4% on the full 3,320-example test set), not a learned ranker, not extra
  features. The headroom there (13.7 points of wrong picks on the full set) is not reachable from the prompt's
  history alone.
- The measured room is in new-artist discovery. Collaborative candidates reach 2.07% to 2.76% hit@5, and artist
  embeddings learned from the same listening data reach 3.13% to 3.94% ([experiment](embedding-experiment.md)); the
  tuned model gets 3 of 1,597 right at hit@1 (0.2%). About 10% of the "new" targets were artists the listener had
  already played that day, and a rule on the listener's own earlier listens reaches 4.5% to 4.7% hit@5. That suggests
  part of the "discovery" gap is a window that is too short, not a missing recommender. This is reasoned from these
  numbers; nothing was retrained with a longer window.
- Several techniques fit as method and documentation, not as model gains: seeded evaluation, a confidence signal in
  the API, a generalization check, a deployment doc.

## Limits
One dump day for the test set, 500 examples for most model rows, examples from one listener are correlated, and the
collaborative check uses more listeners than the model saw. The learned ranker and collaborative baseline share the
same test examples as the model, and none of them are tuned on it.
