# Evaluation

How well the LoRA-tuned model predicts the next artist, compared with simple rules and the untuned base model.
The design is in [ADR 0006](adr/0006-evaluation-design.md); this page has the measured results. Everything here
can be regenerated: `src/evaluate.py` writes `results/*.json` and `scripts/analyze_predictions.py` prints the
extra analysis.

## Setup
- **Test set:** 500 examples drawn with a fixed seed from the 3,320 held-out examples (332 listeners the model
  never saw in training). Every system saw the same 500 prompts.
- **Slices:** 252 *repeat* examples (the true artist is among the 20 listens in the prompt), 248 *new* examples
  (it is not), and 40 *low-variety* examples (the prompt contains one artist only).
- **Metrics:** hit@1 and hit@5 on normalized artist names (lowercase, punctuation removed).
- **Systems:** two rules, the untuned Qwen2.5-1.5B-Instruct, and the same model with the LoRA adapter
  (`adapters/qwen2.5-1.5b`, final checkpoint). Model rows use greedy decoding (T=0, one answer) or 8 sampled
  answers ranked by frequency (T=0.7 and T=1.0).

## Results
| System | hit@1 all | hit@5 all | hit@1 repeat | hit@1 new | hit@5 new | hit@1 low-variety |
|---|---|---|---|---|---|---|
| rule: most recent artists | 32.6% | 42.0% | 64.7% | 0.0% | 0.0% | 100.0% |
| rule: most frequent in prompt | 24.0% | 41.8% | 47.6% | 0.0% | 0.0% | 100.0% |
| base model, T=0.0 | 18.0% | 18.0% | 35.7% | 0.0% | 0.0% | 90.0% |
| base model, T=0.7 | 17.0% | 22.6% | 33.7% | 0.0% | 0.0% | 90.0% |
| base model, T=1.0 | 18.0% | 23.4% | 35.7% | 0.0% | 0.0% | 90.0% |
| **LoRA model, T=0.0** | **33.6%** | 33.6% | 66.7% | 0.0% | 0.0% | 90.0% |
| LoRA model, T=0.7 | 33.2% | 38.0% | 65.9% | 0.0% | 0.4% | 90.0% |
| LoRA model, T=1.0 | 33.0% | 36.6% | 65.1% | 0.4% | 0.8% | 92.5% |

At T=0 there is a single answer, so hit@5 equals hit@1 by construction. The "most recent artists" rule lists the
five most recently played distinct artists, which is why its hit@5 is high.

## What the results say
1. **The LoRA run worked.** Greedy hit@1 went from 18.0% (95% interval 14.9% to 21.6%) to 33.6% (29.6% to
   37.9%). The intervals do not overlap.
2. **It did not beat the simplest rule.** Guessing the previous artist scores 32.6% (28.6% to 36.8%). On the 500
   prompts both were right on 147, only the model on 21, and only the rule on 16. That difference is not
   meaningful, and on the full test set (below) the sign flips: the model is 0.6 points behind.
3. **The model mostly learned to copy.** Its top answer equals the previous artist 50.2% of the time, against
   19.8% for the base model. The base model usually names some artist from the prompt (89.6%) but rarely the most
   recent one. Fine-tuning taught the model the habit the rule already encodes.
4. **It cannot predict new artists.** On the 248 new-artist examples the tuned model was right 0 times with greedy
   decoding and 1 time at T=1.0 (hit@5: 0.0%, 0.4%, 0.8%). A tuned model that is right on none of these is no better
   than the rules, which cannot name a new artist by design. With 248 examples we also cannot tell a true rate of
   0% from one around 1%.
5. **Sampling barely moves hit@1.** 33.6%, 33.2%, 33.0% across the three settings is inside the noise. Sampling
   gave a few points of hit@5 (38.0% at T=0.7), still below the rule's 42.0%, and cost about 4.6 times the time
   (191 s greedy vs. 886 s at T=0.7 for 500 prompts, on an M3 Pro). Higher temperature moved the top answer off
   the prompt's artists (80.2% at T=0, 59.6% at T=1.0), but those guesses were almost never right.
6. **A defect the average hid.** On prompts with a single repeated artist the rule is always right, and the model
   was right on 36 of 40. All four misses were one unusual name (`eebrozgi`) copied back with a letter dropped
   (`ebrozgi`), probably from one listener. Exact copying of rare spellings is a weakness of a small model.

7. **The ceiling for copy-only systems.** In this subset 252 of 500 examples (50.4%) have the true artist in the
   prompt (1,723 of 3,320, or 51.9%, in the full test set). A system that can only name artists from the prompt
   cannot score above that. Within the 252 repeat examples, the tuned model gets 66.7% right on the first guess and
   the "previous artist" rule gets 64.7%.

## Full test set
Greedy decoding on all 3,320 test examples (`results/lora_full_test_greedy.json`), which tightens the 500-example
picture (1,723 repeat, 1,597 new, 212 low-variety):

| System | hit@1 all | hit@1 repeat | hit@1 new | hit@1 low-variety |
|---|---|---|---|---|
| rule: most recent artists | 35.4% (33.8% to 37.0%) | 68.1% | 0.0% | 96.2% |
| LoRA model, T=0.0 | 34.8% (33.2% to 36.5%) | 66.9% | 0.2% (3 of 1,597) | 92.5% |

- **The model is slightly behind the rule, not ahead.** Both right on 1,051 examples, only the model on 105, only the
  rule on 123. That difference is not meaningful, but it removes the small edge the 500-example subset suggested.
- **The behavior is the same.** The top answer equals the previous artist 50.3% of the time and comes from the prompt
  81.0% of the time; on new-artist examples, 67.8% of top answers come from the prompt and so cannot be right.
- **Kinds of mistake (3,320 examples):** correct 34.8%; new-artist example where it named a prompt artist 32.6%; new-artist
  example where it named another artist 15.4%; right artist in the prompt but a different prompt artist chosen 13.7%;
  right artist in the prompt but an outside artist named 3.2%; near-miss spelling 0.3%
  (`scripts/analyze_errors.py`).
- **Speed:** 1,250 seconds for 3,320 prompts (about 0.38 seconds each), while other jobs were also running.
- **Process note:** the run exited with a segmentation fault at shutdown, after the results file and table were
  written. Earlier runs exited cleanly, so this looks like an intermittent teardown problem, not a data problem.

## Checkpoints
Greedy decoding on the same 500 prompts, for three saved checkpoints of the same training run:

| Checkpoint | hit@1 all | hit@1 repeat | hit@1 new | hit@1 low-variety |
|---|---|---|---|---|
| Step 250 | 30.4% | 60.3% | 0.0% | 97.5% |
| Step 750 | 32.4% | 64.3% | 0.0% | 90.0% |
| Step 1,500 (final) | 33.6% | 66.7% | 0.0% | 90.0% |

Hit@1 rose slowly with training, while validation loss was flat after step 250 (see [training notes](training.md)).
Validation loss on 100 examples was a poor guide to the score that matters here. The gaps (about 1 to 3 points)
are inside the test-set noise, so they suggest a trend and do not prove one. The new-artist slice stays at 0.0%
at every checkpoint.

**Reproducing the checkpoint rows.** Only the final adapter is committed. The intermediate checkpoint files
(`adapters/qwen2.5-1.5b/0000250_adapters.safetensors` and so on) are gitignored, so they exist only on the machine
that trained them, and a fresh clone cannot re-run these two rows. They were scored from a scratch folder holding a
copy of one checkpoint renamed `adapters.safetensors` next to `adapter_config.json`, which is why
`results/lora_step250.json` and `results/lora_step750.json` record a temporary path under `adapter` in their config.
Retraining with `scripts/train.sh` saves the same checkpoints, but it was not tested whether a rerun reproduces
these exact weights.

## Reading these numbers carefully
- **Examples from one listener are correlated**, so the intervals above are optimistic. There are only 332 test
  listeners behind the 3,320 test examples.
- **One day of data, one run.** There is no repeat across training seeds, so differences of a point or two should
  not be read as real.
- **Every split comes from the same 24 hours.** Training, validation and test examples are split by listener, not by
  time, so none of the results here measure how quickly the system goes stale. The language model was never tested on
  a later day. For the co-listening statistics only, a one-day check found no sign of staleness
  ([embedding experiment](embedding-experiment.md#staleness-check-does-yesterdays-data-work-for-todays-listens-exploratory)).
- **The sampled rows in the main table were not seeded.** Greedy results are deterministic, but the T=0.7 and T=1.0
  rows were run before seeding existed and would shift slightly on a rerun. `src/evaluate.py` now takes `--seed`.
  One seeded rerun (T=0.7, seed 0, the same 500 examples) gave 33.0% hit@1 and 37.4% hit@5, against 33.2% and 38.0%
  unseeded (`results/lora_seeded_t0.7.json`, [technique fit](technique-fit.md)). That is one rerun, not a spread.
- **Names are matched as text.** A correct answer spelled differently, or a collaboration credit written in a
  different order, counts as a miss. Scores are a lower bound.
- **"New" means not in the prompt, not new to the listener.** An example is in the "new" slice when its target is not
  among the 20 listens shown to the model. About 10% of those targets (159 of 1,597) had been played earlier the same
  day, usually 20 to 50 listens before ([technique fit](technique-fit.md#is-new-really-new-to-the-listener)). So the
  "new" slice mixes discovery with recall of taste, and a lower bound applies because the dump covers only 24 hours.
- **New artists are hard by nature.** Naming one specific unseen artist out of tens of thousands from 20 listens is
  a very low-probability event. We did not look up a published figure for this task to compare against.
