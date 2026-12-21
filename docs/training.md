# Training notes

LoRA fine-tuning of Qwen2.5-1.5B-Instruct with `mlx_lm.lora` on an Apple M3 Pro (36 GB). The exact command
is `scripts/train.sh`; the reasons for the settings are in [ADR 0002](adr/0002-lora-on-qwen-with-mlx.md).
The full log is `logs/train_qwen2.5-1.5b.log`.

## Settings
| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Method | LoRA, rank 8, 16 layers (library defaults) |
| Trainable parameters | 5.276 M of 1,543.714 M (0.342%) |
| Data | 6,930 training examples; 306 validation examples ([data card](data.md)) |
| Batch size, steps | 4, 1,500 (6,000 examples seen, about 0.87 epochs) |
| Learning rate | 1e-4 |
| Loss | Answer tokens only (`--mask-prompt`); the median answer is 3 tokens |
| Maximum sequence length | 768 |
| Checkpoints and validation | Every 250 steps, on 25 batches (100 of the 306 validation examples) |

## What happened
The run started around 19:06 and finished around 20:05 on 2026-12-20, about 59 minutes for 1,500 steps
(roughly 2.4 seconds per step, including seven validation passes of about 25 to 29 seconds each).

| Step | Validation loss |
|---|---|
| 1 (before training) | 6.633 |
| 250 | 1.524 |
| 500 | 1.693 |
| 750 | 1.504 |
| 1,000 | 1.566 |
| 1,250 | 1.664 |
| 1,500 | 1.537 |

| Steps | Mean reported training loss |
|---|---|
| 1 to 250 | 1.89 |
| 251 to 500 | 1.82 |
| 501 to 750 | 1.71 |
| 751 to 1,000 | 1.71 |
| 1,001 to 1,250 | 1.66 |
| 1,251 to 1,500 | 1.66 |

Training loss is reported every 25 steps (60 reports); the means above are averages of those reports.

## Reading the curves
- Most of the improvement came in the first 250 steps. Validation loss fell from 6.633 to 1.524 there, which
  fits the model learning the answer format (a bare artist name) and the copy-from-history habit.
- After step 250, validation loss moved between 1.50 and 1.69 without a trend, while training loss kept
  drifting down slowly. The validation score uses only 100 examples, so differences of about 0.1 are
  probably noise. This was not tested.
- The adapter used for evaluation and the API is the **final** checkpoint (step 1,500). The lowest validation
  loss was at step 750 (1.504); it differs from the final 1.537 by less than the noise above. A later greedy
  comparison on 500 test examples ([evaluation](evaluation.md#checkpoints)) found hit@1 of 30.4% at step 250,
  32.4% at step 750 and 33.6% at step 1,500, so validation loss was a poor guide to downstream accuracy here.
  Those gaps are within the test-set noise. Only the final adapter is committed.

## Known issues
- 13 training batches triggered a warning that some sequences exceed 768 tokens (the longest was 1,199).
  Those examples are cut off, and the cut removes the answer at the end, so they teach nothing. The share
  is small (the 99th percentile of training prompts is 605 tokens), but it was not counted exactly.
- Not tried: more epochs, a higher LoRA rank, a different learning rate. Hit@1 rose slowly across checkpoints
  (30.4%, 32.4%, 33.6%), so more steps might help a little; the gaps are within noise and this is untested.
