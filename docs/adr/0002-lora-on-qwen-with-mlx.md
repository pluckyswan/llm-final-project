# ADR 0002: Fine-tune Qwen2.5-1.5B-Instruct with LoRA on MLX

- **Status:** Accepted. A comparison with a second model is open (see Consequences).
- **Date:** 2026-12-20
- **Provenance:** Default proposed by Claude (decision D4); accepted by Bella ("go"). Bella asked whether to
  "experiment with another model too"; that question is still open.

## Context

Training runs on a laptop (Apple M3 Pro, 36 GB). Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct are already
in the local Hugging Face cache, and the 1.5B model was used in an earlier assignment. `mlx-lm` provides LoRA
training (`mlx_lm.lora`) and generation. A speed test on made-up examples of realistic length ran 30 training
steps at batch size 4 in about 1.5 minutes of wall time including model loading and two validation passes.

## Decision

Fine-tune **Qwen2.5-1.5B-Instruct** with LoRA through `mlx-lm`:

- rank 8, 16 layers (library defaults), learning rate 1e-4, batch size 4, 1,500 iterations
  (about 0.87 epochs of the 6,930 training examples), maximum sequence length 768;
- the prompt is masked (`--mask-prompt`), so the loss covers only the answer.

Learning rate, iteration count and sequence length are Claude's choices. The sequence length follows the
measured token lengths (median 313, 99th percentile 605); 512 would have cut off some answers.

## Options considered

| Option | For | Against |
|---|---|---|
| **Qwen2.5-1.5B + LoRA** (chosen) | Cached, known to run on this machine, enough capacity to try | About 50 minutes per run (estimate) |
| Qwen2.5-0.5B + LoRA | Faster; same family, so a clean size comparison | Likely weaker |
| Larger or other families (for example Llama 3.2 3B) | Possibly stronger | Not cached or tested here; changes two things at once if compared with Qwen |
| No training (prompt only) | No training time | Misses the point of the project. It is still measured as a baseline. |

## Consequences

- The evaluation includes the untuned base model, so the benefit of LoRA is measured, not assumed.
- Adapters are saved under `adapters/`; only the final adapter files are committed.
- Open: whether to also train the 0.5B model to compare sizes. The decision waits on measured generation speed.

## Bella's reasoning

_To be added by Bella._
