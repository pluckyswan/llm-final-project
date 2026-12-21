#!/usr/bin/env bash
# LoRA fine-tuning with MLX. Reproduces the exact settings recorded in docs/adr/0002.
#
# Usage:
#   scripts/train.sh                                   # Qwen2.5-1.5B-Instruct, 1500 iterations
#   MODEL=Qwen/Qwen2.5-0.5B-Instruct NAME=qwen2.5-0.5b scripts/train.sh
#
# Needs data/train.jsonl and data/valid.jsonl from src/prep_data.py.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
NAME="${NAME:-qwen2.5-1.5b}"
ITERS="${ITERS:-1500}"

mkdir -p logs adapters
uv run mlx_lm.lora \
  --model "$MODEL" --train --data data \
  --iters "$ITERS" --batch-size 4 --learning-rate 1e-4 \
  --mask-prompt --max-seq-length 768 \
  --steps-per-report 25 --steps-per-eval 250 --val-batches 25 --save-every 250 \
  --adapter-path "adapters/$NAME" 2>&1 | tee "logs/train_$NAME.log"
