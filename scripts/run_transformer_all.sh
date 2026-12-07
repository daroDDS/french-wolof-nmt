#!/bin/bash
# Transformer runs: learning curves (clean 25/50/100) + data-quality runs (raw_100, raw_matched),
# 3 seeds each = 15 runs. Seed 13 first, so a complete first set of results arrives early.
# Safe to restart: finished runs (DONE file) are skipped, interrupted runs resume.
# Usage (from the project root):  caffeinate -i bash scripts/run_transformer_all.sh
set -e
for seed in 13 21 42; do
  for data in clean_100 clean_50 clean_25 raw_100 raw_matched; do
    python -m src.train --config configs/transformer.yaml \
      --run-name "transformer_${data//_/}_s${seed}" \
      --train "data/final/train_${data}.jsonl" \
      --seed "$seed" --resume
  done
done
echo "All Transformer runs finished."
