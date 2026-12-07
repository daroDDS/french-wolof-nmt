#!/bin/bash
# LSTM learning curves: 3 seeds x 3 data sizes (clean data).
# Safe to restart: finished runs (DONE file) are skipped, interrupted runs resume.
# Usage (from the project root):  caffeinate -i bash scripts/run_lstm_all.sh
set -e
for seed in 13 21 42; do
  for frac in 100 50 25; do
    python -m src.train --config configs/lstm.yaml \
      --run-name "lstm_clean${frac}_s${seed}" \
      --train "data/final/train_clean_${frac}.jsonl" \
      --seed "$seed" --resume
  done
done
echo "All LSTM runs finished."
