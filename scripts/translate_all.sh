#!/bin/bash
# Beam-search translation of all evaluation sets for every FINISHED from-scratch run.
# Skips pilot/debug runs and sets that are already translated. Safe to restart.
# Run it only when no training is running (it uses the GPU too).
# Usage (from the project root):  caffeinate -i bash scripts/translate_all.sh
set -e
for run in experiments/{lstm,transformer}_*_s*; do
  [ -f "$run/DONE" ] || { echo "skip $run (not finished)"; continue; }
  echo "== $run"
  python -m src.translate --run "$run"
done
echo "All translations done."
