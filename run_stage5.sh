#!/bin/bash
# Stage 5: train and freeze the object reader, choose the fix's noise level on the dev segments, then run every
# test rollout once. Safe to run again: finished pieces are skipped.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
exec > >(tee -a logs/run_stage5.log) 2>&1
echo "=== $(date) stage 5 start"
PY="$HOME/miniforge3/envs/waymo/bin/python"
export PYTORCH_ENABLE_MPS_FALLBACK=1
[ -f runs/reader/meta.json ] || caffeinate -i "$PY" src/reader.py
[ -f results/dev_choice.json ] || caffeinate -i "$PY" src/evaluate.py --split dev
caffeinate -i "$PY" src/evaluate.py --split test
echo "=== $(date) rollouts done. Waiting for the GO5 file."
while [ ! -f GO5 ]; do sleep 60; done
exec bash ./run_stage6.sh
