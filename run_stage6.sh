#!/bin/bash
# Stage 6: score the saved rollouts (results.json, samples, two demo clips).
set -euo pipefail
cd "$(dirname "$0")"
exec > >(tee -a logs/run_stage6.log) 2>&1
echo "=== $(date) stage 6 start"
PY="$HOME/miniforge3/envs/waymo/bin/python"
export PYTORCH_ENABLE_MPS_FALLBACK=1
caffeinate -i "$PY" src/analyze.py
echo "=== $(date) analysis done"
