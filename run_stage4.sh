#!/bin/bash
# Stage 4: speed check, fix the number of training steps, train the five models, then wait for GO4 (scoring).
set -euo pipefail
cd "$(dirname "$0")"
exec > >(tee -a logs/run_stage4.log) 2>&1
echo "=== $(date) stage 4 start"
PY="$HOME/miniforge3/envs/waymo/bin/python"
export PYTORCH_ENABLE_MPS_FALLBACK=1
# Same number of steps for every model, fixed before any real training: the five runs must fit in 24 hours at the
# slower of the two measured speeds (4.8 hours each, inside the 8-hour limit in prereg.md), rounded down to 1,000,
# at most 30,000 and at least 5,000.
if [ ! -f logs/steps.txt ]; then
  for m in regression diffusion_fix; do
    caffeinate -i "$PY" src/train.py --model "$m" --seed 99 --steps 200 --limit 12 --tag _speed 2>&1 | tee -a logs/speed_check.txt
  done
  SEC=$(grep -Eo 'step 200 loss [0-9.]+ [0-9]+s' logs/speed_check.txt | grep -Eo '[0-9]+s$' | tr -d s | sort -n | tail -1)
  STEPS=$(( 17280 * 200 / SEC / 1000 * 1000 ))
  [ "$STEPS" -gt 30000 ] && STEPS=30000
  [ "$STEPS" -lt 5000 ] && STEPS=5000
  echo "$STEPS" > logs/steps.txt
fi
STEPS=$(cat logs/steps.txt)
echo "training steps per model: $STEPS"
for spec in "regression 0" "diffusion 0" "diffusion_fix 0" "diffusion 1" "diffusion_fix 1"; do
  set -- $spec
  [ -f "runs/$1_s$2/model.pt" ] || caffeinate -i "$PY" src/train.py --model "$1" --seed "$2" --steps "$STEPS"
done
echo "=== $(date) training done. Waiting for the GO4 file."
while [ ! -f GO4 ]; do sleep 60; done
exec bash ./run_stage5.sh
