#!/bin/bash
# One command to run everything on a Mac with Apple silicon:
#     bash ~/Downloads/reality-view-rebuild/run_mac.sh
# Safe to run again: every stage skips work that is already done. Logs go to logs/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs data/raw data/probe
exec > >(tee -a logs/run_mac.log) 2>&1
echo "=== $(date) start"

# 1. Reuse the Python environment from the Waymo motion project (PyTorch + Google Cloud CLI, already signed in)
PY="$HOME/miniforge3/envs/waymo/bin/python"
GS="$HOME/miniforge3/envs/waymo/bin/gsutil"
"$PY" -m pip install -q -r requirements.txt
"$PY" -m pip freeze > logs/pip_freeze.txt

# 2. Probe: list the bucket, download every needed table for one training segment, print what is inside
BUCKET=gs://waymo_open_dataset_v_2_0_1
COMPONENTS="camera_image camera_calibration lidar lidar_calibration lidar_camera_projection lidar_pose lidar_box vehicle_pose"
if [ ! -f logs/probe.txt ]; then
  for split in training validation; do
    for c in $COMPONENTS; do
      "$GS" ls -l "$BUCKET/$split/$c/" > "logs/ls_${split}_${c}.txt" || echo "LIST FAILED $split $c"
    done
  done
  SEG=$(grep parquet logs/ls_training_camera_image.txt | awk '{print $3}' | sort | sed -n 1p | xargs basename)
  echo "probe segment: $SEG"
  for c in $COMPONENTS; do
    mkdir -p "data/probe/$c"
    [ -f "data/probe/$c/$SEG" ] || "$GS" cp "$BUCKET/training/$c/$SEG" "data/probe/$c/$SEG"
  done
  caffeinate -i "$PY" src/probe.py > logs/probe.tmp 2>&1 && mv logs/probe.tmp logs/probe.txt
fi
echo "=== $(date) probe done. Waiting for the GO file before the full download and training."
while [ ! -f GO ]; do sleep 60; done
exec bash ./run_stage2.sh
