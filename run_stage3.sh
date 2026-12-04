#!/bin/bash
# Stage 3: fetch any file the download missed, build the training arrays, then wait for GO3 (training).
set -euo pipefail
cd "$(dirname "$0")"
exec > >(tee -a logs/run_stage3.log) 2>&1
echo "=== $(date) stage 3 start"
PY="$HOME/miniforge3/envs/waymo/bin/python"
GS="$HOME/miniforge3/envs/waymo/bin/gsutil"
BUCKET=gs://waymo_open_dataset_v_2_0_1
COMPONENTS="camera_image camera_calibration lidar lidar_calibration lidar_camera_projection lidar_pose lidar_box vehicle_pose"
for pass in 1 2 3; do
  missing=0
  for split in training validation; do
    for c in $COMPONENTS; do
      while read -r s; do [ -s "data/raw/$split/$c/$s" ] || echo "$BUCKET/$split/$c/$s"; done < "logs/segments_$split.txt" > logs/missing.txt
      n=$(wc -l < logs/missing.txt | tr -d ' ')
      if [ "$n" -gt 0 ]; then
        missing=$((missing + n))
        caffeinate -i xargs -P 6 -I{} "$GS" -q cp {} "data/raw/$split/$c/" < logs/missing.txt || true
      fi
    done
  done
  echo "pass $pass: $missing files were missing"
  [ "$missing" -eq 0 ] && break
done
caffeinate -i "$PY" src/prepare.py --workers 6
echo "prepared: $(ls data/processed/training | wc -l | tr -d ' ') training, $(ls data/processed/validation | wc -l | tr -d ' ') validation segments"
du -sh data/processed
echo "=== $(date) arrays done. Waiting for the GO3 file."
while [ ! -f GO3 ]; do sleep 60; done
exec bash ./run_stage4.sh
