#!/bin/bash
# Stage 2: download the segments named in prereg.md (resumes; skips files already present), then wait for GO2.
set -euo pipefail
cd "$(dirname "$0")"
exec > >(tee -a logs/run_stage2.log) 2>&1
echo "=== $(date) stage 2 start"
GS="$HOME/miniforge3/envs/waymo/bin/gsutil"
BUCKET=gs://waymo_open_dataset_v_2_0_1
COMPONENTS="camera_image camera_calibration lidar lidar_calibration lidar_camera_projection lidar_pose lidar_box vehicle_pose"
for spec in "training 200" "validation 50"; do
  set -- $spec
  grep parquet "logs/ls_$1_camera_image.txt" | awk '{print $3}' | xargs -n1 basename | sort | sed -n "1,$2p" > "logs/segments_$1.txt"
  for c in $COMPONENTS; do
    mkdir -p "data/raw/$1/$c"
    # six separate copies at a time (gsutil's own -m mode hung on this Mac)
    while read -r s; do [ -s "data/raw/$1/$c/$s" ] || echo "$BUCKET/$1/$c/$s"; done < "logs/segments_$1.txt" \
      | caffeinate -i xargs -P 6 -I{} "$GS" -q cp {} "data/raw/$1/$c/" || echo "retry needed: $1 $c"
    echo "$(date +%H:%M) $1 $c: $(ls data/raw/$1/$c | wc -l | tr -d ' ') files"
  done
done
du -sh data/raw | tee logs/download_size.txt
echo "=== $(date) download done. Waiting for the GO2 file."
while [ ! -f GO2 ]; do sleep 60; done
exec bash ./run_stage3.sh
