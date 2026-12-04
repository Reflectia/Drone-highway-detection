#!/bin/bash
# Re-evaluate all finished validation checkpoints with the current distance code (view auto-detected per video,
# time-varying top-down distance, configurable bins). No retraining: only the distance / geometry parts of the reports change.
# The previous report files are copied to runs/reports_before_view_2026-12-04/ first.
# Starts after scripts/run_fold_0_200m.sh printed "all done" (one GPU job at a time), or after 12 h.
# fds8_val_8457857 is skipped: the queue evaluates it itself after this code change.
# Usage: nohup bash scripts/rerun_reports.sh > runs/rerun_reports.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
waited=0
until grep -aq "all done" runs/fold_0_200m.log 2>/dev/null || [ $waited -ge 43200 ]; do
  sleep 30; waited=$((waited + 30))
done

BK=runs/reports_before_view_2026-12-04
mkdir -p "$BK"
for f in runs/*_val_*/report_train*.md runs/*_val_*/report_train*.json; do
  d="$BK/$(basename "$(dirname "$f")")"; mkdir -p "$d"; cp -n "$f" "$d/"
done

run_eval() {  # name model video
  local name=$1 model=$2 vid=$3
  [ -f "runs/$name/best.pt" ] || { echo "$(date +%T) skip $name: no best.pt"; return; }
  echo "$(date +%T) === $name scale default"
  $PY -m detector.evaluate --model "$model" --weights "runs/$name/best.pt" --split train --video "$vid" \
      > "runs/${name}_report.log" 2>&1
  echo "$(date +%T) === $name scale 1.5"
  $PY -m detector.evaluate --model "$model" --weights "runs/$name/best.pt" --split train --video "$vid" \
      --scale 1.5 --tile 640 --tag _s1.5 > "runs/${name}_report_s1.5.log" 2>&1
}

for spec in "cn050 centernet" "cn075 centernet" "cn100 centernet" "fd fastestdet" "fds8 fastestdet_s8"; do
  set -- $spec
  run_eval "${1}_val_8968356" "$2" 8968356-hd_1920_1080_30fps
  [ "$1" = "fds8" ] || run_eval "${1}_val_8457857" "$2" 8457857-hd_1920_1080_24fps
done
echo "$(date +%T) all done"
