#!/bin/bash
# Train the FastestDet baseline on the SAME split as the CenterNet backbone comparison (validate on 8968356, train on the
# other videos), then write its distance report. Starts after scripts/run_backbone_comparison.sh has printed "all done"
# (two jobs would share the 4 GB GPU), or after 5 h at the latest.
# Usage: nohup bash scripts/run_fastestdet_val.sh > runs/fastestdet_val.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
VAL=8968356-hd_1920_1080_30fps
PY=.venv/Scripts/python.exe
NAME=fd_val_8968356

waited=0
until grep -aq "all done" runs/backbone_comparison.log 2>/dev/null || [ $waited -ge 18000 ]; do
  sleep 30; waited=$((waited + 30))
done
echo "$(date +%T) === training fastestdet -> runs/$NAME"
$PY -u -m detector.train --model fastestdet --val "$VAL" --epochs 60 --name "$NAME" > "runs/$NAME.log" 2>&1
echo "$(date +%T) === report $NAME"
$PY -m detector.evaluate --model fastestdet --weights "runs/$NAME/best.pt" --split train --video "$VAL" > "runs/${NAME}_report.log" 2>&1
echo "$(date +%T) all done"
