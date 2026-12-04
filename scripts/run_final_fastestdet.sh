#!/bin/bash
# Final FastestDet: train on all train videos (no validation), then ONE evaluation on the test set (thr 0.425, scale 1.0).
# Usage: nohup bash scripts/run_final_fastestdet.sh > runs/final_fastestdet.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
echo "$(date +%T) === training fastestdet -> runs/fastestdet_final"
$PY -u -m detector.train --model fastestdet --val none --epochs 60 --name fastestdet_final > runs/fastestdet_final.log 2>&1
echo "$(date +%T) === test evaluation"
$PY -m detector.evaluate --model fastestdet --weights runs/fastestdet_final/last.pt --split test --thr 0.425 --scale 1.0 --tile 640 > runs/fastestdet_final_test.log 2>&1
echo "$(date +%T) all done"
