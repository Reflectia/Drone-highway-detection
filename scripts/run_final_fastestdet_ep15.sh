#!/bin/bash
# Final FastestDet retrained for 15 epochs (all train videos, no validation), tested at scale 1.0 (thr 0.425) and scale 1.5 (thr 0.55).
# Thresholds = averages of the two validation folds (docs/notes.md 11.2). Usage: nohup bash scripts/run_final_fastestdet_ep15.sh > runs/final_fastestdet_ep15.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
N=fastestdet_final_ep15
echo "$(date +%T) === training fastestdet 15 epochs -> runs/$N"
$PY -u -m detector.train --model fastestdet --val none --epochs 15 --name $N > runs/$N.log 2>&1
echo "$(date +%T) === test scale 1.0, thr 0.425"
$PY -m detector.evaluate --model fastestdet --weights runs/$N/last.pt --split test --thr 0.425 --scale 1.0 --tile 640 > runs/${N}_test.log 2>&1
echo "$(date +%T) === test scale 1.5, thr 0.55"
$PY -m detector.evaluate --model fastestdet --weights runs/$N/last.pt --split test --thr 0.55 --scale 1.5 --tile 640 --tag _s1.5 > runs/${N}_test_s1.5.log 2>&1
echo "$(date +%T) all done"
