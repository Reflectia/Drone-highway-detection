#!/bin/bash
# Re-runs reports whose distance tables predate the latest camera.json / distance code. Usage: nohup bash scripts/rerun_stale_reports.sh > runs/rerun_stale.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
rep() {  # name model video scale tag
  echo "$(date +%T) === $1 scale $4"
  $PY -m detector.evaluate --model "$2" --weights "runs/$1/best.pt" --split train --video "$3" --scale "$4" --tile 640 ${5:+--tag "$5"} > "runs/${1}_report${5}.log" 2>&1
}
A=8457857-hd_1920_1080_24fps; B=8968356-hd_1920_1080_30fps
rep cn100_val_8457857 centernet $A 1.0 ""; rep cn100_val_8457857 centernet $A 1.5 _s1.5
rep fd_val_8457857 fastestdet $A 1.0 ""; rep fd_val_8457857 fastestdet $A 1.5 _s1.5
rep fd_val_8968356 fastestdet $B 1.0 ""; rep fd_val_8968356 fastestdet $B 1.5 _s1.5
rep cn100_val_8968356 centernet $B 1.5 _s1.5
rep fds8_val_8968356 fastestdet_s8 $B 1.0 ""; rep fds8_val_8968356 fastestdet_s8 $B 1.5 _s1.5
echo "$(date +%T) all done"
