#!/bin/bash
# Compare CenterNet backbones (80K / 138K / 197K params) on the 200-400 m validation video 8968356:
# train on the other 3 videos, validate on 8968356, then write the full distance report for each.
# Waits while a FastestDet training job is running, so two jobs do not share the 4 GB GPU.
# Usage: nohup bash scripts/run_backbone_comparison.sh > runs/backbone_comparison.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
VAL=8968356-hd_1920_1080_30fps
PY=.venv/Scripts/python.exe

while powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'detector.train --model fastestdet' }) { exit 0 } else { exit 1 }"; do
  echo "$(date +%T) waiting for the FastestDet job to finish"; sleep 30
done

for spec in "mobilenetv3_small_050 cn050" "mobilenetv3_small_075 cn075" "mobilenetv3_small_100 cn100"; do
  set -- $spec
  name="$2_val_8968356"
  echo "$(date +%T) === training $1 -> runs/$name"
  $PY -u -m detector.train --model centernet --backbone "$1" --val "$VAL" --epochs 60 --name "$name" > "runs/$name.log" 2>&1
  echo "$(date +%T) === report $name"
  $PY -m detector.evaluate --model centernet --weights "runs/$name/best.pt" --split train --video "$VAL" > "runs/${name}_report.log" 2>&1
done
echo "$(date +%T) all done"
