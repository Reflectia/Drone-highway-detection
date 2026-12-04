#!/bin/bash
# 0-200 m fold: validate on 8457857, train on 3405804 + 5382494 + the 29 completed frames of 8968356.
# All five models: CenterNet 80K / 138K / 197K backbones, FastestDet (stride 16) and FastestDet stride 8.
# Each run is followed by its report at inference scale 1.0 (report_train.*) and 1.5 (report_train_s1.5.*).
# Starts after scripts/run_fastestdet_extra.sh printed "all done" (one job at a time on the 4 GB GPU), or after 12 h.
# Usage: nohup bash scripts/run_fold_0_200m.sh > runs/fold_0_200m.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
VAL=8457857-hd_1920_1080_24fps
PY=.venv/Scripts/python.exe

waited=0
until grep -aq "all done" runs/fastestdet_extra.log 2>/dev/null || [ $waited -ge 43200 ]; do
  sleep 30; waited=$((waited + 30))
done

run_one() {  # name model [extra train args...]
  local name=$1 model=$2; shift 2
  echo "$(date +%T) === training $model -> runs/$name"
  $PY -u -m detector.train --model "$model" "$@" --val "$VAL" --epochs 60 --name "$name" > "runs/$name.log" 2>&1
  for sc in 1.0 1.5; do
    tag=""; [ "$sc" = "1.5" ] && tag="_s1.5"
    echo "$(date +%T) === report $name at scale $sc"
    $PY -m detector.evaluate --model "$model" --weights "runs/$name/best.pt" --split train --video "$VAL" \
        --scale "$sc" --tile 640 ${tag:+--tag "$tag"} > "runs/${name}_report${tag}.log" 2>&1
  done
}

run_one cn050_val_8457857 centernet --backbone mobilenetv3_small_050
run_one cn075_val_8457857 centernet --backbone mobilenetv3_small_075
run_one cn100_val_8457857 centernet --backbone mobilenetv3_small_100
run_one fd_val_8457857    fastestdet
run_one fds8_val_8457857  fastestdet_s8
echo "$(date +%T) all done"
