#!/bin/bash
# Runs after scripts/run_fastestdet_val.sh has printed "all done" (CenterNet runs and FastestDet baseline are finished):
#   1. re-evaluate the finished checkpoints at inference scale 1.5 (tile 640) - `scale` only affects inference, so this
#      replaces a second, identical FastestDet training run; CenterNet checkpoints are included for a fair comparison
#   2. train FastestDet with the stride-8 grid (config model `fastestdet_s8`) on the same split, then evaluate it
# Reports: runs/<name>/report_train.* (scale 1.0) and report_train_s1.5.* (scale 1.5).
# Usage: nohup bash scripts/run_fastestdet_extra.sh > runs/fastestdet_extra.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
VAL=8968356-hd_1920_1080_30fps
PY=.venv/Scripts/python.exe

waited=0
until grep -aq "all done" runs/fastestdet_val.log 2>/dev/null || [ $waited -ge 36000 ]; do
  sleep 30; waited=$((waited + 30))
done

eval_run() {  # name model scale tag
  [ -f "runs/$1/best.pt" ] || { echo "$(date +%T) skip $1: no best.pt"; return; }
  echo "$(date +%T) === evaluate $1 at scale $3"
  $PY -m detector.evaluate --model "$2" --weights "runs/$1/best.pt" --split train --video "$VAL" --scale "$3" --tile 640 --tag "$4" \
      > "runs/${1}_report${4}.log" 2>&1
}

eval_run fd_val_8968356 fastestdet 1.5 _s1.5
for n in cn050 cn075 cn100; do eval_run ${n}_val_8968356 centernet 1.5 _s1.5; done

NAME=fds8_val_8968356
echo "$(date +%T) === training fastestdet_s8 -> runs/$NAME"
$PY -u -m detector.train --model fastestdet_s8 --val "$VAL" --epochs 60 --name "$NAME" > "runs/$NAME.log" 2>&1
eval_run $NAME fastestdet_s8 1.0 ""
eval_run $NAME fastestdet_s8 1.5 _s1.5
echo "$(date +%T) all done"
