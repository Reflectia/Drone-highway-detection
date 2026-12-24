# Task, constraints, metrics (sections 1-3)

> Section numbers are project-wide (see [README.md](README.md) for the map); references like "section 11.2" may point to another file.

## 1. Task
- Detect vehicles in video from a drone camera. Pipeline: label data -> train -> measure metrics.
- **One class: `vehicle`** (COCO car, truck, bus, motorcycle are merged into it).
- Frames are extracted from videos at **6 fps**.

## 2. Hard constraints
- **The final detector must have fewer than 500,000 parameters** (counted with `sum(p.numel() for p in model.parameters())`).
  `detector/train.py` asserts this. Current model: **80,461** (was 277,061 until the unused stride-32 backbone
  stages, 196,600 params, were really removed on 2026-12-03). Only 16% of the budget is used; wider options in section 7.
- Hardware: Windows 10, GTX 1650 Max-Q **4 GB**, Python 3.11 venv in `.venv`.
- Planned time budget: ~8 hours of work in total. Rough order: labels/test
  correction -> FastestDet baseline -> main model -> threshold/augmentation tuning -> final training and one test run.

## 3. Metrics (in this priority order)
1. **mAP@0.5** (single class, so it equals AP50)
2. **Detection rate** = TP / (TP + FN)
3. **Precision** = TP / (TP + FP)
4. **False alarms per minute** = FP * 60 * fps / N_frames  (the plain FP*60/N_frames is only right at 1 fps)
5. **Time to first detection, s** (per GT track; tracks come from greedy nearest-centre matching of GT boxes between frames)

All of them are reported overall and per range:
- **Distance split: 0-200 m and 200-400 m** (a >400 m row is also shown for completeness).
- Box-size split (no FOV needed): >=28 px, 14-28 px, <14 px at a 1920 px long image side.
- Code: `detector/report.py`, run with `python -m detector.evaluate`.
