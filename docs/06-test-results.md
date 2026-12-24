# Distance bins, test results and box-size checks (sections 12-16)

> Section numbers are project-wide (see [README.md](README.md) for the map); references like "section 11.2" may point to another file.

> **Sections 13-16 (test) were computed before the box-size decode fix** (boxes about x1.25 too large at tile 640; thresholds 0.425 / 0.55 tuned with that
> decode) and have not been re-run. Section 12 (validation distance bins) was re-run on 2026-12-24 with the fixed decode: the FastestDet rows changed,
> CenterNet rows did not. Old table: `runs/old_decode_backup/distance_tables_summary.md`.

## 12. Distance-bin tables, all runs
All 20 `report_train*.json` files are newer than the last change of `configs/camera.json` (15:51) and of `detector/distance.py` /
`detector/report.py` (15:04); the nine older reports were re-run with `python -m detector.evaluate` (helper script `rerun_stale_reports.sh` deleted later, log `runs/rerun_stale.log`).
Overall metrics and size bins did not depend on the distance code and are unchanged. Below: FOV 74 deg (assumed default), per distance
bin, at thr 0.3; the reports also hold FOV 60 / 90 deg. Bins are distance estimates, so they are **not** the same as the folds' names:
the 0-200 m video also contains 463 GT vehicles estimated at 200-400 m, and the 200-400 m video's vehicles fall mostly in 200-400 m
and >400 m (no GT in 0-200 m). Empty bins omitted. Saved: `runs/distance_tables_summary.md`.

| run | scale | FOV | bin | GT | AP50 | detection rate | precision | false alarms/min |
|---|---|---|---|---|---|---|---|---|
| cn050_val_8457857 | 1.0 | 74 | 0-200m | 2128 | 0.107 | 0.234 | 0.276 | 4592 |
| cn050_val_8457857 | 1.0 | 74 | 200-400m | 463 | 0.184 | 0.294 | 0.408 | 695 |
| cn050_val_8457857 | 1.5 | 74 | 0-200m | 2128 | 0.092 | 0.174 | 0.198 | 5305 |
| cn050_val_8457857 | 1.5 | 74 | 200-400m | 463 | 0.181 | 0.276 | 0.358 | 812 |
| cn075_val_8457857 | 1.0 | 74 | 0-200m | 2128 | 0.313 | 0.350 | 0.510 | 2520 |
| cn075_val_8457857 | 1.0 | 74 | 200-400m | 463 | 0.423 | 0.305 | 0.797 | 127 |
| cn075_val_8457857 | 1.5 | 74 | 0-200m | 2128 | 0.264 | 0.313 | 0.495 | 2404 |
| cn075_val_8457857 | 1.5 | 74 | 200-400m | 463 | 0.434 | 0.324 | 0.802 | 131 |
| cn100_val_8457857 | 1.0 | 74 | 0-200m | 2128 | 0.294 | 0.380 | 0.501 | 2845 |
| cn100_val_8457857 | 1.0 | 74 | 200-400m | 463 | 0.261 | 0.328 | 0.481 | 579 |
| cn100_val_8457857 | 1.5 | 74 | 0-200m | 2128 | 0.208 | 0.239 | 0.463 | 2082 |
| cn100_val_8457857 | 1.5 | 74 | 200-400m | 463 | 0.293 | 0.274 | 0.620 | 275 |
| fd_val_8457857 | 1.0 | 74 | 0-200m | 2128 | 0.640 | 0.691 | 0.396 | 7927 |
| fd_val_8457857 | 1.0 | 74 | 200-400m | 463 | 0.611 | 0.674 | 0.493 | 1133 |
| fd_val_8457857 | 1.5 | 74 | 0-200m | 2128 | 0.592 | 0.710 | 0.297 | 12600 |
| fd_val_8457857 | 1.5 | 74 | 200-400m | 463 | 0.625 | 0.687 | 0.395 | 1722 |
| fds8_val_8457857 | 1.0 | 74 | 0-200m | 2128 | 0.686 | 0.802 | 0.284 | 15155 |
| fds8_val_8457857 | 1.0 | 74 | 200-400m | 463 | 0.666 | 0.784 | 0.367 | 2206 |
| fds8_val_8457857 | 1.5 | 74 | 0-200m | 2128 | 0.590 | 0.775 | 0.222 | 20435 |
| fds8_val_8457857 | 1.5 | 74 | 200-400m | 463 | 0.665 | 0.784 | 0.296 | 3049 |
| cn050_val_8968356 | 1.0 | 74 | 200-400m | 839 | 0.121 | 0.077 | 0.524 | 732 |
| cn050_val_8968356 | 1.0 | 74 | >400m | 322 | 0.033 | 0.050 | 0.219 | 708 |
| cn050_val_8968356 | 1.5 | 74 | 200-400m | 839 | 0.198 | 0.164 | 0.568 | 1303 |
| cn050_val_8968356 | 1.5 | 74 | >400m | 322 | 0.322 | 0.292 | 0.627 | 695 |
| cn075_val_8968356 | 1.0 | 74 | 200-400m | 839 | 0.118 | 0.080 | 0.419 | 1154 |
| cn075_val_8968356 | 1.0 | 74 | >400m | 322 | 0.007 | 0.009 | 0.054 | 658 |
| cn075_val_8968356 | 1.5 | 74 | 200-400m | 839 | 0.274 | 0.225 | 0.663 | 1192 |
| cn075_val_8968356 | 1.5 | 74 | >400m | 322 | 0.125 | 0.186 | 0.323 | 1564 |
| cn100_val_8968356 | 1.0 | 74 | 200-400m | 839 | 0.084 | 0.082 | 0.356 | 1552 |
| cn100_val_8968356 | 1.0 | 74 | >400m | 322 | 0.010 | 0.009 | 0.059 | 596 |
| cn100_val_8968356 | 1.5 | 74 | 200-400m | 839 | 0.155 | 0.223 | 0.387 | 3674 |
| cn100_val_8968356 | 1.5 | 74 | >400m | 322 | 0.165 | 0.255 | 0.414 | 1440 |
| fd_val_8968356 | 1.0 | 74 | 200-400m | 839 | 0.256 | 0.263 | 0.529 | 2446 |
| fd_val_8968356 | 1.0 | 74 | >400m | 322 | 0.053 | 0.102 | 0.306 | 931 |
| fd_val_8968356 | 1.5 | 74 | 200-400m | 839 | 0.626 | 0.684 | 0.597 | 4817 |
| fd_val_8968356 | 1.5 | 74 | >400m | 322 | 0.311 | 0.447 | 0.389 | 2806 |
| fds8_val_8968356 | 1.0 | 74 | 200-400m | 839 | 0.246 | 0.437 | 0.169 | 22419 |
| fds8_val_8968356 | 1.0 | 74 | >400m | 322 | 0.015 | 0.112 | 0.047 | 9062 |
| fds8_val_8968356 | 1.5 | 74 | 200-400m | 839 | 0.553 | 0.758 | 0.139 | 48972 |
| fds8_val_8968356 | 1.5 | 74 | >400m | 322 | 0.208 | 0.525 | 0.073 | 26615 |

## 13. Final model: test-set result (FastestDet, stride 16, 234,058 params)
Trained on all train videos with no validation (`--val none`, 60 epochs; weights `runs/fastestdet_final/last.pt`, there is no best.pt
without validation; 3405804 with incomplete labels and the 29 completed frames of 8968356 included), then evaluated **once** on the test
set (`data/labels_cvat/test`, manually corrected; 242 frames = 2836001 + 13722963) with **thr 0.425, scale 1.0, tile 640**.
Script `scripts/run_final_fastestdet.sh`; full report `runs/fastestdet_final/report_test.md/.json`. Do not retune thresholds on test.

| all test frames | GT | AP50 | detection rate | precision | false alarms/min | tracks detected | TTFD median, s |
|---|---|---|---|---|---|---|---|
| overall | 2097 | **0.194** | 0.431 | 0.157 | 7216 | 0.54 | 0.00 |

By size (no FOV needed):

| size bin | GT | AP50 | detection rate | precision | false alarms/min | tracks detected |
|---|---|---|---|---|---|---|
| >=28 px (~0-200 m) | 901 | 0.363 | 0.750 | 0.164 | 5128 | 0.80 |
| 14-28 px (~200-400 m) | 623 | 0.178 | 0.363 | 0.143 | 2011 | 0.83 |
| <14 px (~>400 m) | 573 | 0.000 | 0.002 | 0.019 | 77 | 0.20 |

By estimated distance (FOV 74 deg, assumed default; the report also has 60 and 90 deg):

| range | GT | AP50 | detection rate | precision | false alarms/min | tracks detected | TTFD median, s |
|---|---|---|---|---|---|---|---|
| 0-200 m | 714 | 0.406 | 0.868 | 0.128 | 6306 | 1.00 | 0.00 |
| 200-400 m | 775 | 0.220 | 0.342 | 0.441 | 500 | 0.52 | 0.33 |
| >400 m | 608 | 0.004 | 0.030 | 0.061 | 411 | 0.25 | 3.58 |

Reading the result:
- Test AP50 0.194 is far below the validation AP50 of 0.60 (0-200 m fold). The test scenes differ, and 573 of 2097 GT vehicles are
  < 14 px: practically undetected (AP50 0.000).
- Near vehicles (>= 28 px, 0-200 m) are found well (detection rate 0.75-0.87, all tracks detected, TTFD 0 s) but precision is very low
  (0.13-0.16): thousands of false alarms/min. Precision is best at 200-400 m (0.44) with detection rate 0.34.
- Thr 0.425 was chosen on validation videos; on the test videos it gives many false positives. Causes not checked yet (unlabelled
  or ambiguous vehicles counted as FP, scene difference, threshold too low here). Inspect the false positives before changing anything.
- Other models (CenterNet, stride 8) were not run on test; scale 1.5 would help at far distances (section 11.2).

### 13.1 Retrained final FastestDet, 15 epochs; test at scale 1.0 and 1.5
Reason: validation AP50 of FastestDet peaked at epoch 5 on the 0-200 m fold and declined afterwards (epoch 60: 0.54 vs 0.60), so the
60-epoch final may be over-trained. Same data and settings, `--val none --epochs 15`, run `runs/fastestdet_final_ep15/last.pt`
(script `scripts/run_final_fastestdet_ep15.sh`, reports `report_test.*` and `report_test_s1.5.*` in that folder). Thresholds = averages
of the two validation folds (11.2): 0.425 at scale 1.0, 0.55 at scale 1.5. **This is the second look at the test set** (the epoch count was
chosen from validation curves, but the test was opened twice, so treat these numbers as slightly selected).

| model / setting | AP50 | detection rate | precision | false alarms/min | tracks detected | TTFD median, s |
|---|---|---|---|---|---|---|
| 60 epochs, scale 1.0, thr 0.425 (section 13) | 0.194 | 0.431 | 0.157 | 7216 | 0.54 | 0.00 |
| **15 epochs, scale 1.0, thr 0.425** | **0.231** | 0.397 | 0.126 | 8576 | 0.52 | 0.00 |
| 15 epochs, scale 1.5, thr 0.55 | 0.132 | 0.439 | 0.128 | 9324 | 0.57 | 0.00 |

By estimated distance (FOV 74 deg, assumed default), AP50 / detection rate / precision:

| range (GT) | 60 ep, 1.0 | 15 ep, 1.0 | 15 ep, 1.5 |
|---|---|---|---|
| 0-200 m (714) | 0.406 / 0.868 / 0.128 | **0.560** / 0.861 / 0.107 | 0.218 / 0.828 / 0.093 |
| 200-400 m (775) | **0.220** / 0.342 / 0.441 | 0.150 / 0.276 / 0.363 | **0.285** / 0.381 / 0.523 |
| >400 m (608) | 0.004 / 0.030 / 0.061 | 0.001 / 0.007 / 0.015 | 0.013 / 0.058 / 0.126 |

By size (>=28 / 14-28 / <14 px), AP50: 60 ep 0.363 / 0.178 / 0.000; 15 ep scale 1.0: 0.474 / 0.091 / 0.000; 15 ep scale 1.5: 0.224 / 0.121 / 0.003.

- 15 epochs improves overall AP50 on test (0.194 -> 0.231), driven by near vehicles (0-200 m AP50 0.41 -> 0.56), but is worse at 200-400 m
  (0.22 -> 0.15) and detection rate / precision / false alarms are slightly worse. The difference is small and the test set has two videos,
  so it is not clear evidence that 15 epochs is better.
- Scale 1.5 behaves as on validation: better at far range (200-400 m AP50 0.285, precision 0.52, >400 m 0.013) and worse near (0-200 m 0.218),
  so overall AP50 is lower (0.132). Per decision, the main result stays at scale 1.0; scale 1.5 is the option for long range.
- Precision stays low (about 0.13) and false alarms are in the thousands/min at every setting; the <14 px vehicles are still not detected.
  The next useful step is to look at the false positives (unlabelled vehicles? duplicates?) rather than more epoch/threshold tuning.

### 13.2 Test result by video (final FastestDet, 15 epochs, scale 1.0, thr 0.425)
Same weights (`runs/fastestdet_final_ep15/last.pt`), tile 640, FOV 74 deg; each video evaluated separately with
`python -m detector.evaluate --model fastestdet --weights runs/fastestdet_final_ep15/last.pt --split test --video <id> --thr 0.425 --scale 1.0 --tile 640 --tag _v<short id>`
(reports `runs/fastestdet_final_ep15/report_test_v13722963.*` and `report_test_v2836001.*`). No new tuning; this only splits the
13.1 test run (the GT counts add up: 490 + 1607 = 2097). Per-video AP50 cannot be averaged into the overall AP50 (0.231), because
AP is computed over each video's own detections.

| test video | frames | GT | AP50 | detection rate | precision | false alarms/min | tracks detected | TTFD median, s |
|---|---|---|---|---|---|---|---|---|
| 13722963 (portrait 1080x1920; top-down by eye, script: oblique) | 184 | 490 | **0.670** | 0.982 | 0.088 | 9759 | 1.00 (13 tracks) | 0.00 |
| 2836001 (1280x720, oblique) | 58 | 1607 | **0.132** | 0.219 | 0.312 | 4823 | 0.44 (81 tracks) | 0.50 |
| both (13.1) | 242 | 2097 | 0.231 | 0.397 | 0.126 | 8576 | 0.52 | 0.00 |

By size (no FOV needed), AP50 / detection rate / precision / false alarms per min:

| video | >=28 px (GT) | 14-28 px (GT) | <14 px (GT) |
|---|---|---|---|
| 13722963 | 490: 0.676 / 0.982 / 0.116 / 7157 | 0 | 0 |
| 2836001 | 411: 0.265 / 0.428 / 0.284 / 2750 | 623: 0.239 / 0.283 / 0.345 / 2073 | 573: 0.000 / 0.000 / n/a / 0 |

By estimated distance, FOV 74 deg (the distance model is calibrated on each video's own GT boxes):

| video | range | GT | AP50 | detection rate | precision | false alarms/min | tracks detected | TTFD median, s |
|---|---|---|---|---|---|---|---|---|
| 13722963 | 0-200 m | 490 | 0.670 | 0.982 | 0.088 | 9759 | 1.00 | 0.00 |
| 2836001 | 0-200 m | 224 | 0.447 | 0.598 | 0.504 | 819 | 1.00 | 0.00 |
| 2836001 | 200-400 m | 775 | 0.150 | 0.276 | 0.363 | 2334 | 0.48 | 0.67 |
| 2836001 | >400 m | 608 | 0.001 | 0.007 | 0.015 | 1670 | 0.23 | 5.00 |

Reading it:
- **13722963 (near, large vehicles only) is found almost completely** (detection rate 0.98, every track detected at the first frame,
  AP50 0.67), but its precision is 0.09 and it causes 9,759 false alarms/min, the main source of the low overall precision.
  Its labels are the video where the v3 labeler drew 17% false boxes before correction (section 6.3), so unlabelled or merged
  vehicles may be counted as false positives here; not checked.
- **2836001 (dense, far, 573 of 1607 GT < 14 px) is the hard video**: detection rate 0.22, AP50 0.13, only 44% of tracks
  detected, with the first detection after 0.5 s (median); the <14 px vehicles are not found at all. Its precision (0.31) is
  better than the other video's.
- The overall AP50 of 0.231 is therefore an average of a near scene that works (0.67) and a far dense scene that does not (0.13).

## 14. Test results summary: final FastestDet, 60 vs 15 epochs (scale 1.0)
Test set: 242 frames (2836001 + 13722963), 2097 manually corrected GT vehicles, thr 0.425, tile 640, FOV 74 deg (assumed). Details and the
scale-1.5 run: sections 13 and 13.1. Reports: `runs/fastestdet_final/report_test.*` (60 epochs), `runs/fastestdet_final_ep15/report_test.*` (15 epochs).

### Test results
| model | epochs | scale | thr | AP50 | detection rate | precision | false alarms/min | tracks detected | TTFD median, s |
|---|---|---|---|---|---|---|---|---|---|
| FastestDet | 60 | 1.0 | 0.425 | 0.194 | 0.431 | 0.157 | 7216 | 0.54 | 0.00 |
| FastestDet | 15 | 1.0 | 0.425 | **0.231** | 0.397 | 0.126 | 8576 | 0.52 | 0.00 |

### AP50 by estimated distance
| distance range | GT vehicles | AP50, 60 epochs | AP50, 15 epochs |
|---|---|---|---|
| 0-200 m | 714 | 0.406 | **0.560** |
| 200-400 m | 775 | **0.220** | 0.150 |
| > 400 m | 608 | 0.004 | 0.001 |
| all | 2097 | 0.194 | **0.231** |

The distance bins are estimates (assumed FOV 74 deg, 4.5 m reference car); the reports also contain FOV 60 and 90 deg. Note that 15 epochs
was chosen from validation curves and the test set was looked at twice (see 13.1); the difference between the two models is small.

## 15. Test results re-scored at a looser matching IoU (0.3 instead of 0.5)
Why: on the oblique test video 2836001 many predictions overlap a labelled vehicle but fall just under IoU 0.5 (counted as a false positive
AND a missed vehicle). Measured on every 3rd frame: 274 false positives, 220 overlap some GT, 140 of them with IoU 0.3-0.5; 98% of these predicted
boxes are larger than the GT (median area x2.4), 74% have their centre inside the GT; median GT width is 13 px. Cause not yet verified
(coarse stride-16 box regression on tiny objects, or labels drawn tighter than the training labels).
`scripts/rescore_iou.py` re-matches the same predictions at another IoU; same thr 0.425, scale 1.0; reports
`runs/<run>/report_test_iou0.3.*` and `report_test_iou0.5.*` (the 0.5 rows reproduce sections 13/13.1). **The standard metric stays IoU 0.5;
the IoU 0.3 numbers are an additional diagnostic of localisation, not a replacement.** Metric names: "AP50" at IoU 0.3 is AP@IoU0.3.

| model | matching IoU | AP | detection rate | precision | false alarms/min | tracks detected |
|---|---|---|---|---|---|---|
| FastestDet 60 epochs | 0.5 (standard) | 0.194 | 0.431 | 0.157 | 7216 | 0.54 |
| FastestDet 60 epochs | 0.3 | 0.311 | 0.622 | 0.227 | 6618 | 0.62 |
| FastestDet 15 epochs | 0.5 (standard) | 0.231 | 0.397 | 0.126 | 8576 | 0.52 |
| FastestDet 15 epochs | 0.3 | **0.351** | 0.584 | 0.186 | 7993 | 0.60 |

AP / detection rate / precision by estimated distance (FOV 74 deg, assumed):

| range | 60 ep, IoU 0.5 | 60 ep, IoU 0.3 | 15 ep, IoU 0.5 | 15 ep, IoU 0.3 |
|---|---|---|---|---|
| 0-200 m | 0.406 / 0.868 / 0.128 | 0.489 / 0.973 / 0.143 | 0.560 / 0.861 / 0.107 | **0.667** / 0.972 / 0.121 |
| 200-400 m | 0.220 / 0.342 / 0.441 | **0.728** / 0.683 / 0.880 | 0.150 / 0.276 / 0.363 | 0.650 / 0.623 / 0.816 |
| >400 m | 0.004 / 0.030 / 0.061 | 0.080 / 0.133 / 0.275 | 0.001 / 0.007 / 0.015 | 0.032 / 0.079 / 0.176 |

- Loose localisation explains a large part of the weak test result: AP rises 0.19 -> 0.31 (60 ep) and 0.23 -> 0.35 (15 ep); at 200-400 m
  AP jumps 0.22 -> 0.73 (60 ep) and precision 0.44 -> 0.88. The vehicles there are mostly found; their boxes are too large.
- Near vehicles (0-200 m) are detected almost perfectly at IoU 0.3 (detection rate 0.97). Their precision stays at 0.12-0.14 (about 6000-7500
  false alarms/min), so the near-range false positives of the top-down video (duplicates, lamps, litter, huge boxes) are a separate problem.
- Beyond 400 m / under 14 px the model still finds almost nothing (detection rate 0.08-0.13 at best).
- Between the two final models: at IoU 0.5 15 epochs is better overall; at 200-400 m the 60-epoch model is better at both IoUs (AP 0.73 vs 0.65 at 0.3).

## 16. Predicted vs labelled box size (`scripts/compare_box_sizes.py`, `runs/box_size_comparison.md`)
Model: final FastestDet, 15 epochs, thr 0.425, scale 1.0 (trained on all train videos, so the train rows show how well it fits what it saw).
Pair = prediction whose centre lies inside the GT box it overlaps best (IoU >= 0.1). Medians of pred/GT ratios; train videos every 2nd frame;
GT size bins at 1920 px long side. Bins with < 5 pairs omitted. (The IoU 0.3 tables are in section 15.)

| split | video | GT size bin | pairs | pred/GT width | pred/GT height | pred/GT area | centre offset (GT sizes) | IoU>=0.5 | IoU>=0.3 |
|---|---|---|---|---|---|---|---|---|---|
| test | 13722963 | >=28 px | 1760 | 1.06 | 0.49 | 0.52 | 0.23 | 38% | 73% |
| test | 13722963 | all | 1760 | 1.06 | 0.49 | 0.52 | 0.23 | 38% | 73% |
| test | 2836001- | <14 px | 59 | 2.02 | 1.86 | 3.68 | 0.31 | 0% | 34% |
| test | 2836001- | 14-28 px | 401 | 1.41 | 1.42 | 1.99 | 0.17 | 44% | 94% |
| test | 2836001- | >=28 px | 364 | 1.53 | 1.26 | 1.92 | 0.12 | 50% | 96% |
| test | 2836001- | all | 824 | 1.50 | 1.36 | 1.98 | 0.15 | 44% | 91% |
| train | 3405804- | 14-28 px | 21 | 1.34 | 1.21 | 1.63 | 0.10 | 67% | 95% |
| train | 3405804- | >=28 px | 1891 | 1.22 | 1.23 | 1.50 | 0.05 | 81% | 92% |
| train | 3405804- | all | 1912 | 1.22 | 1.23 | 1.50 | 0.05 | 80% | 92% |
| train | 5382494- | <14 px | 71 | 1.25 | 1.22 | 1.53 | 0.13 | 70% | 97% |
| train | 5382494- | 14-28 px | 304 | 1.24 | 1.24 | 1.52 | 0.04 | 92% | 99% |
| train | 5382494- | >=28 px | 215 | 1.25 | 1.22 | 1.52 | 0.06 | 84% | 96% |
| train | 5382494- | all | 590 | 1.24 | 1.23 | 1.52 | 0.05 | 87% | 98% |
| train | 8457857- | 14-28 px | 439 | 1.24 | 1.26 | 1.56 | 0.05 | 87% | 96% |
| train | 8457857- | >=28 px | 1111 | 1.21 | 1.20 | 1.47 | 0.04 | 75% | 89% |
| train | 8457857- | all | 1550 | 1.22 | 1.22 | 1.50 | 0.05 | 78% | 91% |
| train | 8968356- | <14 px | 158 | 1.30 | 1.33 | 1.75 | 0.16 | 51% | 92% |
| train | 8968356- | 14-28 px | 383 | 1.27 | 1.20 | 1.55 | 0.09 | 66% | 97% |
| train | 8968356- | >=28 px | 35 | 1.25 | 1.18 | 1.47 | 0.08 | 51% | 86% |
| train | 8968356- | all | 576 | 1.27 | 1.23 | 1.61 | 0.11 | 61% | 95% |

Findings:
- **Systematic over-sizing, even on training videos:** predicted boxes are about 1.22x wider and taller than the label (area x1.5) on all four
  train videos, with only a small centre offset (0.05 of the GT size). So this is a model/decoding bias, not only a test-label issue. On train it
  still leaves 61-87% of pairs at IoU >= 0.5.
- **Test oblique video 2836001: larger error:** width x1.5, height x1.36, area x2.0 (x3.7 below 14 px); only 44% of pairs reach IoU 0.5
  but 91% reach IoU 0.3. The same bias is amplified on this unseen scene and on tiny vehicles (13 px median), where a few pixels decide IoU.
- **Test top-down video 13722963: a different problem:** width is right (x1.06) but **height is only x0.49**: the model draws half-height boxes
  (a car split into two partial boxes, as seen in the frames), so IoU >= 0.5 is reached by 38% only, IoU >= 0.3 by 73%. This explains the
  duplicate boxes and many of the thousands of false alarms there.
- Not yet tested: why the bias exists (candidates: width/height regression target or decoding of the stride-16 head, loss weighting, crop
  scale range in training); fixes to try: a box-size calibration factor fitted on validation (about 0.8 for oblique), NMS that merges
  partial boxes, training with larger vehicles/scale jitter for the top-down view. None was applied; test must not be used to fit them.
