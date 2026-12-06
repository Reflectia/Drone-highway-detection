# Drone highway vehicle detection - project notes

Read this first. It records the task conditions, the constraints and the decisions already made.
Items marked **(assumption)** are not confirmed facts.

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

## 4. Distance estimation (decisions)
- No FOV is known for any video and the files carry no camera metadata. **Assumed FOV: 74 deg along the longer image
  side, reference car length 4.5 m** (`configs/camera.json`, per-video overrides possible).
  Distance scales with the focal length, so a wrong FOV moves all distance bins.
- Chosen methods A+B+C+D:
  - **A** size-based bins (do not need the FOV)
  - **B** FOV sensitivity table (60 / 74 / 90 deg)
  - **C** oblique videos: distance = f * L / fitted_size(image row), a robust linear fit of box size vs row per video (class-agnostic)
  - **D** top-down videos (no size-vs-row trend): one distance per video = camera height from the median box size
- The fit uses the GT boxes of the video itself, so wrong or missing labels give wrong distances.
- **Per-video settings** in `configs/camera.json` (`videos: {<video id>: {...}}`): `fov_deg` (known FOV, kept in every row of
  the report; the 60/90 deg sweep only changes videos without it), `car_length_m`, and for top-down videos whose height changes:
  `time_window_s` (distance follows the median box size within +-N s of each frame) or `distance_m` (`[[t_s, metres], ...]`,
  known height over time, FOV-independent). Time = frame number in the file name / fps. **Set 2026-12-04:** `time_window_s: 2`
  for 3405804 and 8457857. On the corrected labels at 74 deg the distance then runs 59-119 m (3405804) and 47-210 m (8457857,
  so its last frames fall into the 200-400 m row), against one constant 87 m / 143 m before. Results produced before this
  change (sections 10 and 10.1) used one constant distance per top-down video.
- **View (top-down / oblique) is a setting too (2026-12-04):** `view: auto | topdown | oblique` per video in `configs/camera.json`
  (auto = decided from the labelled boxes with `oblique_min_r2` 0.25, `oblique_min_ratio` 1.5, `min_boxes` 30, `min_size_px` 3;
  the other two force it), and `distance_bins_m` (200, 400). **All six videos are set to `auto`; the list below is what the script
  decides on the corrected labels** (the report prints the live decision, "auto-detected" or "FORCED", for every video).
  This replaces the earlier hand-written classification: 8968356 and test 13722963 were assumed top-down, the script finds them oblique.
- Videos, view as decided by the script (R2 of size vs image row / size ratio 90th-10th percentile row):
  - 3405804: **top-down** (R2 0.00, ratio 1.1); one distance ~87 m, or 59-119 m with `time_window_s`
  - 8457857: **top-down** (R2 -0.01, ratio 1.1); ~143 m, or 47-210 m with `time_window_s`
  - 8968356: **oblique** (R2 0.46, ratio 1.8); weak trend, distance per image row (assumed top-down ~326 m before the labels were completed)
  - 5382494: **oblique** (R2 0.92, ratio 4.8), tiny far cars
  - test 13722963: **oblique** (R2 0.94, ratio 1.6), portrait 1080x1920, close range
  - test 2836001: **oblique** (R2 0.91, ratio 3.3), highway, long range; added to cover 200-400 m
  The distances in this list are at the assumed FOV.

## 5. Data and splits
- Layout: `data/train/*.mp4`, `data/test/*.mp4` (videos); `data/images/{train,test}` (frames);
  `data/labels/{train,test}` (YOLO txt, class 0); `runs/` (outputs); `weights/` (YOLOv8x, RT-DETR-L).
- **Train = 4 videos, test = 2 videos.** Splits are always **by video, never by frame** (frames 1/6 s apart are near duplicates).
- Validation during development: **2 runs, each trains on 3 videos and validates on the 4th**:
  - run 1: validate on **8457857** (top-down, the 0-200 m range at first, see above): `--val 8457857-hd_1920_1080_24fps`
    (labels of 8457857 look more complete than 3405804).
  - **Decision: 3405804 stays in TRAINING with its current (incomplete) labels.**
  - run 2: validate on **8968356** (oblique by the script, the 200-400 m range): `--val 8968356-hd_1920_1080_30fps`.
  - These runs are for choosing settings (threshold, epochs).
  Final model: train on all 4 train videos (`--val none`), then **run the test set once**.
- Test frames: 13722963 (184), 2836001 (58). New 2836001 video is added to the test set, to have all 0-400 m range for evaluation.

## 6. Labeling (decisions)
- Auto-labeler: **YOLOv8x + SAHI** (`scripts/auto_label.py`), currently 320 px tiles, 25% overlap, conf 0.25.
  The first run (640 px tiles) was too weak (many vehicles missed).
- Upgrade: **ensemble of YOLOv8x + RT-DETR-L, each also on the flipped frame, fused with WBF**
  (`scripts/auto_label_ensemble.py`, output `data/labels_v3/`). A trial gave much better recall, with some
  false boxes and merged neighbours.

### 6.1 Auto-labeler v1: YOLOv8x + SAHI (`scripts/auto_label.py`)
- **Classes:** COCO car(2), motorcycle(3), bus(5), truck(7) are merged into one class `0 = vehicle`. Everything else is dropped.
- **Why SAHI:** the vehicles are 10-40 px in a 1920x1080 frame. YOLOv8x resizes the whole frame to 640 px, which shrinks
  them to 3-13 px, so it sees almost nothing. SAHI cuts the frame into tiles, runs the detector on each tile at full
  resolution and maps the boxes back to the frame.
- **How it works:**
  1. Tiles of `--slice` px (decided: **320**) with `--overlap` 0.25 (so the step is 240 px, and a vehicle cut by one tile edge
     is whole in the next tile). With 640 px tiles the vehicles were still too small for YOLO, so many were missed.
  2. `perform_standard_pred=True` adds one extra pass on the whole frame, for large vehicles that would be cut by tiles.
  3. The tile boxes and the full-frame boxes are merged by **GREEDYNMM** with the **IOS** metric, threshold 0.5.
     IOS = intersection / area of the *smaller* box (plain IoU would not merge a small box cut by a tile edge with the
     bigger full box, IOS does, because the small box is mostly inside the big one). The box with the higher score is kept and
     the other is merged into it.
  4. Boxes are clipped to the frame, boxes smaller than 2 px are dropped, and each box is written as a YOLO line
     `0 cx cy w h` (normalised by the image width and height).
- **Weakness:** one model with one view. Nothing checks a box, so every false box above the threshold is written
  (shadows, road marks, one box over two close cars) and any car the model does not see in a tile is lost.
  The fix would be a lower threshold, but this brings more false boxes. Hence the ensemble.

### 6.2 Auto-labeler v3: ensemble + flip TTA + WBF (`scripts/auto_label_ensemble.py`)
- **Idea:** ask 4 "voters" and keep a box only if enough of them agree. A real vehicle is found by several
  passes, a false box (shadow, road mark) usually by one. The voters differ in 2 ways:
  - 2 **models** with different architecture, so they make different mistakes: YOLOv8x (CNN, `weights/yolov8x.pt`)
    and RT-DETR-L (transformer, `weights/rtdetr-l.pt`);
  - 2 **views**: the original frame and the horizontally **flipped** frame (flip test-time augmentation). The flipped frame
    gives the model a mirrored picture with different pixels, so it gives a partly independent answer.
  - 2 models x 2 flips = **n_pass = 4 prediction sets** per frame.
- **Each pass** (`run_pass`) = the same SAHI as in 6.1 (320 px tiles, 25% overlap, full-frame pass, GREEDYNMM/IOS 0.5),
  with a low per-pass threshold `--conf 0.20`, because the voting later removes the false boxes. Then:
  keep only COCO vehicle classes; if the frame was flipped, map the box back with `x1' = W - x2`, `x2' = W - x1`, so all 4 sets
  are in the coordinates of the original frame; boxes are normalised to 0..1 (`/ [W, H, W, H]`), as WBF needs.
- **Fusion with WBF (Weighted Boxes Fusion, `ensemble_boxes`)**, all weights 1, all labels the same (one class),
  `iou_thr=0.55`, `skip_box_thr=0.20`, `conf_type="avg"`:
  1. All boxes of the 4 sets are sorted by score. Each box is compared with the existing fused boxes; if IoU >= 0.55 with one
     of them it joins that **cluster**, otherwise it starts a new cluster.
  2. **Box of the cluster** = average of the member coordinates **weighted by their scores** (a confident pass has more
     influence). Unlike NMS, no box is thrown away: the result is a better position than any single box. This is why it
     is used instead of NMS: it also averages the localisation error of the models.
  3. **Score of the cluster** (`avg`), with T = n_pass = 4 and n = number of boxes in the cluster:

         score = mean(member scores) * min(n, T) / T

     So the score is the mean confidence, scaled by the share of the 4 passes that found the box.
  After each new box, the cluster box and score are recomputed.
- **Final decision** with `--final-conf 0.30` and `--review-conf 0.15`:

  | Fused score | What happens |
  |---|---|
  | >= 0.30 | **written** to `data/labels_v3/<split>/*.txt` (green in the preview) |
  | 0.15 - 0.30 | **not written**, only drawn in **yellow** in `runs/autolabel_preview_labels_v3/`, as a candidate to check in CVAT |
  | < 0.15 | dropped |

  Boxes smaller than 2 px are not written.
- **What the threshold means in practice** (every member score is >= 0.20 because of `--conf`):

  | Passes that found the box (n of 4) | Written if the mean score is | Example |
  |---|---|---|
  | 1 | **never** (max 1.0 x 1/4 = 0.25 < 0.30) | a box seen by 1 pass, even with score 0.99, becomes 0.25 -> yellow only if its score >= 0.60 |
  | 2 | >= 0.60 | 0.7 and 0.6 -> 0.65 x 2/4 = 0.325 -> written |
  | 3 | >= 0.40 | 0.5, 0.4, 0.4 -> 0.43 x 3/4 = 0.325 -> written |
  | 4 | >= 0.30 | 0.35 on average -> written |

  Yellow band: a box found by 1 pass needs a score >= 0.60 (0.60/4 = 0.15), by 2 passes a mean >= 0.30.
  So **a box must be found by at least 2 of the 4 passes, and the more passes agree, the lower the confidence we
  accept**. A weak box (0.2-0.3) needs all 4 passes. The yellow band is the list of "one pass saw it with high confidence"
  boxes, which are the most likely missed real vehicles, to check by hand.
- **Why these numbers:** `--conf 0.20` keeps weak detections of tiny cars that a high threshold would drop before the
  vote; `iou_thr 0.55` is slightly above 0.5 so two close cars (IoU of their boxes is small) are not merged into
  one, while the same car seen by different models (IoU usually 0.7+) is merged; `final-conf 0.30` = "at least 2 agreeing
  passes" (see the table). `--no-flip` gives T=2, and then the same formula needs both models.
- **What the ensemble fixed:** much better recall than v1 (seen in a trial on a few frames; the trial still had some false boxes and merged neighbours).
- **What it did not fix** (measured in the next section): (a) tiny vehicles, <14 px at 1920 px: none of the passes sees
  them, so the vote has nothing to work with (recall 3% on 2836001); (b) WBF **merges neighbours**: two touching
  cars give one cluster when both models draw a box over both (IoU >= 0.55 with the merged box), and
  agreement between passes does not remove a mistake that all 4 passes share (large false boxes: 11-38% of the
  >= 28 px boxes depending on the video, worst on the oblique 5382494).
- **Cost:** 4 SAHI passes of 2 big models per frame, so it is slow (at least 4x v1, 2 models x 2 flips, GPU `cuda:0`). It is only run once per
  frame (labels are cached, `--overwrite` to redo). Trial: `--splits test --limit 5 --out labels_v3_try`.
- The output of the labeler is **not** the final label, it is the starting point for the manual CVAT correction below.

### 6.3 Pseudo-label quality

**How to read the tables** (computed by `scripts/compare_labels.py`). The manually corrected CVAT labels
(`data/labels_cvat`) are the reference, the pseudo-labels (`labels_v3`) are what is judged. Each pseudo-box is matched
one-to-one with a corrected box (greedy by IoU, IoU >= 0.5); only frames that have labels in both folders are used.
- **Corrected boxes**: boxes in the hand-corrected labels (ground truth), what the labeler should have found.
- **Missed by the labeler**: corrected boxes that no pseudo-box matched (real vehicles not found, the recall side).
  The % is misses / corrected boxes in that size row.
- **Judged boxes**: boxes the labeler drew, the ones being judged.
- **False boxes**: pseudo-boxes that match no corrected box (deleted or replaced during correction, the precision side).
  The % is false boxes / judged boxes in that row.
- **Corrected / pseudo boxes** (train table): total corrected boxes / total pseudo-boxes of the video. Fewer corrected
  than pseudo = the labeler over-drew; more corrected than pseudo = it under-drew.
- **False boxes >=28 px** (train table): the false-box count for large vehicles only, as false / judged boxes of that size.
- **Precision** = matched pseudo-boxes / all pseudo-boxes. **Recall** = found corrected boxes / all corrected boxes.
- Box size = longer side, scaled to a 1920 px long image side (the bins of the evaluation report), unless marked raw px.
  A size row's corrected and judged counts can differ simply because boxes do not match or are resized across a bin edge.
  
  **Test video 2836001** (ensemble v3 labels judged against the manually corrected labels in `data/labels_cvat/`, IoU>=0.5, 58 frames). Reproduce with
  `python scripts/compare_labels.py --old labels_v3 --new labels_cvat --split test --video 2836001`
  (add `--raw-px` for plain pixels). 
  
  Both test videos are now corrected; the tables below are for 2836001 first,
  then 13722963, then both together.

  | | Result |
  |---|---|
  | Precision | 0.88, so most of its boxes were right |
  | Recall | 0.55, so it missed 45% of the vehicles (1607 corrected boxes vs 1007 pseudo-labels) |

  Misses by box size. **This video is 1280 px wide**, so the two tables differ. Raw pixels:

  | Box size (raw px) | Corrected boxes | Missed by the labeler |
  |---|---|---|
  | <14 px | 986 | 688 (70%) |
  | 14-28 px | 414 | 18 (4%) |
  | >=28 px | 207 | 18 (9%) |

  Same boxes, sizes normalised to a 1920 px long side (**these are the bins used in the evaluation report**):

  | Box size (at 1920 px) | Corrected boxes | Missed by the labeler | Judged boxes | False boxes |
  |---|---|---|---|---|
  | <14 px | 573 | 554 (97%) | 12 | 1 (8%) |
  | 14-28 px | 623 | 142 (23%) | 433 | 11 (3%) |
  | >=28 px | 411 | 28 (7%) | 562 | 112 (20%) |

  Conclusion: the pseudo-labels are good for large vehicles and almost blind to the tiny far ones, while ~20% of the
  large boxes they draw are false (e.g. merged neighbours). Training on uncorrected labels would teach the model that
  tiny vehicles are background. Correct at least the oblique train video 5382494 (or use an ignore mask for tiny areas).

  **Test video 13722963** (oblique by the script, portrait 1080x1920, 184 frames; raw px = normalised px here):

  | | Result |
  |---|---|
  | Precision | 0.83 |
  | Recall | 0.93 (490 corrected boxes vs 546 pseudo-labels) |

  | Box size | Corrected boxes | Missed by the labeler | Judged boxes | False boxes |
  |---|---|---|---|---|
  | <14 px | 0 | 0 | 0 | 0 |
  | 14-28 px | 0 | 0 | 0 | 0 |
  | >=28 px | 490 | 36 (7%) | 546 | 92 (17%) |

  All vehicles in this video are large (>=28 px), so it only exercises the near range; the labeler finds 93% of them
  but 17% of its boxes are false.

  **Both test videos together** (242 frames, sizes at 1920 px long side):

  | | Result |
  |---|---|
  | Precision | 0.86 |
  | Recall | 0.64 (2097 corrected boxes vs 1553 pseudo-labels) |

  | Box size | Corrected boxes | Missed by the labeler | Judged boxes | False boxes |
  |---|---|---|---|---|
  | <14 px | 573 | 554 (97%) | 12 | 1 (8%) |
  | 14-28 px | 623 | 142 (23%) | 433 | 11 (3%) |
  | >=28 px | 901 | 64 (7%) | 1108 | 204 (18%) |

  **Train videos** (all 553 frames corrected in CVAT, `data/labels_cvat/train`; v3 pseudo-labels judged against them):

  | Video | Precision | Recall | Corrected / pseudo boxes | False boxes >=28 px |
  |---|---|---|---|---|
  | 5382494 (oblique) | 0.80 | 0.99 | 1226 / 1510 | 254 of 668 (38%) |
  | 3405804 (top-down) | 0.93 | 0.98 | 3478 / 3665 | 260 of 3549 (7%) |
  | 8457857 (top-down) | 0.96 | 1.00 | 2591 / 2705 | 116 of 1797 (6%) |
  | 8968356 (oblique) | 0.97 | 1.00 | 1480 / 1521 | 41 of 260 (16%) |
  | **all train** | **0.92** | **0.99** | **8775 / 9401** | 671 of 6274 (11%) |

  | Box size (at 1920 px), all train | Corrected boxes | Missed by the labeler | False boxes |
  |---|---|---|---|
  | <14 px | 303 | 3 (1%) | 2 of 302 |
  | 14-28 px | 2795 | 8 (0%) | 43 of 2825 (2%) |
  | >=28 px | 5677 | 79 (1%) | 671 of 6274 (11%) |

  On train the labeler "missed" almost nothing (recall 0.99; test: 0.64). Most corrections were deleting false boxes
  (mainly on 5382494). **Do not read this as "train labels are complete"** (see the warning below). Spot checks: 5382494
  frame 100 and test 2836001 frame 30 look complete. The model will be tested on a denser, longer-range scene than
  anything it trains on (watch recall on 200-400 m).

  **WARNING - train video 8968356 has badly INCOMPLETE labels** (found while debugging a validation AP50 of
  ~0.03 on it). Frame 60 has 12 GT boxes, but the central motorway alone holds dozens of cars; in a 3x zoom of the
  motorway about 7 cars are clearly visible and only 1 has a box (`runs/diag/val_8968356_f60*.jpg`). The ensemble
  labeler missed these small (~10-15 px) dark cars and the correction did not add them, so a high "recall vs corrected
  labels" only shows that both share the same blind spot. 
  
  Consequences: 
  - (1) validation metrics on 8968356 are unreliable
  (correct detections count as false positives); 
  - (2) any run that trains on 8968356 (the 0-200 m fold, the final model)
  teaches the model that those cars are background. 
  
  Other train videos (3405804, 8457857) not yet audited the same way.
  Why the labeler missed them: on the motorway crop YOLOv8x finds **0 vehicles even at 3-4x enlargement and conf 0.05**; RT-DETR-L finds ~17-21 boxes only at conf 0.06-0.19 (about 7 real cars, the rest false). So auto candidates cannot complete this video. 
  
  Prepared for manual completion: `data/cvat_package_candidates/train/8968356-.../` (every 4th frame = 29 frames; existing labels + 130 YOLOv8x candidates from `scripts/make_candidates.py`).

  **8968356 completed by hand on 29 frames** (every 4th, task 7: 1161 boxes, 40/frame). The old labels held
  only 32% of them (missed 93% of boxes <14 px and 56% of 14-28 px). The old files are in `data/labels_cvat_incomplete/train`;
  `data/labels_cvat/train` now has 466 frames (8968356: 29 frames only).
  
  **Audit of the other train videos (one frame each):** 
  - 8457857 frame 50 looks complete. 
  - **3405804 frame 70 is
  incomplete**: a bus, several cars and many motorcycles in the dense top-right jam are unlabeled and some boxes cover
  clusters, so it is not a trustworthy validation video until corrected (or restricted to a corrected subset).
- **These are pseudo-labels.** They are reviewed and corrected in **CVAT (run with Docker)**.
  The **test labels corrected by hand**, otherwise the metrics only measure agreement with the labeler.

### 6.4 How much was changed in CVAT (`python scripts/count_label_edits.py`; 8968356: only its 29 corrected frames)

| video | pseudo boxes | corrected boxes | deleted | added | modified |
|---|---|---|---|---|---|
| 3405804 (train) | 3665 | 3478 | 260 | 73 | 5 |
| 5382494 (train) | 1510 | 1226 | 299 | 15 | 11 |
| 8457857 (train) | 2705 | 2591 | 116 | 2 | 25 |
| 8968356 (train, 29 frames) | 393 | 1161 | 21 | 789 | 26 |
| 13722963 (test) | 546 | 490 | 92 | 36 | 11 |
| 2836001 (test) | 1007 | 1607 | 124 | 724 | 497 |
| **total** | 9826 | 10553 | **912** | **1639** | 575 |

2551 boxes deleted or added in total. On the train videos I mostly deleted false boxes; on 8968356 and 2836001
(small far cars) I mostly added missed ones. 497 of the 575 modified boxes are on 2836001.
Per-video precision/recall of the pseudo-labels (IoU >= 0.5), including 8968356 before the full relabel (old labels held only
32% of the boxes), are in 6.3.

## 7. Model (decisions)
- Candidates discussed: FastestDet and YOLO-FastestV2 (both ~0.25M params, but no stride-8 head).
- **Main model: CenterNet-style detector** (`detector/`): timm `mobilenetv3_small_050` (ImageNet weights) cut at stride 16,
  a light FPN (32 ch), heatmap + size + offset heads at **stride 4**, **80K params**, 0.17 GMACs at 512x512.
  Tiled inference (640 px, 25% overlap). Parameter breakdown: backbone 75,688, lateral convs 1,728, two dw-separable
  blocks 2,880, heads 165. Wider options measured (truncated at stride 16, neck 32): mobilenetv3_small_075 138K,
  mobilenetv3_small_100 197K; lcnet_* variants not checked for correct truncation. Choose by validation score.
- **FastestDet is the baseline: I will fine-tune it (1 class, from its COCO weights where they fit) and compare it with the
  main model under identical conditions**: same frames and labels, same two validation runs (0-200 m / 200-400 m), same
  tiled inference, same metrics and distance report. Its single stride-16 head is weak on tiny cars at 352 px, so it gets
  tiles / larger input to make it a fair lower bound. Details of its repo (`dd-ge/FastestDet`) to be checked when we start.
  An optional zero-shot COCO evaluation may be added as an extra floor, but it is not the comparison.
  
  **Experiment (queued 2026-12-03):** same split for all models - validate on 8968356 (29 trusted frames), train on 3405804,
  5382494, 8457857. CenterNet backbones (80K / 138K / 197K): `scripts/run_backbone_comparison.sh`; FastestDet (234K, COCO init):
  `scripts/run_fastestdet_val.sh` (starts after the CenterNet runs). Compare with
  `python scripts/summarize_runs.py cn050_val_8968356 cn075_val_8968356 cn100_val_8968356 fd_val_8968356`.
  Each model keeps its own default lr / imgsz / thr from `configs/experiment.yaml`; AP50 is threshold-free, while precision,
  recall and false alarms depend on `thr` (FastestDet's score scale differs, tune it on validation before comparing those).
  **Queued after those (`scripts/run_fastestdet_extra.sh`):** (1) the finished checkpoints re-evaluated at inference
  `scale 1.5`, tile 640 (reports `report_train_s1.5.*`; `scale` in the config only affects validation/test inference, not
  training, so this replaces a second identical FastestDet training run); (2) FastestDet with the stride-8 grid
  (`fastestdet_s8`, not the published architecture) trained on the same split as `fds8_val_8968356`. Table rows for a
  scale-1.5 report: `python scripts/summarize_runs.py fd_val_8968356:report_train_s1.5 ...`.
  **0-200 m fold (`scripts/run_fold_0_200m.sh`, queued last):** validate on 8457857 (102 frames), train on 3405804 (147) +
  5382494 (188) + 8968356 (29 completed frames) = 364 frames. All five models (`cn050/cn075/cn100/fd/fds8_val_8457857`), each
  with a scale-1.0 and a scale-1.5 report. Run order of the whole queue: 200-400 m CenterNets -> FastestDet baseline ->
  scale-1.5 evals + FastestDet stride 8 -> 0-200 m fold (5 models).
- **YOLO pruning was also considered for the detector and discarded.** Pruning a YOLO model down to <500K parameters
  would need training from scratch (pruned weights lose their pretrained value, and a heavy cut needs long retraining),
  and we have very little data (4 train videos, 553 frames). A small model with ImageNet-pretrained backbone fits this better.
- **Config and FastestDet wrapper (2026-12-03).** `configs/experiment.yaml` selects the model: `train.model`, `test.model`
  and `test.weights.<model>`; `models:` holds the build arguments and per-model run defaults (imgsz, lr, tile, scale, thr).
  Priority: command line > train/test section > models.<name> > built-in default. Checkpoints store the model spec, so
  `detector.evaluate` rebuilds the right model (old CenterNet checkpoints with a `backbone` key still load; a weights/model
  type mismatch is refused). Run folders are now `runs/<model>_final | _val_<id> | _overfit`.
  FastestDet (`detector/fastestdet.py`, re-implementation of dog-qiuqiu/FastestDet, BSD-3): **234,058 params**, 1 class
  (class branch dropped), stride-16 head, init from the COCO weights in `weights/fastestdet_coco.pth` (loads strictly), input
  and tile multiples of 32, BGR flip inside the model. Loss changes vs upstream are listed in the file docstring.

### 7.1 Architecture changes and parameter counts
Counted with `sum(p.numel() for p in model.parameters())` (trainable parameters, BatchNorm running statistics not included),
measured on the code in `detector/` (2026-12-05). Limit: < 500,000.

**CenterNet (`detector/model.py`, `CenterNetLite`) - built from a timm backbone, so "original" = the timm model.**

| Step | Params | Change |
|---|---|---|
| timm `mobilenetv3_small_050` as an image classifier | 1,593,224 | original: ImageNet classifier (final 1x1 conv + 1000-class head dominate) |
| `features_only`, taps at stride 4 / 8 / 16 (`out_indices=(1,2,3)`) | 272,288 | classifier head removed, three feature maps returned |
| + light FPN and heads | 277,061 | + lateral 1x1 convs to 32 ch (1,728), top-down merge by nearest upsampling, `smooth` and `head_blk` depthwise-separable blocks (1,440 each), heatmap head (33) and regression head (132, outputs w, h, dx, dy); heatmap bias initialised to prior p = 0.1 |
| **drop the unused stride-32 stages (`blocks[:4]`)** | **80,461** | timm builds and runs every stage after the last tapped one; removing them cut 196,600 params |

Input is normalised with ImageNet mean/std inside the model. The same code was also trained with two wider backbones
(`cn075`, `cn100`: only the timm name changes, same truncation at stride 16, same neck 32, same heads):

| Backbone (config / run name) | Backbone | Lateral convs | smooth + head block | Heads (hm + reg) | **Total** | Share of 500K |
|---|---|---|---|---|---|---|
| `mobilenetv3_small_050` (`cn050`, the main CenterNet) | 75,688 | 1,728 | 2,880 | 165 | **80,461** | 16% |
| `mobilenetv3_small_075` (`cn075`) | 132,120 | 2,752 | 2,880 | 165 | **137,917** | 28% |
| `mobilenetv3_small_100` (`cn100`) | 190,520 | 3,008 | 2,880 | 165 | **196,573** | 39% |

The neck and heads cost the same (3,045 params) in all three; the wider backbones only add backbone channels and
slightly larger lateral convs (their inputs have more channels). 0.17 GMACs at 512x512 is for `cn050` only (not measured for
the other two). Results of all three are in sections 10-12; they were compared with FastestDet under identical conditions
(`scripts/run_backbone_comparison.sh`).

**FastestDet (`detector/fastestdet.py`) - re-implementation of dog-qiuqiu/FastestDet, layer names kept so the COCO checkpoint loads.**

| Variant | Params | Changes against the original |
|---|---|---|
| Upstream FastestDet (80 COCO classes) | 244,490 | original: ShuffleNetV2 backbone + SPP neck + one stride-16 head (box, objectness and class branches) |
| **`fastestdet`: final model** | **234,058** | class branch (`cls_layers`, softmax) removed (-10,432) -> 1 class; output = 5 channels [obj, tx, ty, tw, th]; score = obj; classification loss term dropped; loss fixes (IoU-aware objectness target detached and clamped >= 0, eps in SIoU, `>=` in the box filter so a single positive gives no NaN, cells in row/column 0 no longer skipped, W and H handled separately); RGB input flipped to BGR inside the model; input and tile sizes multiples of 32; all remaining weights load strictly from the COCO checkpoint |
| `fastestdet_s8` (not chosen) | 234,058 | same layers and parameters, finer grid: stride-16 average pooling of P1 removed, P2 and P3 upsampled x2 and x4 (parameter-free `nn.Upsample`) before the SPP neck; output 64x64 instead of 32x32 at 512 px; 4x the neck + head compute; objectness scores inflated, best threshold 0.7 |

Breakdown of the 234,058: backbone (ShuffleNetV2, blocks [4, 8, 4], channels 24-48-96-192) 143,136, SPP neck 75,840, detection head
15,082. The checkpoint file holds more numbers (252,868 incl. BatchNorm running statistics and the dropped class branch);
that is not the parameter count.

**Summary:** CenterNet 277,061 -> 80,461 (16% of the budget); FastestDet 244,490 -> 234,058 (47%). Both are far under
500,000. The final model is FastestDet stride 16 (section 11.3).

- Known risks: heatmaps merge dense neighbours (check recall in traffic jams); very small cars on stride 4 (use inference upscaling).

### 7.2 Training settings, loss, augmentation, stability (moved from README)
- **Settings** (`configs/experiment.yaml`): random 512x512 crops from full frames (100 steps/epoch, batch 16), AdamW (weight decay 1e-4)
  with a one-cycle LR schedule, 60 epochs, max LR 1e-3 (FastestDet) / 2e-3 (CenterNet).
- **Loss:** CenterNet = focal loss on the heatmap + 0.1 x L1 size + L1 offset; FastestDet = IoU-aware objectness + SIoU box loss
  (as upstream, class term dropped).
- **Augmentation:** 70% of the crops are centred on a labelled vehicle, random scale 0.6-1.5, horizontal flip, brightness/contrast
  jitter, Gaussian blur (30%), JPEG compression artefacts (30%).
- **Sanity check:** CenterNet overfits 20 frames to AP50 0.97 (`--overfit 20 --epochs 40`).
- **Stability.** Training loss falls steadily (FastestDet, 0-200 m fold: 3.28 at epoch 1 -> 2.04 at epoch 5 -> 1.21 at epoch 60), but
  validation does not follow it. Validation AP50 of FastestDet, every 5 epochs:

  | epoch | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 55 | 60 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 0-200 m fold (8457857) | **0.602** | 0.533 | 0.519 | 0.543 | 0.496 | 0.541 | 0.538 | 0.493 | 0.548 | 0.539 | 0.533 | 0.542 |
  | 200-400 m fold (8968356) | 0.018 | 0.046 | 0.020 | 0.027 | 0.018 | 0.036 | 0.072 | 0.055 | 0.043 | 0.079 | 0.065 | **0.080** |

  0-200 m: AP50 peaks at epoch 5 and stays ~0.05 lower (overfitting to the 3 train videos). 200-400 m: very noisy (0.02-0.08), only
  creeps up. The best epoch differs per fold, hence the 15-epoch final run.
- **Run scripts:** `run_backbone_comparison.sh` (CenterNet backbones, 200-400 m fold), `run_fastestdet_val.sh` (FastestDet, same fold),
  `run_fold_0_200m.sh` (all models, 0-200 m fold), `run_final_fastestdet_ep15.sh` (final, all train videos, 15 epochs, then test).
- **Other commands:** `python scripts/summarize_runs.py cn050_val_8968356 cn075_val_8968356 cn100_val_8968356 fd_val_8968356`
  (comparison table), `scripts/summarize_distance.py` (distance-bin tables), `scripts/rescore_iou.py --weights ... --thr 0.425 --ious 0.5 0.3`
  (localisation diagnostic), `scripts/compare_box_sizes.py`, `scripts/visualize_predictions.py`; labeler/CVAT commands: see README Labels.
- **Test example frames (`data/test_predictions`):** 2836001 f30: 26 GT, 4 found, 22 missed, 13 FP (small far cars missed or boxed too wide);
  f46: 26 GT, 7 found, 19 missed, 12 FP (trucks found but boxed too large). 13722963 f60: all 4 cars found, 26 FP (duplicate half-height boxes
  on cars, lamps, signs, litter, one huge box on empty road); f181: all 4 found, 28 FP (half-height duplicates, barriers, signs, lamps,
  bus shelter, huge boxes on empty road).

## 8. Environment notes
- The network intercepts HTTPS. Python used certificates that did not trust it. Fix: Windows CA bundle exported to
  `.venv/win-ca.pem` (pip.ini points to it, `detector/__init__.py` sets `REQUESTS_CA_BUNDLE` / `SSL_CERT_FILE`).
  **Do not install `pip-system-certs`** (it caused an SSL recursion error). Scripts that download weights must `import detector`.
- PyTorch is the CUDA 12.4 build. Installing other packages with `pip` can replace it with a CPU build: if
  `torch.cuda.is_available()` is False, run `pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu124`.
- Do not run two GPU jobs at once: both slow down a lot on the 4 GB card.

## 9. Status and next steps
- Done: folders, frame extraction, ensemble labeling of all test + train frames (`data/labels_v3`), model/training/metrics/report
  code, CVAT packages for test and train (`data/cvat_package/`), **both test videos corrected** (`data/labels_cvat/test`).
  **All train and test labels are now manually corrected** (`data/labels_cvat/{train,test}`); `detector.train` and
  `detector.evaluate` read them by default (`--labels labels_cvat`). `data/labels/` holds stale v2 labels, ignore it.
- Done (validation stage): both validation folds (0-200 m: 8457857, 200-400 m: 8968356) for CenterNet cn050 / cn075 / cn100,
  FastestDet and the stride-8 FastestDet (section 10, 11); threshold tuning per fold (10.1, 11.1); **thresholds fixed as the
  average of the two folds** (11.2, written into `configs/experiment.yaml`); distance-bin tables of all runs refreshed with the
  latest camera/distance code (section 12, re-run with `python -m detector.evaluate`; the helper script was deleted).
- In progress (started 2026-12-04 17:49): **final FastestDet** (`scripts/run_final_fastestdet.sh`): trains on all train videos
  with no validation (60 epochs, `runs/fastestdet_final/`, log `runs/fastestdet_final.log`; was at epoch 19 at 17:57), then runs
  ONE test evaluation (thr 0.425, scale 1.0, `runs/fastestdet_final_test.log`). Do not start another GPU job meanwhile.
- Next:
  1. Read the test result of the final FastestDet and add it as a new results section (with distance-bin table). Do not retune on test.
  2. If long range matters most, also report scale 1.5 with the thresholds from 11.2 next to the scale-1.0 result.
  3. Write up the results with all assumptions above (FOV 74 deg, camera/distance settings per video, incomplete-label caveats).

## 10. Results: 200-400 m fold (validation video 8968356, 29 completed frames)
Train: 3405804 + 5382494 + 8457857 (3405804 has incomplete labels, kept by decision). 60 epochs, best.pt chosen by val AP50
on the same frames (slightly optimistic). Rows "(s1.5)" = the same checkpoint evaluated at inference scale 1.5 (tile 640),
no retraining. FOV assumed 74 deg; sizes: >=28 / 14-28 / <14 px at 1920 px long side. Generated by `scripts/summarize_runs.py`
(also saved in `runs/summary_200_400m.md`).

| run | model | params | epochs done | best val AP50 (training) | **AP50 (best.pt)** | detection rate | precision | false alarms/min | tracks detected | TTFD median, s | AP50 by size: >=28 / 14-28 / <14 px |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cn050_val_8968356 | centernet | 80,461 | 60 | 0.086 | **0.086** | 0.070 | 0.411 | 1440 | 0.24 | 0.17 | 0.038 / 0.091 / 0.163 |
| cn050_val_8968356 (s1.5) | centernet | 80,461 | 60 | 0.086 | **0.232** | 0.200 | 0.590 | 1999 | 0.37 | 0.17 | 0.107 / 0.189 / 0.363 |
| cn075_val_8968356 | centernet | 137,917 | 60 | 0.069 | **0.069** | 0.060 | 0.324 | 1812 | 0.21 | 0.33 | 0.027 / 0.109 / 0.027 |
| cn075_val_8968356 (s1.5) | centernet | 137,917 | 60 | 0.069 | **0.226** | 0.214 | 0.529 | 2756 | 0.44 | 0.17 | 0.066 / 0.266 / 0.220 |
| cn100_val_8968356 | centernet | 196,573 | 60 | 0.058 | **0.058** | 0.062 | 0.294 | 2148 | 0.21 | 0.33 | 0.049 / 0.074 / 0.036 |
| cn100_val_8968356 (s1.5) | centernet | 196,573 | 60 | 0.058 | **0.157** | 0.232 | 0.395 | 5114 | 0.48 | 0.00 | 0.001 / 0.157 / 0.204 |
| fd_val_8968356 | fastestdet | 234,058 | 60 | 0.080 | **0.080** | 0.131 | 0.290 | 4618 | 0.45 | 0.17 | 0.219 / 0.122 / 0.025 |
| fd_val_8968356 (s1.5) | fastestdet | 234,058 | 60 | 0.080 | **0.416** | 0.516 | 0.456 | 8876 | 0.87 | 0.00 | 0.237 / 0.520 / 0.393 |
| fds8_val_8968356 | fastestdet_s8 | 234,058 | 60 | 0.058 | **0.058** | 0.153 | 0.062 | 33381 | 0.46 | 0.17 | 0.045 / 0.106 / 0.025 |
| fds8_val_8968356 (s1.5) | fastestdet_s8 | 234,058 | 60 | 0.058 | **0.318** | 0.541 | 0.094 | 74880 | 0.88 | 0.00 | 0.049 / 0.375 / 0.356 |

Observations:
- Scale 1.0: everything is poor (AP50 <= 0.086); the smallest backbone (cn050) is best among CenterNets, so capacity is not the limit.
- Inference scale 1.5 helps every model a lot (cn050 0.086 -> 0.232, FastestDet 0.080 -> 0.416): targets are tiny, upscaling matters.
- Best on this fold: FastestDet stride 16 at scale 1.5 (AP50 0.416, detection rate 0.52, precision 0.46) - but it has 234K params
  vs 80K and many false alarms/min (8876). Best CenterNet: cn050 at 1.5 (AP50 0.232, precision 0.59, 1999 FA/min).
- FastestDet stride 8 gives higher recall but very low precision (0.06-0.09) at thr 0.3: threshold not tuned, so precision is not comparable yet.
- Caveat: only 29 validation frames; false alarms/min are inflated by unlabeled/ambiguous tiny vehicles and the fixed threshold 0.3.

### 10.1 Score-threshold tuning, 200-400 m fold (`scripts/tune_thresholds.py`, `runs/thr_200_400m.md/.json`)
One inference pass per checkpoint/scale (predictions kept from score 0.05), then thresholds 0.05-0.8 scored; the threshold with
the best F1 (detection rate vs precision) is chosen. AP50 is threshold-independent (tiny differences vs section 10 come from the
0.05 score floor). **Tuned on the same 29 frames it is reported on, so optimistic; take the thresholds, not the numbers,
to the test run and do not retune there.** Re-run with `--fold 0_200` when the 0-200 m fold finishes.

| model | scale | AP50 | thr (default 0.3): det rate / precision / F1 / FA per min | **best-F1 thr** | det rate | precision | F1 | false alarms/min | tracks detected | TTFD median, s |
|---|---|---|---|---|---|---|---|---|---|---|
| cn050 | 1.0 | 0.084 | 0.070 / 0.411 / 0.119 / 1440 | **0.15** | 0.176 | 0.172 | 0.174 | 12228 | 0.44 | 0.17 |
| cn050 | 1.5 | 0.230 | 0.200 / 0.590 / 0.299 / 1999 | **0.25** | 0.243 | 0.462 | 0.318 | 4072 | 0.45 | 0.17 |
| cn075 | 1.0 | 0.068 | 0.060 / 0.324 / 0.102 / 1812 | **0.15** | 0.174 | 0.161 | 0.167 | 13047 | 0.51 | 0.17 |
| cn075 | 1.5 | 0.225 | 0.214 / 0.529 / 0.305 / 2756 | **0.25** | 0.237 | 0.430 | 0.305 | 4531 | 0.46 | 0.17 |
| cn100 | 1.0 | 0.058 | 0.062 / 0.294 / 0.102 / 2148 | **0.2** | 0.127 | 0.178 | 0.148 | 8441 | 0.37 | 0.17 |
| cn100 | 1.5 | 0.157 | 0.232 / 0.395 / 0.292 / 5114 | **0.3** | 0.232 | 0.395 | 0.292 | 5114 | 0.48 | 0.00 |
| fd | 1.0 | 0.080 | 0.131 / 0.290 / 0.180 / 4618 | **0.25** | 0.140 | 0.269 | 0.184 | 5512 | 0.46 | 0.17 |
| fd | 1.5 | 0.415 | 0.516 / 0.456 / 0.484 / 8876 | **0.5** | 0.463 | 0.577 | 0.514 | 4903 | 0.81 | 0.00 |
| fds8 | 1.0 | 0.058 | 0.153 / 0.062 / 0.088 / 33381 | **0.7** | 0.108 | 0.240 | 0.149 | 4916 | 0.28 | 0.17 |
| fds8 | 1.5 | 0.318 | 0.541 / 0.094 / 0.161 / 74880 | **0.8** | 0.366 | 0.504 | 0.424 | 5189 | 0.66 | 0.00 |

- Best thresholds differ strongly per model: CenterNets 0.15-0.3, FastestDet 0.25 (scale 1.0) / 0.5 (1.5), FastestDet stride 8 0.7-0.8
  (its objectness scores are inflated: the default 0.3 gave precision 0.06-0.09). The default 0.3 was unfair to FastestDet.
- With tuned thresholds FastestDet scale 1.5 is still best (F1 0.514, detection rate 0.46, precision 0.58, 4903 FA/min), stride 8 is second
  (F1 0.424), then cn050 (F1 0.318, 80K params). F1 is only one operating point: if detection rate matters more than
  false alarms, choose a lower threshold from the sweep (`runs/thr_200_400m.json` has every threshold).
- False alarms/min stay in the thousands for every model: the 29 validation frames contain many vehicles too small to label reliably.

## 11. Results: 0-200 m fold (validation video 8457857, 102 frames)
Train: 3405804 + 5382494 + 8968356 (29 completed frames). Same protocol as section 10 (60 epochs, default thr 0.3, scale 1.0 and 1.5
re-evaluation). Not threshold-tuned yet (`python scripts/tune_thresholds.py --fold 0_200 --out runs/thr_0_200m`). Saved: `runs/summary_0_200m.md`.

| run | model | params | epochs done | best val AP50 (training) | **AP50 (best.pt)** | detection rate | precision | false alarms/min | tracks detected | TTFD median, s | AP50 by size: >=28 / 14-28 / <14 px |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cn050_val_8457857 | centernet | 80,461 | 60 | 0.118 | **0.118** | 0.244 | 0.297 | 5287 | 0.68 | 0.17 | 0.041 / 0.269 / 0.033 |
| cn050_val_8457857 (s1.5) | centernet | 80,461 | 60 | 0.118 | **0.105** | 0.192 | 0.223 | 6116 | 0.57 | 0.00 | 0.017 / 0.289 / 0.019 |
| cn075_val_8457857 | centernet | 137,917 | 60 | 0.324 | **0.324** | 0.342 | 0.541 | 2647 | 0.66 | 0.00 | 0.217 / 0.538 / 0.002 |
| cn075_val_8457857 (s1.5) | centernet | 137,917 | 60 | 0.324 | **0.282** | 0.315 | 0.532 | 2534 | 0.59 | 0.00 | 0.140 / 0.573 / 0.007 |
| cn100_val_8457857 | centernet | 196,573 | 60 | 0.287 | **0.287** | 0.371 | 0.497 | 3424 | 0.74 | 0.00 | 0.246 / 0.430 / 0.012 |
| cn100_val_8457857 (s1.5) | centernet | 196,573 | 60 | 0.287 | **0.222** | 0.245 | 0.488 | 2358 | 0.61 | 0.00 | 0.116 / 0.505 / 0.000 |
| fd_val_8457857 | fastestdet | 234,058 | 60 | 0.602 | **0.602** | 0.682 | 0.427 | 8358 | 0.93 | 0.00 | 0.504 / 0.820 / 0.111 |
| fd_val_8457857 (s1.5) | fastestdet | 234,058 | 60 | 0.602 | **0.583** | 0.704 | 0.319 | 13744 | 0.94 | 0.00 | 0.435 / 0.866 / 0.157 |
| fds8_val_8457857 | fastestdet_s8 | 234,058 | 60 | 0.655 | **0.655** | 0.780 | 0.314 | 15625 | 0.96 | 0.00 | 0.531 / 0.870 / 0.024 |
| fds8_val_8457857 (s1.5) | fastestdet_s8 | 234,058 | 60 | 0.655 | **0.576** | 0.750 | 0.234 | 22454 | 0.96 | 0.00 | 0.428 / 0.867 / 0.509 |

- FastestDet is far ahead of the CenterNets on this fold (AP50 0.58-0.66 vs 0.11-0.32); stride 8 is best (0.655 at scale 1.0).
- Scale 1.5 does not help here (vehicles are larger): every model is equal or worse at 1.5, the opposite of the 200-400 m fold.
- CenterNets miss vehicles >= 28 px (AP50 0.04-0.25 vs 0.50-0.53 for FastestDet) - cause not investigated yet.
- cn050 (80K) is clearly weakest; cn075/cn100 are close.

### 11.1 Score-threshold tuning, 0-200 m fold (`scripts/tune_thresholds.py --fold 0_200`, `runs/thr_0_200m.md/.json`)
Same method as 10.1 (best F1 over thresholds 0.05-0.8, predictions kept from score 0.05). Tuned on the same 102 frames it is reported
on, so optimistic; use the thresholds unchanged on the test set. `configs/camera.json` was not changed (user decision).

| model | scale | AP50 | thr (default 0.3): det rate / precision / F1 / FA per min | **best-F1 thr** | det rate | precision | F1 | false alarms/min | tracks detected | TTFD median, s |
|---|---|---|---|---|---|---|---|---|---|---|
| cn050 | 1.0 | 0.117 | 0.244 / 0.297 / 0.268 / 5287 | **0.3** | 0.244 | 0.297 | 0.268 | 5287 | 0.68 | 0.17 |
| cn050 | 1.5 | 0.105 | 0.192 / 0.223 / 0.207 / 6116 | **0.35** | 0.179 | 0.267 | 0.215 | 4507 | 0.54 | 0.17 |
| cn075 | 1.0 | 0.318 | 0.342 / 0.541 / 0.419 / 2647 | **0.25** | 0.384 | 0.481 | 0.427 | 3794 | 0.69 | 0.00 |
| cn075 | 1.5 | 0.280 | 0.315 / 0.532 / 0.396 / 2534 | **0.25** | 0.356 | 0.459 | 0.401 | 3836 | 0.64 | 0.00 |
| cn100 | 1.0 | 0.286 | 0.371 / 0.497 / 0.425 / 3424 | **0.3** | 0.371 | 0.497 | 0.425 | 3424 | 0.74 | 0.00 |
| cn100 | 1.5 | 0.221 | 0.245 / 0.488 / 0.327 / 2358 | **0.25** | 0.275 | 0.420 | 0.333 | 3469 | 0.65 | 0.00 |
| fd | 1.0 | 0.602 | 0.682 / 0.427 / 0.525 / 8358 | **0.6** | 0.533 | 0.769 | 0.630 | 1468 | 0.80 | 0.00 |
| fd | 1.5 | 0.583 | 0.704 / 0.319 / 0.439 / 13744 | **0.6** | 0.535 | 0.693 | 0.604 | 2171 | 0.80 | 0.00 |
| fds8 | 1.0 | 0.655 | 0.780 / 0.314 / 0.447 / 15625 | **0.7** | 0.567 | 0.774 | 0.655 | 1514 | 0.80 | 0.00 |
| fds8 | 1.5 | 0.576 | 0.750 / 0.234 / 0.357 / 22454 | **0.7** | 0.501 | 0.722 | 0.591 | 1765 | 0.77 | 0.00 |

- Best thresholds: CenterNets 0.25-0.35 (close to the default 0.3), FastestDet 0.6, FastestDet stride 8 0.7 (inflated objectness scores,
  as on the 200-400 m fold).
- Tuned best: FastestDet stride 8 at scale 1.0 (F1 0.655, detection rate 0.57, precision 0.77, 1514 FA/min), then FastestDet
  stride 16 at 1.0 (F1 0.630, 1468 FA/min). Best CenterNet: cn100/cn075 at 1.0 (F1 0.43).
- Tuning cuts false alarms/min by 5-10x for FastestDet (e.g. 8358 -> 1468) at a lower detection rate (0.68 -> 0.53).
- Across both folds the stride-16/stride-8 FastestDet thresholds differ (0.5-0.6 vs 0.7-0.8), so a single threshold per model for the
  final run needs a decision: average of the two folds, or the one for the distance range that matters most.

### 11.2 Decision: one threshold per model = average of the two folds' best-F1 thresholds
(user decision). Best thresholds from 10.1 (200-400 m fold) and 11.1 (0-200 m fold); the threshold depends on the inference scale.
Use unchanged on the test set; do not retune there. The last column is a check (threshold maximising the mean F1 over both folds).

| model | scale | best thr 200-400 m | best thr 0-200 m | **average (use)** | check: max mean-F1 thr |
|---|---|---|---|---|---|
| cn050 | 1.0 | 0.15 | 0.30 | **0.225** | 0.20 |
| cn050 | 1.5 | 0.25 | 0.35 | **0.30** | 0.25 |
| cn075 | 1.0 | 0.15 | 0.25 | **0.20** | 0.20 |
| cn075 | 1.5 | 0.25 | 0.25 | **0.25** | 0.25 |
| cn100 | 1.0 | 0.20 | 0.30 | **0.25** | 0.25 |
| cn100 | 1.5 | 0.30 | 0.25 | **0.275** | 0.30 |
| fastestdet | 1.0 | 0.25 | 0.60 | **0.425** | 0.50 |
| fastestdet | 1.5 | 0.50 | 0.60 | **0.55** | 0.60 |
| fastestdet_s8 | 1.0 | 0.70 | 0.70 | **0.70** | 0.70 |
| fastestdet_s8 | 1.5 | 0.80 | 0.70 | **0.75** | 0.70 |

**Decision (user): final run at inference scale 1.0**, with the scale-1.0 thresholds above (cn050 0.225, cn075 0.20, cn100 0.25,
fastestdet 0.425, fastestdet_s8 0.70). **Note: scale 1.5 is better at far distances** - on the 200-400 m fold (8968356; vehicles mostly
200-400 m and beyond) AP50 rises for every model (e.g. fastestdet 0.080 -> 0.416, cn050 0.086 -> 0.232); on the 0-200 m fold scale 1.0 is
equal or better. If long range matters most, report scale 1.5 (thresholds in the table) next to the scale-1.0 final result.
`configs/experiment.yaml`: `scale` stays 1.0 and `thr` per model was set to these values (centernet = cn050; cn075/cn100 via `--thr`).
Side effect: the validation printed during training now uses these thresholds, so its P/R differ from older logs (AP50 is unaffected).

### 11.3 Decision: final model = FastestDet (stride 16, 234,058 params)
(user decision) The final model is **FastestDet**, chosen by AP50 on the two validation folds (AP50 is threshold-free, so the
choice does not depend on the tuned thresholds). Numbers from sections 10 and 11:

| model | AP50 0-200 m, scale 1.0 | AP50 0-200 m, scale 1.5 | AP50 200-400 m, scale 1.0 | AP50 200-400 m, scale 1.5 |
|---|---|---|---|---|
| best CenterNet (cn050 / cn075 / cn100) | 0.324 (cn075) | 0.282 (cn075) | 0.086 (cn050) | 0.232 (cn050) |
| **fastestdet (stride 16)** | **0.602** | 0.583 | **0.080** | **0.416** |
| fastestdet_s8 | 0.655 | 0.576 | 0.058 | 0.318 |

- FastestDet is far ahead of every CenterNet on the 0-200 m fold (0.58-0.60 vs <= 0.32) and clearly ahead at scale 1.5 on the
  200-400 m fold (0.416 vs 0.232). At scale 1.0 on 200-400 m all models are poor (AP50 <= 0.086) and the CenterNets are about equal.
- The stride-8 variant has the best single number (0.655, 0-200 m, scale 1.0) but is worse on 200-400 m (0.058 / 0.318 vs 0.080 / 0.416)
  and needs a very high threshold (0.70) because its objectness scores are inflated; it is a modified architecture. Not chosen.
- Parameters: 234K, below the 500K limit. Final training: `scripts/run_final_fastestdet.sh` (all train videos, 60 epochs, no validation),
  one test run at thr 0.425, scale 1.0 (section 11.2).
- Caveat: validation sets are small (29 and 102 frames) and video 8968356 has incomplete labels (section 6), so the AP50 differences
  between close models are not strong evidence; the gap to the CenterNets is large enough to hold.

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
| fd_val_8457857 | 1.0 | 74 | 0-200m | 2128 | 0.603 | 0.682 | 0.410 | 7366 |
| fd_val_8457857 | 1.0 | 74 | 200-400m | 463 | 0.630 | 0.680 | 0.529 | 992 |
| fd_val_8457857 | 1.5 | 74 | 0-200m | 2128 | 0.577 | 0.706 | 0.304 | 12134 |
| fd_val_8457857 | 1.5 | 74 | 200-400m | 463 | 0.633 | 0.695 | 0.414 | 1609 |
| fds8_val_8457857 | 1.0 | 74 | 0-200m | 2128 | 0.655 | 0.780 | 0.299 | 13712 |
| fds8_val_8457857 | 1.0 | 74 | 200-400m | 463 | 0.673 | 0.784 | 0.401 | 1913 |
| fds8_val_8457857 | 1.5 | 74 | 0-200m | 2128 | 0.566 | 0.746 | 0.223 | 19581 |
| fds8_val_8457857 | 1.5 | 74 | 200-400m | 463 | 0.638 | 0.767 | 0.304 | 2873 |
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
| fd_val_8968356 | 1.0 | 74 | 200-400m | 839 | 0.111 | 0.168 | 0.338 | 3426 |
| fd_val_8968356 | 1.0 | 74 | >400m | 322 | 0.012 | 0.034 | 0.103 | 1192 |
| fd_val_8968356 | 1.5 | 74 | 200-400m | 839 | 0.496 | 0.574 | 0.506 | 5847 |
| fd_val_8968356 | 1.5 | 74 | >400m | 322 | 0.238 | 0.363 | 0.324 | 3029 |
| fds8_val_8968356 | 1.0 | 74 | 200-400m | 839 | 0.086 | 0.201 | 0.080 | 24083 |
| fds8_val_8968356 | 1.0 | 74 | >400m | 322 | 0.002 | 0.028 | 0.012 | 9298 |
| fds8_val_8968356 | 1.5 | 74 | 200-400m | 839 | 0.373 | 0.590 | 0.111 | 49097 |
| fds8_val_8968356 | 1.5 | 74 | >400m | 322 | 0.172 | 0.413 | 0.060 | 25783 |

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
| 13722963 (portrait 1080x1920, oblique) | 184 | 490 | **0.670** | 0.982 | 0.088 | 9759 | 1.00 (13 tracks) | 0.00 |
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
