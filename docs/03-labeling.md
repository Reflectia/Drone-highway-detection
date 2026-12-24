# Labeling (sections 6)

> Section numbers are project-wide (see [README.md](README.md) for the map); references like "section 11.2" may point to another file.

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
