# Drone highway vehicle detection

Single-class (`vehicle`) detector for drone video, with fewer than 500,000 parameters.
Pipeline: extract frames -> pseudo-label -> correct in CVAT -> train -> evaluate.
Full task conditions, decisions and numbers are in [docs/notes.md](docs/notes.md).

**Final model:** FastestDet (234,058 params), fine-tuned from COCO weights on all 4 train videos for 15 epochs,
tiled inference, thr 0.425, scale 1.0. Test (2 videos, 242 frames, 2097 vehicles): **AP50 0.231**, detection rate 0.397,
precision 0.126 (AP 0.351 at IoU 0.3). Near vehicles are found well, vehicles under 14 px are not found at all.
[Final weights (Google Drive)](https://drive.google.com/file/d/1jOklnOHzWiSXP_mX1QCJ2oPwwJqud1NW/view?usp=sharing).

## Setup

Requires Windows 10 (or Linux), Python 3.11 and an NVIDIA GPU (developed on a GTX 1650 4 GB).
Run everything from the project root with the venv active.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt    # pinned versions; includes the CUDA 12.4 build of torch
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

## Data

`data/` and `weights/` are not in git.
**Download the data from [Google Drive](https://drive.google.com/drive/folders/1upZCcRk1DS7qsedzgVRtfPms4m5mNxXq?usp=sharing)**
and put its folders into `data/`: `train` and `test` (videos), `images` (extracted frames), `labels_v3` (pseudo-labels),
`labels_cvat` (manually corrected labels, used for training and evaluation) and `test_predictions` (annotated test frames).
With them you can skip frame extraction and labelling and go straight to Training.
Otherwise put the videos in place and extract frames:

```
data/train/*.mp4          4 training videos
data/test/*.mp4           2 test videos
data/images/{train,test}  extracted frames (6 fps)
weights/                  yolov8x.pt, rtdetr-l.pt (for the auto-labelers), fastestdet_coco.pth (init)
runs/                     training and evaluation outputs
```

```
python scripts/extract_frames.py                              # 6 fps, all splits
python scripts/extract_frames.py --fps 3 --splits train
```

| split | video | view (decided by script) | frames | role |
|---|---|---|---|---|
| train | 3405804-hd_1920_1080_30fps | top-down | 147 | train (labels incomplete, kept by decision) |
| train | 5382494-hd_1920_1080_24fps | oblique | 188 | train |
| train | 8457857-hd_1920_1080_24fps | top-down | 102 | train; validation video for the 0-200 m fold |
| train | 8968356-hd_1920_1080_30fps | oblique, longest range | 116 (29 fully labelled) | train; validation video for the 200-400 m fold |
| test | 13722963_1080_1920_30fps | oblique, portrait 1080x1920, close range | 184 | test |
| test | 2836001-hd_1920_1080_24fps | oblique, highway, long range (file is 1280 px wide) | 58 | test (added to cover 200-400 m) |

Splits are always by video, never by frame.
Extraction at 6 fps because neighbouring frames are very similar and carry little new information for training; more
variety is better obtained with augmentation.

## Labels

Pseudo-labels from a YOLOv8x + RT-DETR-L ensemble (SAHI tiling, flip TTA, WBF fusion), then corrected by hand in CVAT.
Final labels live in `data/labels_cvat/{train,test}` and are what training and evaluation read.

```
python scripts/auto_label_ensemble.py --splits test --limit 5 --out labels_v3_try   # quick trial
python scripts/auto_label_ensemble.py --out labels_v3                              # all frames -> data/labels_v3
python scripts/make_cvat_package.py --labels labels_v3 --split test                # one CVAT package per video
python scripts/make_cvat_package.py --labels labels_v3 --split train
python scripts/from_cvat_export.py export_A.zip export_B.zip --split test          # CVAT "YOLO 1.1" export -> data/labels_cvat/test
python scripts/compare_labels.py --old labels_v3 --new labels_cvat --split test --video 2836001   # labeler quality
```

(`scripts/auto_label.py` is the simpler YOLOv8x-only labeler; `scripts/make_candidates.py` adds extra candidates for videos
the labelers miss, e.g. 8968356.)

**Why this labeler.** Vehicles are 10-40 px in a 1920x1080 frame; YOLOv8x resizes the frame to 640 px, which shrinks them to
3-13 px, so a single plain pass finds almost nothing.
- **SAHI tiling** (320 px tiles, 25% overlap) runs the detector on crops at full resolution.
- **Two different models** (YOLOv8x is a CNN, RT-DETR-L a transformer) make different mistakes.
- **Flip TTA** gives each model a second, partly independent view of the frame.
- **WBF fusion** of the 4 prediction sets keeps a box only if at least 2 of the 4 passes agree, and averages the box position.

SAHI + YOLOv8x alone (first version) missed many vehicles; the ensemble gave much better recall in a trial.
The output is a starting point, not the final label.

**What I corrected in CVAT (run with Docker).** All 6 videos (553 train + 242 test frames were pseudo-labelled; 466 train + 242 test
frames are in `data/labels_cvat`). The test videos were corrected first and fully, because honest metrics need ground truth
that is not just agreement with the labeler. The train videos were corrected less carefully, since it is time consuming;
most of the work there was deleting false boxes. Pseudo-labels judged against my corrected labels (IoU >= 0.5):

| video | frames | pseudo boxes | corrected boxes | precision | recall |
|---|---|---|---|---|---|
| 3405804 (train) | 147 | 3665 | 3478 | 0.93 | 0.98 |
| 5382494 (train) | 188 | 1510 | 1226 | 0.80 | 0.99 |
| 8457857 (train) | 102 | 2705 | 2591 | 0.96 | 1.00 |
| 8968356 (train, old labels, before my full relabel) | 29 | - | 1161 (full labels) | - | old labels held only 32% of them |
| **all train** | | 9401 | 8775 | **0.92** | **0.99** |
| 13722963 (test) | 184 | 546 | 490 | 0.83 | 0.93 |
| 2836001 (test) | 58 | 1007 | 1607 | 0.88 | 0.55 |

The labeler is good on large vehicles (misses 7% of >= 28 px, but ~18% of its large boxes are false: merged neighbours,
shadows, lamps) and almost blind to tiny ones (misses 97% of vehicles < 14 px on the test videos). High recall on train only
shows that labeler and I share the same blind spot, so train labels are *not* guaranteed complete.

*8968356.* This is the train video with the largest distance to the objects. After pseudo-labelling most small cars were
missing (YOLOv8x finds 0 vehicles on its motorway even at 3-4x zoom, conf 0.05). I labelled **29 frames (every 4th) by hand,
fully (1161 boxes, ~40 per frame)**, because I use this video as a validation video: with incomplete labels correct detections
count as false positives and the metrics are unreliable. Its other 87 frames are not used.

**How much I changed** (`python scripts/count_label_edits.py`; 8968356: only its 29 corrected frames):

| video | pseudo boxes | corrected boxes | deleted | added | modified |
|---|---|---|---|---|---|
| 3405804 (train) | 3665 | 3478 | 260 | 73 | 5 |
| 5382494 (train) | 1510 | 1226 | 299 | 15 | 11 |
| 8457857 (train) | 2705 | 2591 | 116 | 2 | 25 |
| 8968356 (train, 29 frames) | 393 | 1161 | 21 | 789 | 26 |
| 13722963 (test) | 546 | 490 | 92 | 36 | 11 |
| 2836001 (test) | 1007 | 1607 | 124 | 724 | 497 |
| **total** | 9826 | 10553 | **912** | **1639** | 575 |

2551 boxes deleted or added in total. On the train videos I mostly deleted false boxes; on 8968356 and 2836001 (small far cars) I mostly added
missed ones. 497 of the 575 modified boxes are on 2836001.

*Box tightness.* While correcting I drew boxes tighter around cars the model had already found. It matters for the results below: on small far vehicles the trained model draws wider boxes
than my labels, which turns many correct detections into both a false positive and a miss at IoU 0.5.

*To improve:* complete 3405804 and the remaining 8968356 frames.

## Training

Model and defaults come from `configs/experiment.yaml`; command-line flags override it.
Models: `fastestdet` (final, 234K params) and `centernet` (80K params, backbones `cn050/cn075/cn100`).
The parameter limit is asserted in `detector/train.py`. Splits are always by video.

```
python -m detector.train --overfit 20 --epochs 40                         # sanity check, loss should fall
python -m detector.train --val 8457857-hd_1920_1080_24fps                 # validation fold, 0-200 m
python -m detector.train --val 8968356-hd_1920_1080_30fps                 # validation fold, 200-400 m
bash scripts/run_backbone_comparison.sh                                   # CenterNet backbones, 200-400 m fold
bash scripts/run_fastestdet_val.sh                                        # FastestDet on the same fold
bash scripts/run_fold_0_200m.sh                                           # all models, 0-200 m fold
bash scripts/run_final_fastestdet_ep15.sh                                 # final: all train videos, 15 epochs, then test
```

**Models.** Hard constraint: < 500,000 parameters. Candidates were FastestDet and YOLO-FastestV2 (both ~0.25M params, a single
stride-16 head), and a custom CenterNet-style detector. Pruning YOLO below 500K was discarded: it would need training from
scratch and there are only 553 frames. Two models were trained and compared under identical conditions (same frames, labels,
folds, tiled inference, metrics): **CenterNet**, because its stride-4 head suits tiny cars, and
**FastestDet** as the baseline. Both use pretrained weights: CenterNet an ImageNet backbone (timm), FastestDet COCO weights.

| model | architecture changes | params |
|---|---|---|
| CenterNet `cn050` | timm `mobilenetv3_small_050`, cut at stride 16 (unused stride-32 stages removed: 277,061 -> 80,461), light FPN 32 ch, heatmap + size + offset heads at stride 4 | 80,461 (16% of limit) |
| CenterNet `cn075` / `cn100` | same, wider backbone | 137,917 / 196,573 |
| **FastestDet** (final) | re-implementation of dog-qiuqiu/FastestDet; class branch removed (1 class), several loss fixes (see `detector/fastestdet.py` docstring); all other weights load from the COCO checkpoint | 234,058 (upstream 244,490) |
| FastestDet stride 8 (not chosen) | same layers, finer output grid | 234,058 |

**Validation.** Two runs, each trains on 3 train videos and validates on the 4th, because the videos have different distances:
**8457857** (0-200 m; train on 3405804 + 5382494 + 8968356) and **8968356** (200-400 m, 29 trusted frames; train on 3405804 +
5382494 + 8457857). These runs are for choosing the model, threshold and epochs. The final model trains on all 4 videos.

**Settings** (`configs/experiment.yaml`): random 512x512 crops from full frames (100 steps/epoch, batch 16), AdamW (weight decay 1e-4)
with a one-cycle LR schedule, 60 epochs, max LR 1e-3 (FastestDet) / 2e-3 (CenterNet). 

Loss: CenterNet = focal loss on the heatmap +
0.1 x L1 size + L1 offset; FastestDet = IoU-aware objectness + SIoU box loss (as upstream, class term dropped). 

Augmentation: 70% of the crops
are centred on a labelled vehicle, random scale 0.6-1.5, horizontal flip, brightness/contrast jitter, Gaussian blur (30%), JPEG
compression artefacts (30%). 

Sanity check: CenterNet overfits 20 frames to AP50 0.97.

**Was training stable?** The training loss falls steadily (FastestDet 0-200 m fold: 3.28 at epoch 1 -> 2.04 at epoch 5 -> 1.21 at epoch 60), but
validation does not follow it. Validation AP50 of FastestDet, checked every 5 epochs:

| epoch | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 55 | 60 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-200 m fold (8457857) | **0.602** | 0.533 | 0.519 | 0.543 | 0.496 | 0.541 | 0.538 | 0.493 | 0.548 | 0.539 | 0.533 | 0.542 |
| 200-400 m fold (8968356) | 0.018 | 0.046 | 0.020 | 0.027 | 0.018 | 0.036 | 0.072 | 0.055 | 0.043 | 0.079 | 0.065 | **0.080** |

On the 0-200 m fold AP50 peaks at epoch 5 and stays ~0.05 lower afterwards (overfitting to the 3 train videos). On the 200-400 m fold it is very
noisy (0.02-0.08) and only creeps up. So the best epoch differs per fold, which is why the final run was shortened to 15 epochs (see Results).

**Model choice.** The model was chosen by **AP50 on both validation folds** (threshold-free, so it does not depend on tuning):

| model | AP50 0-200 m, scale 1.0 | 0-200 m, scale 1.5 | AP50 200-400 m, scale 1.0 | 200-400 m, scale 1.5 |
|---|---|---|---|---|
| cn050 (80K) | 0.118 | 0.105 | 0.086 | 0.232 |
| cn075 (138K) | 0.324 | 0.282 | 0.069 | 0.226 |
| cn100 (197K) | 0.287 | 0.222 | 0.058 | 0.157 |
| **fastestdet (234K)** | **0.602** | 0.583 | **0.080** | **0.416** |
| fastestdet_s8 (234K, finer grid) | 0.655 | 0.576 | 0.058 | 0.318 |

FastestDet is far ahead of every CenterNet (0.60 vs <= 0.32 on 0-200 m; 0.416 vs 0.232 at scale 1.5 on 200-400 m). The stride-8 variant has the
best single number but is worse at 200-400 m, needs a very high threshold (0.7) and is not the published architecture. Capacity is not the
limit for CenterNet (the smallest backbone is best on 200-400 m). **Scale 1.5** (upscaling the frame before tiling) helps every model on the
200-400 m fold (FastestDet 0.080 -> 0.416: the vehicles are tiny) and is equal or worse on the 0-200 m fold (vehicles already large).
Caveat: the validation sets are small (29 and 102 frames) and 8968356 is only partly labelled, so close models are not clearly separable.

**Threshold tuning** (`scripts/tune_thresholds.py`): predictions are kept from score 0.05 and thresholds 0.05-0.8 are scored; the threshold with the best F1
(detection rate vs precision) is picked per fold. Decision: **one threshold per model = average of the two folds**, final run at scale 1.0.
FastestDet rows (all rows: `docs/notes.md` 10.1, 11.1, 11.2):

| model | scale | best thr 200-400 m | best thr 0-200 m | **used** | F1 at best thr 200-400 m | F1 at best thr 0-200 m |
|---|---|---|---|---|---|---|
| fastestdet | 1.0 | 0.25 | 0.60 | **0.425** | 0.184 | 0.630 |
| fastestdet | 1.5 | 0.50 | 0.60 | 0.55 | 0.514 | 0.604 |

Tuning cut false alarms/min by 5-10x on the 0-200 m fold (FastestDet: 8358 -> 1468) at a lower detection rate (0.68 -> 0.53).
The thresholds were tuned on the same frames they are reported on, so those numbers are optimistic; only the thresholds go to the test.

*To improve:* more and longer-range training data, validation on a fully labelled long-range video, tune LR/loss weights.

## Eval setup

Metrics (in priority order): mAP@0.5, detection rate, precision, false alarms per minute, time to first detection.
Each is reported overall and by distance (0-200 m, 200-400 m, >400 m).
Distance is estimated from box size; camera/FOV assumptions are in `configs/camera.json`.
Inference is tiled (640 px, 25% overlap). Thresholds are tuned on validation folds only; **run the test split once.**

```
python -m detector.evaluate --model fastestdet --weights runs/<run>/best.pt --split train --video 8968356-hd_1920_1080_30fps   # validation video
python -m detector.evaluate --model fastestdet --weights runs/<run>/last.pt --split test --thr 0.425 --scale 1.0 --tile 640     # final test run
python scripts/tune_thresholds.py --fold 200_400 --out runs/thr_200_400m                                                      # best-F1 threshold per fold
python scripts/tune_thresholds.py --fold 0_200 --out runs/thr_0_200m
```

Useful flags: `--scale` (upscale before tiling, for small cars), `--tile`, `--thr`, `--fps`, `--video`, `--tag`.

**Final weights** (`fastestdet_final_ep15`, 15 epochs, 1 MB): [download from Google Drive](https://drive.google.com/file/d/1jOklnOHzWiSXP_mX1QCJ2oPwwJqud1NW/view?usp=sharing).
Save the file as `runs/fastestdet_final_ep15/last.pt` (`runs/` is not in git) and run the final test command above with
`--weights runs/fastestdet_final_ep15/last.pt`.

**Why tiled inference (640 px, 25% overlap).** Vehicles are only 10-40 px wide, so
shrinking the whole frame to the network input size would shrink them to a few pixels; tiles keep their pixels. The overlap
makes sure a vehicle cut by one tile edge is whole in the next tile. The same idea as SAHI in the labeler. Cost: many forward passes per frame.

**Metrics.** **AP50** (single class, IoU >= 0.5) is the main metric: it needs no threshold and balances recall and precision, which I consider equally
important for this task. Detection rate = TP/(TP+FN), precision = TP/(TP+FP), false alarms/min = FP x 60 x fps / frames
(frames are 6 fps), time to first detection per ground-truth track (tracks come from greedy nearest-centre matching of GT boxes).
Report code: `detector/report.py`.

**Distances.** No camera metadata or FOV is available for any video, so distances are estimated with a pinhole model:
`f_px = (long image side / 2) / tan(FOV / 2)` and `d = f_px x 4.5 m / box size in px` (longer box side = a 4.5 m car).
**Assumptions:** FOV 74 deg along the longer side (sensitivity table at 60 / 90 deg is in every report), reference car 4.5 m
(trucks/buses are under-estimated, motorcycles over-estimated). A wrong FOV moves all bins.
Per video (`configs/camera.json`, `view: auto`):
- **oblique** videos (size grows with image row: R2 >= 0.25 and size ratio >= 1.5): the distance comes from a robust linear fit of box size vs image row, using the video's own GT boxes;
- **top-down** videos (3405804, 8457857): one distance per video from the median box size, with `time_window_s: 2` (median within +-2 s of each frame) because the drone height changes (59-119 m and 47-210 m).

The distance fit uses the GT boxes of the video itself, so wrong or missing labels give wrong distances.

**Protocol.** The final model is trained  on all 4 train videos and evaluated on the 2 test videos. The task requires metrics for both 0-200 m
and 200-400 m, so I added video **2836001** (about 200-400 m to the objects) to the initial test set. The test labels are fully corrected by hand.

## Results

Compare runs and diagnose the test result:

```
python scripts/summarize_runs.py cn050_val_8968356 cn075_val_8968356 cn100_val_8968356 fd_val_8968356   # comparison table
python scripts/summarize_distance.py                                                                    # distance-bin tables
python scripts/rescore_iou.py --weights runs/fastestdet_final_ep15/last.pt --thr 0.425 --ious 0.5 0.3    # localisation diagnostic
python scripts/compare_box_sizes.py                                                                     # predicted vs labelled box size
python scripts/visualize_predictions.py                                                                 # draw predictions on frames
```

**Final model:** FastestDet, 15 epochs, thr 0.425, scale 1.0, IoU 0.5, on the 242 test frames (2097 GT vehicles). Trained on all 4 train videos.

| test set | AP50 | detection rate | precision | false alarms/min | TTFD median, s |
|---|---|---|---|---|---|
| both videos | **0.231** | 0.397 | 0.126 | 8576 | 0.00 |
| 13722963 (490 GT, close, large vehicles) | 0.670 | 0.982 | 0.088 | 9759 | 0.00 |
| 2836001 (1607 GT, dense, far) | 0.132 | 0.219 | 0.312 | 4823 | 0.50 |

(per-video AP cannot be averaged into the overall AP: AP is computed over each video's own detections.)

By estimated distance (FOV 74 deg) and  overall:

| range | GT | AP50 | detection rate | precision |
|---|---|---|---|---|
| 0-200 m | 714 | 0.560 | 0.861 | 0.107 |
| 200-400 m | 775 | 0.150 | 0.276 | 0.363 |
| >400 m | 608 | 0.001 | 0.007 | 0.015 |

*15 vs 60 epochs, scale 1.0 vs 1.5.*

| setting | AP50 | detection rate | precision | false alarms/min | AP50 0-200 m | AP50 200-400 m | AP50 >400 m |
|---|---|---|---|---|---|---|---|
| 60 epochs, scale 1.0, thr 0.425 | 0.194 | 0.431 | 0.157 | 7216 | 0.406 | **0.220** | 0.004 |
| **15 epochs, scale 1.0, thr 0.425** | **0.231** | 0.397 | 0.126 | 8576 | **0.560** | 0.150 | 0.001 |
| 15 epochs, scale 1.5, thr 0.55 | 0.132 | 0.439 | 0.128 | 9324 | 0.218 | **0.285** | 0.013 |

I chose 15 epochs because on the 0-200 m validation fold AP50 peaks early and then declines (0.602 at epoch 5 vs 0.54 at epoch 60), and the 200-400 m
validation curve is noisy (see Training). The test confirms the near range (0-200 m AP50 0.41 -> 0.56) but not the far range (200-400 m 0.22 -> 0.15), and
detection rate / precision are slightly worse, so the difference is small, the test set has only two videos, and the test set was opened twice (the
15-epoch model is therefore slightly selected). Scale 1.5 behaves as on validation: better at 200-400 m (AP50 0.285, precision 0.52), worse near, so lower overall.
The main result stays at scale 1.0; scale 1.5 is the option if only long range matters.

*Why I also score at IoU 0.3.* On 2836001 many predicted boxes overlap a labelled vehicle but fall just below IoU 0.5, so each counts as a false positive *and* a miss.
`scripts/rescore_iou.py` re-matches the same predictions at IoU 0.3. The standard metric stays IoU 0.5; IoU 0.3 is only a localisation diagnostic.

| model | IoU | AP | detection rate | precision | false alarms/min | AP 0-200 m | AP 200-400 m | AP >400 m |
|---|---|---|---|---|---|---|---|---|
| 15 epochs | 0.5 | 0.231 | 0.397 | 0.126 | 8576 | 0.560 | 0.150 | 0.001 |
| 15 epochs | 0.3 | **0.351** | 0.584 | 0.186 | 7993 | 0.667 | **0.650** | 0.032 |

At IoU 0.3 the 200-400 m range goes from AP 0.15-0.22 to 0.65-0.73 (precision 0.44 -> 0.88 for the 60-epoch model, see `docs/notes.md` 15): those vehicles are mostly found, but with too large boxes.
The model is therefore not as bad as AP50 alone suggests. My expectation is that the localisation of far objects would improve if the camera were closer
(larger objects, less sensitive IoU); this is a hypothesis, I have not tested it.

*Predicted vs labelled box size* (`scripts/compare_box_sizes.py`, `runs/box_size_comparison.md`): predicted boxes are systematically too large on every train video
(about x1.22 in width and height, area x1.5, small centre offset), so this is a model/decoding bias and not only a test-label issue. On 2836001 it is stronger
(width x1.50, height x1.36, area x2.0; x3.7 below 14 px; only 44% of pairs reach IoU 0.5 but 91% reach 0.3). On the top-down video 13722963 the width is right (x1.06)
but the height is only **x0.49**: the model draws half-height boxes (a car split into two partial boxes), so only 38% reach IoU 0.5 (73% at 0.3).

Examples from `data/test_predictions` (green = found GT, yellow = missed GT, red = false positive; annotated frames are in
`data/test_predictions/`, not in git):

<table>
<tr>
<td width="50%"><img src="docs/img/test_2836001_f30.jpg" alt="2836001 frame 30"></td>
<td width="50%"><img src="docs/img/test_2836001_f46.jpg" alt="2836001 frame 46"></td>
</tr>
<tr>
<td><i>2836001, frame 30: 26 GT, 4 found, 22 missed, 13 false positives. Small far cars are missed or boxed too wide.</i></td>
<td><i>2836001, frame 46: 26 GT, 7 found, 19 missed, 12 false positives. Same pattern; trucks are found but boxed too large.</i></td>
</tr>
</table>

<table>
<tr>
<td width="50%"><img src="docs/img/test_13722963_f60.jpg" alt="13722963 frame 60"></td>
<td width="50%"><img src="docs/img/test_13722963_f1181.jpg" alt="13722963 frame 181"></td>
</tr>
<tr>
<td><i>13722963, frame 60: all 4 cars found, but 26 false positives (duplicate half-height boxes on cars, lamps, signs, litter, one huge box on empty road).</i></td>
<td><i>13722963, frame 181: all 4 GT found, 28 false positives (half-height duplicates on cars, traffic barriers, signs, lamps, bus shelter, huge boxes on empty road).</i></td>
</tr>
</table>

Full annotated test clips (same colours, every extracted frame at 6 fps; click to download or play):
- [2836001 (far, dense highway)](docs/videos/2836001-hd_1920_1080_24fps.mp4), 6.4 MB
- [13722963 (close, top-down)](docs/videos/13722963_1080_1920_30fps.mp4), 24 MB

## What next

- Inspect the false positives on test (unlabelled vehicles, duplicates, half-height boxes on the top-down video).
- Fix the box-size bias (calibration factor fitted on validation, merging partial boxes, scale jitter in training).
- Long range: scale 1.5 helps at 200-400 m; <14 px vehicles need higher input resolution or a stride-8 head.
- Explore other architectures that fit the constraint (<500k params), to use the available budget more effectively.
- Complete the labels of 3405804 and the rest of 8968356 (currently 29 frames) and re-validate.

I used Claude Code for writing code, faster exploration of possible detectors, choosing the tool and methods for pseudo-labelling, and the formulas for calculating distances to objects from the FOV.
