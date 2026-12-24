# Drone highway vehicle detection

Single-class (`vehicle`) detector for drone video, with fewer than 500,000 parameters.
Pipeline: extract frames -> pseudo-label -> correct in CVAT -> train -> evaluate.
Full task conditions, decisions and numbers are in [docs/README.md](docs/README.md).

**Final model:** FastestDet (234,058 params), fine-tuned from COCO weights on all 4 train videos for 15 epochs,
tiled inference, thr 0.425, scale 1.0. Test (2 videos, 242 frames, 2097 vehicles): **AP50 0.231**, measured before the box-size decode fix, not re-run since (details in [Results](#results)).
Near vehicles are found well, vehicles under 14 px are not found at all.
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
| train | 8457857-hd_1920_1080_24fps | top-down | 102 | train; validation fold 0-200 m |
| train | 8968356-hd_1920_1080_30fps | oblique, longest range | 116 (29 fully labelled) | train; validation fold 200-400 m |
| test | 13722963_1080_1920_30fps | top-down by eye, **script decides oblique** (see Distances), portrait 1080x1920, close range | 184 | test |
| test | 2836001-hd_1920_1080_24fps | oblique, highway, long range (file is 1280 px wide) | 58 | test (added to cover 200-400 m) |

Splits are always by video, never by frame.
Extraction at 6 fps because neighbouring frames are very similar and carry little new information for training; more
variety is better obtained with augmentation.

## Labels

Pseudo-labels from a YOLOv8x + RT-DETR-L ensemble (SAHI tiling, flip TTA, WBF fusion), then corrected by hand in CVAT.
Final labels live in `data/labels_cvat/{train,test}` and are what training and evaluation read.

```
python scripts/auto_label_ensemble.py --out labels_v3                              # all frames -> data/labels_v3
python scripts/make_cvat_package.py --labels labels_v3 --split test                # one CVAT package per video
python scripts/from_cvat_export.py export_A.zip export_B.zip --split test          # CVAT "YOLO 1.1" export -> data/labels_cvat/test
python scripts/compare_labels.py --old labels_v3 --new labels_cvat --split test --video 2836001   # labeler quality
```

**Why this labeler.** Vehicles are 10-40 px in a 1920x1080 frame; YOLOv8x resizes the frame to 640 px, which shrinks them to
3-13 px, so a single plain pass finds almost nothing. SAHI tiling (320 px tiles) fixes the resolution; two different models
(CNN + transformer) with flip TTA give 4 views, and WBF keeps a box only if at least 2 of the 4 agree. SAHI + YOLOv8x alone
missed many vehicles; the ensemble gave much better recall. The output is a starting point, not the final label.
Parameters, voting rule and other scripts (`auto_label.py`, `make_candidates.py`): [`docs/03-labeling.md`](docs/03-labeling.md) 6.1-6.2.

**What I corrected in CVAT (run with Docker).** All 6 videos (553 train + 242 test frames were pseudo-labelled; 466 train + 242 test
frames are in `data/labels_cvat`). The test videos were corrected first and fully, because honest metrics need ground truth
that is not just agreement with the labeler. The train videos were corrected less carefully, since it is time consuming;
most of the work there was deleting false boxes. Pseudo-labels judged against my corrected labels (IoU >= 0.5):

| split | frames | pseudo boxes | corrected boxes | precision | recall |
|---|---|---|---|---|---|
| train | 553 (466 in `labels_cvat`) | 9401 | 8775 | 0.92 | 0.99 |
| test | 242 | 1553 | 2097 | 0.86 | 0.64 |

The labeler is good on large vehicles (misses 7% of >= 28 px, but ~18% of its large boxes are false: merged neighbours,
shadows, lamps) and almost blind to tiny ones (misses 97% of vehicles < 14 px on the test videos). High recall on train only
shows that labeler and I share the same blind spot, so train labels are *not* guaranteed complete.

*8968356* (longest range): the labelers found almost none of its small cars, so I labelled **29 frames (every 4th) fully by hand
(1161 boxes)**. It is a validation video, and with incomplete labels correct detections count as false positives. The other 87 frames are not used.

**How much I changed** (`python scripts/count_label_edits.py`): **912 boxes deleted, 1639 added, 575 modified.** On the train
videos I mostly deleted false boxes; on 8968356 and 2836001 (small far cars) I mostly added missed ones.
Per-video tables: [`docs/03-labeling.md`](docs/03-labeling.md) sections 6.3 and 6.4.

*Box tightness.* While correcting I drew boxes tighter around cars the model had already found. It matters for the results below: on small far vehicles the trained model draws wider boxes
than my labels, which turns many correct detections into both a false positive and a miss at IoU 0.5.

## Training

Model and defaults come from `configs/experiment.yaml`; command-line flags override it.
Models: `fastestdet` (final, 234K params) and `centernet` (80K params, backbones `cn050/cn075/cn100`).
The parameter limit is asserted in `detector/train.py`. Splits are always by video.

```
python -m detector.train --val 8457857-hd_1920_1080_24fps                 # validation fold, 0-200 m
python -m detector.train --val 8968356-hd_1920_1080_30fps                 # validation fold, 200-400 m
bash scripts/run_final_fastestdet_ep15.sh                                 # final: all train videos, 15 epochs, then test
```

Other run scripts and the comparison commands: [`docs/04-model-and-training.md`](docs/04-model-and-training.md) 7.2.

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

**Settings** (`configs/experiment.yaml`): random 512x512 crops (70% centred on a vehicle), AdamW with one-cycle LR, 60 epochs, strong
augmentation (scale, flip, brightness, blur, JPEG). Loss, augmentation details and the CenterNet overfit check: [`docs/04-model-and-training.md`](docs/04-model-and-training.md) 7.2.

**Was training stable?** Training loss falls steadily, but validation AP50 does not follow it. On the 0-200 m fold (8457857) it peaks at
epoch 5 (0.602) and stays ~0.05 lower afterwards (overfitting to the 3 train videos); on the 200-400 m fold (8968356) it is very noisy
(0.02-0.08) and only creeps up. So the best epoch differs per fold, which is why the final run was shortened to 15 epochs (see Results). These curves come from the training logs, written
before the box-size decode fix (see Model choice); they were not recomputed, so the best epoch may differ with the fixed decode.
The full curve is in [`docs/04-model-and-training.md`](docs/04-model-and-training.md) 7.2.

**Model choice.** The model was chosen by **AP50 on both validation folds** (threshold-free, so it does not depend on tuning):

| model | AP50 0-200 m, scale 1.0 | 0-200 m, scale 1.5 | AP50 200-400 m, scale 1.0 | 200-400 m, scale 1.5 |
|---|---|---|---|---|
| cn050 (80K) | 0.118 | 0.105 | 0.086 | 0.232 |
| cn075 (138K) | 0.324 | 0.282 | 0.069 | 0.226 |
| cn100 (197K) | 0.287 | 0.222 | 0.058 | 0.157 |
| **fastestdet (234K)** | **0.631** | 0.594 | **0.194** | **0.527** |
| fastestdet_s8 (234K, finer grid) | 0.680 | 0.600 | 0.173 | 0.457 |

FastestDet is far ahead of every CenterNet (0.63 vs <= 0.32 on 0-200 m; 0.527 vs 0.232 at scale 1.5 on 200-400 m). The stride-8 variant has the
best single number on 0-200 m but is worse at 200-400 m, needs a high threshold (0.6-0.8) and is not the published architecture. Capacity is not the
limit for CenterNet (the smallest backbone is best on 200-400 m). **Scale 1.5** (upscaling the frame before tiling) helps every model on the
200-400 m fold (FastestDet 0.194 -> 0.527: the vehicles are tiny) and is equal or worse on the 0-200 m fold (vehicles already large).
Caveat: the validation sets are small (29 and 102 frames) and 8968356 is only partly labelled, so close models are not clearly separable.
FastestDet numbers were re-computed after fixing the box-size decode (predicted boxes were scaled by the 640 px tile instead of the 512 px training crop, about x1.25 too large); before the fix FastestDet scored 0.602 / 0.583 / 0.080 / 0.416 and stride 8 0.655 / 0.576 / 0.058 / 0.318.

**Threshold tuning** (`scripts/tune_thresholds.py`): predictions are kept from score 0.05 and thresholds 0.05-0.8 are scored; the threshold with the best F1
(detection rate vs precision) is picked per fold. Decision: **one threshold per model = average of the two folds**, final run at scale 1.0
(best per fold at scale 1.0: 0.20 / 0.60 -> **0.40**; at scale 1.5: 0.40 / 0.60 -> **0.50**; all rows:
[`docs/05-validation-and-thresholds.md`](docs/05-validation-and-thresholds.md) 10.1, 11.1, 11.2). FastestDet, without tuning (default thr 0.3) and with the used
threshold (detection rate / precision / F1 / false alarms per minute):

| fold | scale | AP50 | without tuning, thr 0.3 | **used thr** | with tuning, at the used thr | best-F1 thr of this fold (F1) |
|---|---|---|---|---|---|---|
| 200-400 m | 1.0 | 0.192 | 0.219 / 0.483 / 0.301 / 3377 | **0.40** | 0.177 / 0.526 / 0.264 / 2297 | 0.20 (0.315) |
| 200-400 m | 1.5 | 0.526 | 0.618 / 0.539 / 0.576 / 7622 | **0.50** | 0.542 / 0.665 / 0.597 / 3935 | 0.40 (0.598) |
| 0-200 m | 1.0 | 0.631 | 0.688 / 0.410 / 0.514 / 9060 | **0.40** | 0.641 / 0.520 / 0.574 / 5414 | 0.60 (0.642) |
| 0-200 m | 1.5 | 0.594 | 0.706 / 0.311 / 0.431 / 14322 | **0.50** | 0.600 / 0.547 / 0.572 / 4546 | 0.60 (0.605) |

The averaged threshold is a compromise: it is above the best one on 200-400 m at scale 1.0 (detection rate 0.18 vs 0.26 at thr 0.20) and below the best one on
0-200 m. At each fold's own best-F1 threshold, tuning cuts false alarms/min by 5-10x on the 0-200 m fold at scale 1.0 (9060 -> 1401) at a lower detection rate (0.69 -> 0.55).
The thresholds were tuned on the same frames they are reported on, so those numbers are optimistic; only the thresholds go to the test.

*To improve:* more and longer-range training data, validation on a fully labelled long-range video, tune LR/loss weights.

## Eval setup

Metrics (in priority order): mAP@0.5, detection rate, precision, false alarms per minute, time to first detection.
Each is reported overall and by distance (0-200 m, 200-400 m, >400 m).
Distance is estimated from box size; camera/FOV assumptions are in `configs/camera.json`.
Inference is tiled (640 px, 25% overlap). Thresholds are tuned on validation folds only; **run the test split once per final model** (it was opened twice: 60 and 15 epochs, see Results).

```
python -m detector.evaluate --model fastestdet --weights runs/<run>/best.pt --split train --video 8968356-hd_1920_1080_30fps   # validation video
python -m detector.evaluate --model fastestdet --weights runs/<run>/last.pt --split test --thr 0.425 --scale 1.0 --tile 640     # final test run
python scripts/tune_thresholds.py --fold 200_400 --out runs/thr_200_400m                                                      # best-F1 threshold per fold
python scripts/tune_thresholds.py --fold 0_200 --out runs/thr_0_200m
```

Useful flags: `--scale` (upscale before tiling, for small cars), `--tile`, `--thr`, `--fps`, `--video`, `--tag`.

**Final weights:** download from the link at the top, save as `runs/fastestdet_final_ep15/last.pt` (`runs/` is not in git)
and run the final test command above with `--weights runs/fastestdet_final_ep15/last.pt`.

**Tiled inference (640 px, 25% overlap):** same reasoning as SAHI in the labeler (see Labels, "Why this labeler"); cost is many forward passes per frame.

**Metrics.** **AP50** (single class, IoU >= 0.5) is the main metric: it needs no threshold and balances recall and precision, which I consider equally
important for this task. Detection rate = TP/(TP+FN), precision = TP/(TP+FP), false alarms/min = FP x 60 x fps / frames
(frames are 6 fps), time to first detection per ground-truth track (tracks come from greedy nearest-centre matching of GT boxes).
Report code: `detector/report.py`.

**Distances.** No camera metadata or FOV is available for any video, so distances are estimated with a pinhole model:
`f_px = (long image side / 2) / tan(FOV / 2)` and `d = f_px x 4.5 m / box size in px` (longer box side = a 4.5 m car).
**Assumptions:** FOV 74 deg along the longer side (sensitivity at 60 / 90 deg: table in Results, and in every report), reference car 4.5 m
(trucks/buses are under-estimated, motorcycles over-estimated). A wrong FOV moves all bins.
Oblique videos use a fit of box size vs image row, top-down videos (3405804, 8457857) a median box size within +-2 s of each frame
(`configs/camera.json`, `view: auto`). The fit uses the video's own GT boxes, so wrong or missing labels give wrong distances.
**Test video 13722963 is top-down by eye, but the script classifies it as oblique** (R2 0.94, size ratio 1.6: box size grows with image row because of the camera tilt), so its distances come from the size-vs-row fit, not from one distance per video. All its 490 GT vehicles land in 0-200 m; if the view were forced to `topdown` (`view` in `configs/camera.json`), its bins could change. Test 2836001 is oblique by both eye and script.
Per-video settings and the view each video was assigned: [`docs/02-data-and-distance.md`](docs/02-data-and-distance.md) 4.

**Protocol.** The final model is trained on all 4 train videos and evaluated once on the 2 test videos (hand-corrected labels, see Labels); this was done for two final models (60 and 15 epochs), so the test set was opened twice.
2836001 was added to the test set because the task needs metrics for both 0-200 m and 200-400 m.

## Results

**Note:** the test numbers in this section were computed *before* the box-size decode fix (see Model choice), with thr 0.425 / 0.55 tuned on the old decode. The validation tables above are re-computed; the test has not been re-run (it would be a third look at the test set).

Compare runs and diagnose the test result:

```
python scripts/rescore_iou.py --weights runs/fastestdet_final_ep15/last.pt --thr 0.425 --ious 0.5 0.3    # localisation diagnostic
python scripts/visualize_predictions.py                                                                 # draw predictions on frames
```

Other summary scripts (`summarize_runs.py`, `summarize_distance.py`, `compare_box_sizes.py`): [`docs/04-model-and-training.md`](docs/04-model-and-training.md) 7.2.

**Final model:** FastestDet, 15 epochs, thr 0.425, scale 1.0, IoU 0.5, on the 242 test frames (2097 GT vehicles). Trained on all 4 train videos.

| test set | AP50 | detection rate | precision | false alarms/min | TTFD median, s |
|---|---|---|---|---|---|
| both videos | **0.231** | 0.397 | 0.126 | 8576 | 0.00 |
| 13722963 (490 GT, close, large vehicles) | 0.670 | 0.982 | 0.088 | 9759 | 0.00 |
| 2836001 (1607 GT, dense, far) | 0.132 | 0.219 | 0.312 | 4823 | 0.50 |

(per-video AP cannot be averaged into the overall AP: AP is computed over each video's own detections.)

By estimated distance, final model (15 epochs, scale 1.0, thr 0.425, FOV 74 deg):

| range | GT | AP50 | detection rate | precision |
|---|---|---|---|---|
| 0-200 m | 714 | 0.560 | 0.861 | 0.107 |
| 200-400 m | 775 | 0.150 | 0.276 | 0.363 |
| >400 m | 608 | 0.001 | 0.007 | 0.015 |

*Sensitivity to the assumed FOV* (same predictions, only the distance bins move; AP50 / detection rate / precision):

| range | FOV 60 deg (GT) | FOV 74 deg, used (GT) | FOV 90 deg (GT) |
|---|---|---|---|
| 0-200 m | 0.670 / 0.982 / 0.088 (490) | 0.560 / 0.861 / 0.107 (714) | 0.473 / 0.764 / 0.124 (967) |
| 200-400 m | 0.323 / 0.498 / 0.476 (629) | 0.150 / 0.276 / 0.363 (775) | 0.041 / 0.110 / 0.200 (844) |
| >400 m | 0.008 / 0.040 / 0.083 (978) | 0.001 / 0.007 / 0.015 (608) | 0.001 / 0.003 / 0.006 (286) |

A wider FOV puts vehicles in nearer bins (distance is proportional to the focal length), so the bin sizes and each bin's AP50 change a lot; the overall result does not. Read the distance tables as relative (near vs far), not as metres.

*Same, scale 1.0 vs 1.5 by distance* (15 epochs, FOV 74 deg; AP50 / detection rate / precision; thr 0.425 and 0.55):

| range | scale 1.0 | scale 1.5 |
|---|---|---|
| 0-200 m (714) | **0.560** / 0.861 / 0.107 | 0.218 / 0.828 / 0.093 |
| 200-400 m (775) | 0.150 / 0.276 / 0.363 | **0.285** / 0.381 / 0.523 |
| >400 m (608) | 0.001 / 0.007 / 0.015 | **0.013** / 0.058 / 0.126 |

*15 vs 60 epochs, scale 1.0 vs 1.5.*

| setting | AP50 | detection rate | precision | false alarms/min | AP50 0-200 m | AP50 200-400 m | AP50 >400 m |
|---|---|---|---|---|---|---|---|
| 60 epochs, scale 1.0, thr 0.425 | 0.194 | 0.431 | 0.157 | 7216 | 0.406 | **0.220** | 0.004 |
| **15 epochs, scale 1.0, thr 0.425** | **0.231** | 0.397 | 0.126 | 8576 | **0.560** | 0.150 | 0.001 |
| 15 epochs, scale 1.5, thr 0.55 | 0.132 | 0.439 | 0.128 | 9324 | 0.218 | **0.285** | 0.013 |

15 epochs was chosen from the validation curves (see Training, "Was training stable?"). The test confirms the near range (0-200 m AP50 0.41 -> 0.56)
but not the far range (200-400 m 0.22 -> 0.15), and detection rate / precision are slightly worse, so the difference is small, the test set has only two
videos, and it was opened twice (the 15-epoch model is therefore slightly selected). Scale 1.5 behaves as on validation: better at 200-400 m (AP50 0.285, precision 0.52), worse near, so lower overall.
The main result stays at scale 1.0; scale 1.5 is the option if only long range matters.

*Why I also score at IoU 0.3.* On 2836001 many predicted boxes overlap a labelled vehicle but fall just below IoU 0.5, so each counts as a false positive *and* a miss.
`scripts/rescore_iou.py` re-matches the same predictions at IoU 0.3. The standard metric stays IoU 0.5; IoU 0.3 is only a localisation diagnostic.

| model | IoU | AP | detection rate | precision | false alarms/min | AP 0-200 m | AP 200-400 m | AP >400 m |
|---|---|---|---|---|---|---|---|---|
| 15 epochs | 0.5 | 0.231 | 0.397 | 0.126 | 8576 | 0.560 | 0.150 | 0.001 |
| 15 epochs | 0.3 | **0.351** | 0.584 | 0.186 | 7993 | 0.667 | **0.650** | 0.032 |

For the final 15-epoch model, loosening IoU from 0.5 to 0.3 takes the 200-400 m range from AP 0.150 to 0.650, detection rate 0.276 -> 0.623 and precision 0.363 -> 0.816 (per-range table: [`docs/06-test-results.md`](docs/06-test-results.md) 15): those vehicles are mostly found, but with too large boxes.
The model is therefore not as bad as AP50 alone suggests. My expectation is that the localisation of far objects would improve if the camera were closer
(larger objects, less sensitive IoU); this is a hypothesis, I have not tested it.

*Predicted vs labelled box size* (`scripts/compare_box_sizes.py`): predicted boxes are about x1.22 too wide and tall on every train video,
so this is a model/decoding bias and not only a test-label issue. It is stronger on 2836001 (area x2.0; only 44% of pairs reach IoU 0.5, 91% reach 0.3).
On the top-down video 13722963 the height is only **x0.49** (a car split into two partial boxes). Per-video numbers: [`docs/06-test-results.md`](docs/06-test-results.md) 16.

Examples from `data/test_predictions` (green = found GT, yellow = missed GT, red = false positive; annotated frames are in
`data/test_predictions/`, not in git):

<table>
<tr>
<td width="50%"><img src="docs/img/test_2836001_f30.jpg" alt="2836001 frame 30"></td>
<td width="50%"><img src="docs/img/test_2836001_f46.jpg" alt="2836001 frame 46"></td>
</tr>
<tr>
<td><i>2836001, frame 30: 4 of 26 found. Small far cars are missed or boxed too wide.</i></td>
<td><i>2836001, frame 46: 7 of 26 found. Same pattern; trucks are boxed too large.</i></td>
</tr>
</table>

<table>
<tr>
<td width="50%"><img src="docs/img/test_13722963_f60.jpg" alt="13722963 frame 60"></td>
<td width="50%"><img src="docs/img/test_13722963_f1181.jpg" alt="13722963 frame 181"></td>
</tr>
<tr>
<td><i>13722963, frame 60: all 4 cars found, but 26 false positives (half-height duplicates, lamps, signs, a huge box on empty road).</i></td>
<td><i>13722963, frame 181: all 4 found, 28 false positives (same kinds; also barriers and a bus shelter).</i></td>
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
