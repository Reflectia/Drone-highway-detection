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
- Videos: 3405804 (top-down, ~86 m), 8457857 (top-down, ~116 m), 8968356 (top-down, ~326 m), 5382494 (oblique, tiny far cars),
  test 13722963 (top-down, portrait 1080x1920, close), test 2836001 (oblique highway, long range; added to cover 200-400 m).
  The distances in this list are at the assumed FOV.

## 5. Data and splits
- Layout: `data/train/*.mp4`, `data/test/*.mp4` (videos); `data/images/{train,test}` (frames);
  `data/labels/{train,test}` (YOLO txt, class 0); `runs/` (outputs); `weights/` (YOLOv8x, RT-DETR-L).
- **Train = 4 videos, test = 2 videos.** Splits are always **by video, never by frame** (frames 1/6 s apart are near duplicates).
- Validation during development: **2 runs (decision), each trains on 3 videos and validates on the 4th**:
  - run 1: validate on **3405804** (top-down, ~86 m, the 0-200 m range): `--val 3405804-hd_1920_1080_30fps`
  - run 2: validate on **8968356** (top-down, ~326 m, the 200-400 m range): `--val 8968356-hd_1920_1080_30fps`
  - the oblique video 5382494 stays in the training set in both runs (it is the only oblique train video).
  - Caveat: 8968356 is ~326 m only at the assumed 74 deg FOV (~426 m at 60 deg, ~246 m at 90 deg), so its bin depends on the FOV.
  - These runs are for choosing settings (threshold, epochs); their scores are lower than the final model's.
  The other two LOVO folds (8457857, 5382494 held out) are optional.
  Final model: train on all 4 train videos (`--val none`), then **run the test set once**.
- Test frames: 13722963 (184), 2836001 (58). The user is also looking for more long-range test footage.

## 6. Labeling (decisions)
- Auto-labeler: **YOLOv8x + SAHI** (`scripts/auto_label.py`), currently 320 px tiles, 25% overlap, conf 0.25.
  The first run (640 px tiles) was too weak (many vehicles missed), its output is kept in `data/labels_v1_640/`.
- Upgrade: **ensemble of YOLOv8x + RT-DETR-L, each also on the flipped frame, fused with WBF**
  (`scripts/auto_label_ensemble.py`, output `data/labels_v3/`). A trial gave much better recall, with some
  false boxes and merged neighbours.
- **Pseudo-label quality, measured on test video 2836001** (ensemble v3 labels judged against the manually corrected
  labels in `data/labels_cvat/`, IoU>=0.5, 58 frames). Reproduce with
  `python scripts/compare_labels.py --old labels_v3 --new labels_cvat --split test --video 2836001`
  (add `--raw-px` for plain pixels). Both test videos are now corrected; the tables below are for 2836001 first,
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

  **Test video 13722963** (top-down, portrait 1080x1920, 184 frames; raw px = normalised px here):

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
  | 8968356 (top-down) | 0.97 | 1.00 | 1480 / 1521 | 41 of 260 (16%) |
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

  **WARNING - train video 8968356 has badly INCOMPLETE labels** (found 2026-12-03 while debugging a validation AP50 of
  ~0.03 on it). Frame 60 has 12 GT boxes, but the central motorway alone holds dozens of cars; in a 3x zoom of the
  motorway about 7 cars are clearly visible and only 1 has a box (`runs/diag/val_8968356_f60*.jpg`). The ensemble
  labeler missed these small (~10-15 px) dark cars and the correction did not add them, so a high "recall vs corrected
  labels" only shows that both share the same blind spot. Consequences: (1) validation metrics on 8968356 are unreliable
  (correct detections count as false positives); (2) any run that trains on 8968356 (the 0-200 m fold, the final model)
  teaches the model that those cars are background. Other train videos (3405804, 8457857) not yet audited the same way.
- **These are pseudo-labels.** They are reviewed and corrected in **CVAT (run with Docker)**.
  The **test labels must be corrected by hand**, otherwise the metrics only measure agreement with the labeler.

## 7. Model (decisions)
- Candidates discussed: FastestDet and YOLO-FastestV2 (both ~0.25M params, but no stride-8 head).
- **Main model: CenterNet-style detector** (`detector/`): timm `mobilenetv3_small_050` (ImageNet weights) cut at stride 16,
  a light FPN (32 ch), heatmap + size + offset heads at **stride 4**, **80K params**, 0.17 GMACs at 512x512.
  Tiled inference (640 px, 25% overlap). Parameter breakdown: backbone 75,688, lateral convs 1,728, two dw-separable
  blocks 2,880, heads 165. Wider options measured (truncated at stride 16, neck 32): mobilenetv3_small_075 138K,
  mobilenetv3_small_100 197K; lcnet_* variants not checked for correct truncation. Choose by validation score.
  Old checkpoints from before the cut (e.g. `runs/overfit`) no longer load.
- **FastestDet is the baseline: I will fine-tune it (1 class, from its COCO weights where they fit) and compare it with the
  main model under identical conditions**: same frames and labels, same two validation runs (0-200 m / 200-400 m), same
  tiled inference, same metrics and distance report. Its single stride-16 head is weak on tiny cars at 352 px, so it gets
  tiles / larger input to make it a fair lower bound. Details of its repo (`dd-ge/FastestDet`) to be checked when we start.
  An optional zero-shot COCO evaluation may be added as an extra floor, but it is not the comparison.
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
  Overfit check (8 frames, 30 epochs, 30 iters, batch 8): AP50 0.90, loss 0.70 and still falling (not yet a converged result).
  Added to the model interface: `decode`, `loss`, `loss_names`; `infer.decode` moved into `CenterNetLite.decode`.
- Overfit sanity check (8 frames, 30 short epochs): AP50 rose to 0.82 but the loss did not go near zero (box size and
  centre offset learned slowly). **To be repeated** with the new labels, longer or with a higher learning rate.
- Known risks: heatmaps merge dense neighbours (check recall in traffic jams); very small cars on stride 4 (use inference upscaling).

## 8. Environment notes
- The network intercepts HTTPS. Python used certificates that did not trust it. Fix: Windows CA bundle exported to
  `.venv/win-ca.pem` (pip.ini points to it, `detector/__init__.py` sets `REQUESTS_CA_BUNDLE` / `SSL_CERT_FILE`).
  **Do not install `pip-system-certs`** (it caused an SSL recursion error). Scripts that download weights must `import detector`.
- PyTorch is the CUDA 12.4 build. Installing other packages with `pip` can replace it with a CPU build: if
  `torch.cuda.is_available()` is False, run `pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu124`.
- Do not run two GPU jobs at once: both slow down a lot on the 4 GB card.

## 9. Status and next steps
- Done: folders, frame extraction, ensemble labeling of all test + train frames (`data/labels_v3`), model/training/metrics/report
  code, CVAT packages for test and train (`cvat_package/`), **both test videos corrected** (`data/labels_cvat/test`).
  **All train and test labels are now manually corrected** (`data/labels_cvat/{train,test}`); `detector.train` and
  `detector.evaluate` read them by default (`--labels labels_cvat`). `data/labels/` holds stale v2 labels, ignore it.
- Next: finish labeling -> import to CVAT and correct (test first) -> rerun overfit sanity -> the two validation
  runs (0-200 m and 200-400 m) -> FastestDet baseline -> final training -> one test run -> write up results with all assumptions above.
