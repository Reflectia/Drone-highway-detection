# Model, training and environment (sections 7-8)

> Section numbers are project-wide (see [README.md](README.md) for the map); references like "section 11.2" may point to another file.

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
  validation does not follow it. Validation AP50 of FastestDet, every 5 epochs (logged before the 2026-12-24 box-size decode fix, so these values are lower than a re-evaluation would give; not recomputed):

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
