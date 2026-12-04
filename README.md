# Drone highway vehicle detection

Single-class (`vehicle`) detector for drone video, with fewer than 500,000 parameters.
Pipeline: extract frames -> pseudo-label -> correct in CVAT -> train -> evaluate.
Task conditions, decisions and results are in [notes.md](notes.md); read it first.

## Setup

Requires Windows 10 (or Linux), Python 3.11 and an NVIDIA GPU (developed on a GTX 1650 4 GB).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt    # pinned versions; includes the CUDA 12.4 build of torch
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

Installing other packages can replace the CUDA build of torch with a CPU one; if that happens, run
`pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu124`.

Behind an HTTPS-intercepting network, see "Environment notes" in `notes.md` (CA bundle).

## Data layout

`data/` and `weights/` are not in git. Create them yourself:

```
data/train/*.mp4          training videos
data/test/*.mp4           test videos
data/images/{train,test}  extracted frames        (created by step 1)
data/labels_v3/           pseudo-labels            (step 2)
data/labels_cvat/         manually corrected labels (step 4), used for training and evaluation
weights/                  yolov8x.pt, RT-DETR-L (for the auto-labelers)
runs/                     training and evaluation outputs
```

## Workflow

Run everything from the project root with the venv active.

1. **Extract frames** (6 fps by default):
   ```
   python scripts/extract_frames.py
   python scripts/extract_frames.py --fps 3 --splits train
   ```
2. **Pseudo-label** with the YOLOv8x + RT-DETR-L ensemble (SAHI tiling, WBF fusion):
   ```
   python scripts/auto_label_ensemble.py --splits test --limit 5 --out labels_v3_try   # quick trial
   python scripts/auto_label_ensemble.py --out labels_v3                              # everything
   ```
   (`scripts/auto_label.py` is the simpler YOLOv8x-only labeler.)
3. **Build CVAT packages**, one per video, then import and correct them in CVAT
   (output in `data/cvat_package/`; steps in [docs/cvat.md](docs/cvat.md)):
   ```
   python scripts/make_cvat_package.py --labels labels_v3 --split test
   python scripts/make_cvat_package.py --labels labels_v3 --split train
   ```
4. **Bring the corrected labels back** (CVAT export format "YOLO 1.1"):
   ```
   python scripts/from_cvat_export.py export_A.zip export_B.zip --split test
   ```
   This writes `data/labels_cvat/<split>`.
5. **Check labeler quality** (optional), pseudo-labels against corrected ones:
   ```
   python scripts/compare_labels.py --old labels_v3 --new labels_cvat --split test --video 2836001
   ```
6. **Train.** The model and defaults come from `configs/experiment.yaml`; command-line flags override it.
   ```
   python -m detector.train --overfit 20 --epochs 40            # sanity check, loss should fall
   python -m detector.train --val 8457857-hd_1920_1080_24fps      # hold out one video (0-200 m)
   python -m detector.train --val 8968356-hd_1920_1080_30fps    # hold out one video (200-400 m)
   python -m detector.train --val none --epochs 80              # final, all train videos
   python -m detector.train --model fastestdet                  # the baseline model
   ```
   Models: `centernet` (main, ~80K params) and `fastestdet` (baseline). Output goes to `runs/<name>/` (`best.pt`).
   Do not run two GPU jobs at once.
7. **Evaluate** (mAP@0.5, detection rate, precision, false alarms per minute, time to first detection,
   split by box size and by distance):
   ```
   python -m detector.evaluate --model centernet --weights runs/centernet_final/best.pt --split test
   python -m detector.evaluate --model centernet --weights runs/<run>/best.pt --split train --video 8968356-hd_1920_1080_30fps
   ```
   Useful flags: `--scale` (upscale before tiling, for small cars), `--tile`, `--thr`, `--fps`.
   Camera/FOV assumptions for the distance bins are in `configs/camera.json`.

Run the test split only once, with the final model.

## Backbone comparison

`scripts/run_backbone_comparison.sh` trains three CenterNet backbones on the 200-400 m validation split and writes
a report for each:

```
nohup bash scripts/run_backbone_comparison.sh > runs/backbone_comparison.log 2>&1 &
```
