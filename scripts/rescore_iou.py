"""Re-score a model on a split at a different IoU matching threshold (AP50 becomes AP@IoU). One inference pass, several IoUs.

Usage: python scripts/rescore_iou.py --weights runs/fastestdet_final_ep15/last.pt --thr 0.425 --ious 0.5 0.3
Writes report_<split>_iou<x>.md/.json next to the weights (the standard IoU 0.5 report is written too, with the same name pattern).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import detector  # noqa: F401,E402
from detector.data import load_split  # noqa: E402
from detector.registry import load_checkpoint  # noqa: E402
from detector.report import analyze, collect_predictions, to_markdown  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--split", default="test")
ap.add_argument("--labels", default="labels_cvat")
ap.add_argument("--thr", type=float, default=0.425)
ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--tile", type=int, default=640)
ap.add_argument("--fps", type=float, default=6.0)
ap.add_argument("--ious", type=float, nargs="+", default=[0.5, 0.3])
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
w = ROOT / a.weights
model, _ = load_checkpoint(w, dev)
samples = load_split(a.split, a.labels)
preds = collect_predictions(model, samples, dev, scale=a.scale, tile=a.tile)
for iou in a.ious:
    res = analyze(samples, preds, thr=a.thr, fps=a.fps, iou_thr=iou)
    md = f"IoU matching threshold: {iou}\n\n" + to_markdown(res, samples, a.thr, a.fps, a.scale)
    (w.parent / f"report_{a.split}_iou{iou}.md").write_text(md, encoding="utf-8")
    (w.parent / f"report_{a.split}_iou{iou}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    o = res["overall"]
    print(f"{w.parent.name} IoU {iou}: AP {o['AP50']:.3f} DR {o['detection_rate']:.3f} P {o['precision']:.3f} FA {o['false_alarms_per_min']:.0f} tracks {o['tracks_detected']:.2f}", flush=True)
