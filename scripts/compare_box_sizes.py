"""Predicted vs labelled box size, per video and size bin. For each prediction (score >= thr) take the GT box with the best IoU; if the
prediction's centre lies inside it (and IoU >= 0.1) it is a pair. Reports the median of pred/GT width, height and area ratios, the median
centre offset (in GT widths) and the share of pairs with IoU >= 0.5 / 0.3. Sizes are the longer GT side normalised to a 1920 px long side.

Usage: python scripts/compare_box_sizes.py --weights runs/fastestdet_final_ep15/last.pt --out runs/box_size_comparison
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import detector  # noqa: F401,E402
from detector.data import load_split  # noqa: E402
from detector.infer import predict  # noqa: E402
from detector.metrics import iou_matrix  # noqa: E402
from detector.registry import load_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="runs/fastestdet_final_ep15/last.pt")
ap.add_argument("--thr", type=float, default=0.425)
ap.add_argument("--every", type=int, default=2, help="use every n-th frame of the train videos (test: all frames)")
ap.add_argument("--out", default="runs/box_size_comparison")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
model, _ = load_checkpoint(ROOT / a.weights, dev)
model.eval()
BINS = [("<14 px", 0, 14), ("14-28 px", 14, 28), (">=28 px", 28, 1e9)]
rows = {}  # (split, vid) -> list of (size_norm, wr, hr, ar, off, iou)
for split in ("test", "train"):
    S = load_split(split, "labels_cvat")
    seen = {}
    for s in S:
        k = seen.setdefault(s["vid"], [])
        k.append(s)
    for vid, fr in seen.items():
        fr = fr if split == "test" else fr[::a.every]
        out = rows.setdefault((split, vid), [])
        for s in fr:
            img = cv2.imread(s["path"])
            pb, ps = predict(model, img, dev, tile=640, scale=1.0, thr=a.thr)
            g = s["boxes"]
            if not len(pb) or not len(g):
                continue
            norm = 1920 / max(s["size"])
            iou = iou_matrix(pb, g)
            for i in range(len(pb)):
                j = int(iou[i].argmax())
                cx, cy = (pb[i, 0] + pb[i, 2]) / 2, (pb[i, 1] + pb[i, 3]) / 2
                if iou[i, j] < 0.1 or not (g[j, 0] <= cx <= g[j, 2] and g[j, 1] <= cy <= g[j, 3]):
                    continue
                gw, gh, pw, ph = g[j, 2] - g[j, 0], g[j, 3] - g[j, 1], pb[i, 2] - pb[i, 0], pb[i, 3] - pb[i, 1]
                off = np.hypot(cx - (g[j, 0] + g[j, 2]) / 2, cy - (g[j, 1] + g[j, 3]) / 2) / max(gw, gh)
                out.append((max(gw, gh) * norm, pw / gw, ph / gh, pw * ph / (gw * gh), off, iou[i, j]))
        print(split, vid, len(out), "pairs", flush=True)
L = ["| split | video | GT size bin | pairs | pred/GT width | pred/GT height | pred/GT area | centre offset (GT sizes) | IoU>=0.5 | IoU>=0.3 |", "|---|---|---|---|---|---|---|---|---|---|"]
for (split, vid), r in rows.items():
    r = np.array(r).reshape(-1, 6)
    for name, lo, hi in BINS + [("all", 0, 1e9)]:
        m = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]
        if len(m) < 5:
            continue
        L.append(f"| {split} | {vid[:8]} | {name} | {len(m)} | {np.median(m[:, 1]):.2f} | {np.median(m[:, 2]):.2f} | {np.median(m[:, 3]):.2f} | "
                 f"{np.median(m[:, 4]):.2f} | {100 * (m[:, 5] >= .5).mean():.0f}% | {100 * (m[:, 5] >= .3).mean():.0f}% |")
md = "\n".join(L)
print(md)
Path(ROOT / (a.out + ".md")).write_text(md + "\n", encoding="utf-8")
