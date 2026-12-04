"""Score-threshold sweep per model: one inference pass per (checkpoint, scale), then all thresholds are scored from the same
predictions. Picks the threshold with the best F1 (detection rate vs precision). AP50 does not depend on the threshold.

Usage:
    python scripts/tune_thresholds.py --fold 200_400 --out runs/thr_200_400m
    python scripts/tune_thresholds.py --fold 0_200 ...
Caveat: the threshold is tuned on the same validation frames it is reported on (optimistic); for the final test run use the
threshold chosen here, do not retune on test.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import detector  # noqa: F401,E402  (certificate env vars)
from detector.data import load_split  # noqa: E402
from detector.infer import predict  # noqa: E402
from detector.registry import load_checkpoint  # noqa: E402
from detector.report import match, metrics_for  # noqa: E402

FOLDS = {"200_400": ("8968356-hd_1920_1080_30fps", "8968356"), "0_200": ("8457857-hd_1920_1080_24fps", "8457857")}
MODELS = [("cn050", "centernet"), ("cn075", "centernet"), ("cn100", "centernet"), ("fd", "fastestdet"), ("fds8", "fastestdet_s8")]
THRS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8]
FPS = 6.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=FOLDS)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.5])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    vid, tag = FOLDS[a.fold]
    samples = [s for s in load_split("train", "labels_cvat") if s["vid"] == vid]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows, sweeps = [], {}
    for short, mtype in MODELS:
        w = ROOT / "runs" / f"{short}_val_{tag}" / "best.pt"
        if not w.exists():
            print("skip", short, "(no best.pt)")
            continue
        model, _ = load_checkpoint(w, dev)
        model.eval()
        for sc in a.scales:
            preds = [predict(model, cv2.imread(s["path"]), dev, tile=640, scale=sc, thr=0.05) for s in samples]
            G, P, tracks = match(samples, preds, 0.5)
            all_ = lambda r: True
            sweep = []
            for t in THRS:
                m = metrics_for(G, P, tracks, all_, all_, len(samples), t, FPS)
                dr, pr = m["detection_rate"], m["precision"]
                f1 = 2 * dr * pr / (dr + pr) if dr == dr and pr == pr and dr + pr > 0 else 0.0
                sweep.append(dict(thr=t, f1=f1, **m))
            best = max(sweep, key=lambda r: r["f1"])
            sweeps[f"{short}@{sc}"] = sweep
            rows.append((short, sc, sweep, best))
            print(short, sc, "best thr", best["thr"], f"F1 {best['f1']:.3f}", flush=True)
    lines = ["| model | scale | AP50 | thr (default 0.3): det rate / precision / F1 / FA per min | **best-F1 thr** | det rate | precision | F1 | "
             "false alarms/min | tracks detected | TTFD median, s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for short, sc, sweep, b in rows:
        d = next(r for r in sweep if r["thr"] == 0.3)
        lines.append(f"| {short} | {sc} | {b['AP50']:.3f} | {d['detection_rate']:.3f} / {d['precision']:.3f} / {d['f1']:.3f} / "
                     f"{d['false_alarms_per_min']:.0f} | **{b['thr']}** | {b['detection_rate']:.3f} | {b['precision']:.3f} | "
                     f"{b['f1']:.3f} | {b['false_alarms_per_min']:.0f} | {b['tracks_detected']:.2f} | {b['ttfd_median_s']:.2f} |")
    md = "\n".join(lines)
    print(md)
    Path(a.out + ".md").write_text(md + "\n", encoding="utf-8")
    Path(a.out + ".json").write_text(json.dumps(sweeps, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
