"""Draw ground truth and predictions on every frame of a split and write annotated frames + one video per source video.

Colours: green = GT vehicle found (prediction with IoU >= 0.5), yellow = GT vehicle missed (FN),
         red   = prediction without a GT vehicle (false positive, with its score).
Each frame has a header: frame name, GT / found / missed / false positives.

Usage:
    python scripts/visualize_predictions.py                       # test split, final 15-epoch FastestDet, thr 0.425, scale 1.0
    python scripts/visualize_predictions.py --weights runs/fastestdet_final/last.pt --out data/test_predictions_ep60
Output (default): data/test_predictions/<video>/frames/*.jpg and data/test_predictions/<video>.mp4 (6 fps = extraction rate).
"""
import argparse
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
from detector.metrics import iou_matrix  # noqa: E402
from detector.registry import load_checkpoint  # noqa: E402

GREEN, YELLOW, RED = (0, 255, 0), (0, 220, 255), (0, 0, 255)  # BGR


def match_frame(gt, pb, ps, iou_thr=0.5):
    """Greedy by score. Returns (found mask over GT, true-positive mask over predictions)."""
    found = np.zeros(len(gt), bool)
    tp = np.zeros(len(pb), bool)
    if len(gt) and len(pb):
        iou = iou_matrix(pb, gt)
        for i in np.argsort(-ps):
            cand = np.where(~found & (iou[i] >= iou_thr))[0]
            if len(cand):
                j = cand[np.argmax(iou[i, cand])]
                found[j] = tp[i] = True
    return found, tp


def draw(img, gt, found, pb, ps, tp, name, gt_px=None, score_font=None):
    h, w = img.shape[:2]
    t = max(2, round(w / 640))   # false-positive boxes: thin, drawn first
    tg = gt_px or max(4, round(w / 270))  # GT boxes: bold, drawn on top (green found, yellow missed)
    for b, s, ok in zip(pb, ps, tp):
        if ok:
            continue
        x1, y1 = int(b[0]), int(b[1])
        cv2.rectangle(img, (x1, y1), (int(b[2]), int(b[3])), RED, t)
        cv2.putText(img, f"{s:.2f}", (x1, max(y1 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, score_font or 0.35 * t + 0.2, RED, 1, cv2.LINE_AA)
    for b, ok in zip(gt, found):
        cv2.rectangle(img, (int(b[0]) - tg // 2, int(b[1]) - tg // 2), (int(b[2]) + tg // 2, int(b[3]) + tg // 2),
                      GREEN if ok else YELLOW, tg)  # grown outward by half the line width so tiny vehicles stay visible
    txt = f"{name}  GT {len(gt)}  found {int(found.sum())}  missed {int((~found).sum())}  false positives {int((~tp).sum())}"
    bar = max(24, h // 40)
    cv2.rectangle(img, (0, 0), (w, bar), (0, 0, 0), -1)
    fs = bar / 40
    while cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0] > w - 12 and fs > 0.3:  # keep the header inside narrow frames
        fs -= 0.05
    cv2.putText(img, txt, (6, bar - 7), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    x = 6
    for label, col in (("found GT", GREEN), ("missed GT", YELLOW), ("false positive", RED)):  # legend, bottom left
        cv2.rectangle(img, (x, h - bar + 4), (x + 14, h - 6), col, -1)
        cv2.putText(img, label, (x + 20, h - 7), cv2.FONT_HERSHEY_SIMPLEX, bar / 45, (255, 255, 255), 1, cv2.LINE_AA)
        x += 40 + int(bar * 5.2)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="fastestdet")
    ap.add_argument("--weights", default="runs/fastestdet_final_ep15/last.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--labels", default="labels_cvat")
    ap.add_argument("--thr", type=float, default=0.425)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--fps", type=float, default=6.0, help="video frame rate (frames were extracted at 6 fps)")
    ap.add_argument("--out", default="data/test_predictions")
    ap.add_argument("--video", nargs="+", help="only these video ids (other videos' outputs are left untouched)")
    ap.add_argument("--gt-px", type=int, help="line width of green/yellow GT boxes (default: bold, scales with image width)")
    ap.add_argument("--score-font", type=float, help="font scale of the score numbers on false positives (default ~0.9)")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_checkpoint(ROOT / a.weights, dev)
    model.eval()
    out = ROOT / a.out
    samples = load_split(a.split, a.labels)
    for vid in sorted({s["vid"] for s in samples if not a.video or s["vid"] in a.video}):
        frames = [s for s in samples if s["vid"] == vid]
        fdir = out / vid / "frames"
        fdir.mkdir(parents=True, exist_ok=True)
        writer = None
        tot = np.zeros(4, int)
        for s in frames:
            img = cv2.imread(s["path"])
            pb, ps = predict(model, img, dev, tile=a.tile, scale=a.scale, thr=a.thr)
            found, tp = match_frame(s["boxes"], pb, ps)
            tot += [len(s["boxes"]), found.sum(), (~found).sum(), (~tp).sum()]
            name = Path(s["path"]).stem
            img = draw(img, s["boxes"], found, pb, ps, tp, name, a.gt_px, a.score_font)
            cv2.imwrite(str(fdir / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if writer is None:
                writer = cv2.VideoWriter(str(out / f"{vid}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (img.shape[1], img.shape[0]))
            writer.write(img)
        writer.release()
        print(f"{vid}: {len(frames)} frames, GT {tot[0]}, found {tot[1]}, missed {tot[2]}, false positives {tot[3]} -> {out / vid}", flush=True)


if __name__ == "__main__":
    main()
