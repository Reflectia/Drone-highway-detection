"""Ensemble pseudo-labeler: YOLOv8x + RT-DETR, each with SAHI tiling, each also run on the horizontally
flipped frame (flip TTA). The 2 models x 2 flips = 4 prediction sets are fused with Weighted Boxes Fusion.

With conf_type='avg', a box seen by only 1 of 4 passes gets score = mean_score * 1/4, so boxes that the
passes do not agree on fall under --final-conf. Boxes between --review-conf and --final-conf are NOT written to
the label files, only drawn in yellow in the preview, to help you find candidates during CVAT review.

COCO car(2) motorcycle(3) bus(5) truck(7) -> class 0 "vehicle". Output: data/<--out>/<split>/*.txt (YOLO format).

Usage:
    python scripts/auto_label_ensemble.py --splits test --limit 5 --out labels_v3_try   # quick trial
    python scripts/auto_label_ensemble.py --out labels_v3                              # everything
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import detector  # noqa: F401,E402  (sets REQUESTS_CA_BUNDLE / SSL_CERT_FILE for weight downloads)
import cv2  # noqa: E402
import numpy as np
from ensemble_boxes import weighted_boxes_fusion
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
VEHICLE = {2, 3, 5, 7}
IMG_EXT = {".jpg", ".jpeg", ".png"}
MODELS = {"yolov8x": ("ultralytics", "weights/yolov8x.pt"), "rtdetr": ("rtdetr", "weights/rtdetr-l.pt")}


def run_pass(model, img_bgr, flip, a):
    """-> (boxes Nx4 xyxy px, scores N) in ORIGINAL image coordinates."""
    H, W = img_bgr.shape[:2]
    im = img_bgr[:, ::-1] if flip else img_bgr
    rgb = np.ascontiguousarray(im[:, :, ::-1])  # SAHI reads ndarrays as RGB
    res = get_sliced_prediction(
        rgb, model, slice_height=a.slice, slice_width=a.slice,
        overlap_height_ratio=a.overlap, overlap_width_ratio=a.overlap, perform_standard_pred=True,
        postprocess_type="GREEDYNMM", postprocess_match_metric="IOS", postprocess_match_threshold=0.5, verbose=0)
    boxes, scores = [], []
    for o in res.object_prediction_list:
        if o.category.id in VEHICLE:
            x1, y1, x2, y2 = o.bbox.to_xyxy()
            if flip:
                x1, x2 = W - x2, W - x1
            boxes.append([x1, y1, x2, y2])
            scores.append(o.score.value)
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(scores, np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--splits", nargs="+", default=["train", "test"])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--no-flip", action="store_true")
    p.add_argument("--slice", type=int, default=320)
    p.add_argument("--overlap", type=float, default=0.25)
    p.add_argument("--conf", type=float, default=0.20, help="per-pass confidence threshold")
    p.add_argument("--iou", type=float, default=0.55, help="WBF IoU threshold")
    p.add_argument("--final-conf", type=float, default=0.30, help="fused score needed to write a label")
    p.add_argument("--review-conf", type=float, default=0.15, help="fused score from which a box is drawn (yellow)")
    p.add_argument("--out", default="labels_v3", help="folder under data/")
    p.add_argument("--limit", type=int, default=0, help="only N evenly spaced frames per split (trial)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()

    models = {n: AutoDetectionModel.from_pretrained(model_type=MODELS[n][0], model_path=str(ROOT / MODELS[n][1]),
                                                    confidence_threshold=a.conf, device=a.device) for n in a.models}
    flips = [False] if a.no_flip else [False, True]
    n_pass = len(models) * len(flips)
    print(f"passes: {[(n, f) for n in models for f in flips]}")

    for split in a.splits:
        imgs = sorted(f for f in (DATA / "images" / split).iterdir() if f.suffix.lower() in IMG_EXT)
        if a.limit:
            imgs = [imgs[i] for i in np.linspace(0, len(imgs) - 1, a.limit).astype(int)]
        out_dir, prev_dir = DATA / a.out / split, ROOT / "runs" / f"autolabel_preview_{a.out}" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        prev_dir.mkdir(parents=True, exist_ok=True)
        total = 0
        for i, f in enumerate(imgs, 1):
            lab = out_dir / f"{f.stem}.txt"
            if lab.exists() and not a.overwrite:
                continue
            img = cv2.imread(str(f))
            H, W = img.shape[:2]
            B, S, counts = [], [], []
            for n, m in models.items():
                for flip in flips:
                    b, s = run_pass(m, img, flip, a)
                    counts.append(len(b))
                    B.append(np.clip(b / [W, H, W, H], 0, 1)); S.append(s); L = None
            fb, fs, _ = weighted_boxes_fusion(B, S, [np.zeros(len(s)) for s in S], weights=[1] * n_pass,
                                              iou_thr=a.iou, skip_box_thr=a.conf, conf_type="avg")
            fb = fb * [W, H, W, H]
            keep, review = fs >= a.final_conf, (fs >= a.review_conf) & (fs < a.final_conf)
            lines = []
            for x1, y1, x2, y2 in fb[keep]:
                if x2 - x1 >= 2 and y2 - y1 >= 2:
                    lines.append(f"0 {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
            lab.write_text("\n".join(lines) + ("\n" if lines else ""))
            total += len(lines)
            for (x1, y1, x2, y2), color in [(b, (0, 255, 0)) for b in fb[keep]] + [(b, (0, 255, 255)) for b in fb[review]]:
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.imwrite(str(prev_dir / f.name), img)
            print(f"  {split} {i}/{len(imgs)} {f.name}: per-pass boxes {counts} -> fused {len(lines)} "
                  f"(+{int(review.sum())} uncertain)", flush=True)
        print(f"[{split}] done: {total} boxes")


if __name__ == "__main__":
    main()
