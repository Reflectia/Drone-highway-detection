"""Add CANDIDATE boxes for vehicles that the existing labels miss, to speed up manual completion in CVAT.

Runs YOLOv8x with SAHI on very small tiles (default 160 px, so tiny cars become large for the model) with a low
confidence threshold. A candidate is added only if it does not overlap an existing box (IoU < --iou-existing and its
centre is not inside an existing box). The output labels = existing boxes + candidates, for every Nth frame.

Candidates are guesses: in CVAT delete the wrong ones and add the few that are still missing.

Usage:
    python scripts/make_candidates.py --video 8968356 --every 4 --out labels_cand
Preview images (existing = green, candidates = yellow): runs/candidates_preview/<split>/
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import detector  # noqa: F401,E402  (certificate environment)
from sahi import AutoDetectionModel  # noqa: E402
from sahi.predict import get_sliced_prediction  # noqa: E402

from detector.data import ROOT, load_split  # noqa: E402
from detector.metrics import iou_matrix  # noqa: E402

VEHICLE = {2, 3, 5, 7}  # COCO car, motorcycle, bus, truck


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", default="train")
    ap.add_argument("--video", required=True, help="video id prefix")
    ap.add_argument("--base", default="labels_cvat", help="existing labels folder under data/")
    ap.add_argument("--out", default="labels_cand", help="output labels folder under data/")
    ap.add_argument("--every", type=int, default=4, help="use frames 0, N, 2N, ...")
    ap.add_argument("--weights", default="weights/yolov8x.pt")
    ap.add_argument("--slice", type=int, default=160)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--iou-existing", type=float, default=0.3)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    samples = [s for s in load_split(a.split, a.base) if s["vid"].startswith(a.video)][::a.every]
    assert samples, "no frames found"
    model = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=str(ROOT / a.weights),
                                               confidence_threshold=a.conf, device=a.device)
    out_dir = ROOT / "data" / a.out / a.split
    prev_dir = ROOT / "runs" / "candidates_preview" / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_dir.mkdir(parents=True, exist_ok=True)

    tot_old = tot_new = 0
    for i, s in enumerate(samples, 1):
        img = cv2.imread(s["path"])
        H, W = img.shape[:2]
        rgb = np.ascontiguousarray(img[:, :, ::-1])
        res = get_sliced_prediction(rgb, model, slice_height=a.slice, slice_width=a.slice,
                                    overlap_height_ratio=a.overlap, overlap_width_ratio=a.overlap,
                                    perform_standard_pred=False, postprocess_type="GREEDYNMM",
                                    postprocess_match_metric="IOS", postprocess_match_threshold=0.5, verbose=0)
        cand = np.array([o.bbox.to_xyxy() for o in res.object_prediction_list if o.category.id in VEHICLE],
                        np.float32).reshape(-1, 4)
        old = s["boxes"]
        keep = []
        for c in cand:
            if c[2] - c[0] < 3 or c[3] - c[1] < 3:
                continue
            if len(old):
                if iou_matrix(c[None], old).max() >= a.iou_existing:
                    continue
                cx, cy = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
                if ((old[:, 0] <= cx) & (cx <= old[:, 2]) & (old[:, 1] <= cy) & (cy <= old[:, 3])).any():
                    continue
            keep.append(c)
        keep = np.array(keep, np.float32).reshape(-1, 4)
        allb = np.concatenate([old, keep]) if len(old) else keep
        lines = [f"0 {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}" for x1, y1, x2, y2 in allb]
        (out_dir / f"{Path(s['path']).stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        tot_old += len(old)
        tot_new += len(keep)

        for b in old:
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 1)
        for b in keep:
            cv2.rectangle(img, (int(b[0]) - 1, int(b[1]) - 1), (int(b[2]) + 1, int(b[3]) + 1), (0, 255, 255), 1)
        cv2.imwrite(str(prev_dir / Path(s["path"]).name), img)
        print(f"  {i}/{len(samples)} {Path(s['path']).name}: existing {len(old)} + candidates {len(keep)}", flush=True)
    print(f"done: {len(samples)} frames, {tot_old} existing boxes, {tot_new} candidates added -> data/{a.out}/{a.split}")


if __name__ == "__main__":
    main()
