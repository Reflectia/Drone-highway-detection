"""Pseudo-label frames with YOLOv8x + SAHI (sliced inference) -> single class "vehicle".

COCO classes car(2), motorcycle(3), bus(5), truck(7) are merged into class 0.
Writes YOLO-format labels to data/labels/<split>/<image_stem>.txt (mirrors
data/images/<split>/), plus optional preview images with boxes drawn.

These are PSEUDO-labels: review/correct them in CVAT or Label Studio,
especially for the test split.

Usage:
    python scripts/auto_label.py                       # train + test
    python scripts/auto_label.py --splits test --preview
    python scripts/auto_label.py --slice 640 --overlap 0.25 --conf 0.3
"""
import argparse
from pathlib import Path

import cv2
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
COCO_VEHICLE = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
IMG_EXT = {".jpg", ".jpeg", ".png"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--weights", default="yolov8x.pt")
    p.add_argument("--splits", nargs="+", default=["train", "test"])
    p.add_argument("--slice", type=int, default=640, help="tile size (px)")
    p.add_argument("--overlap", type=float, default=0.25, help="tile overlap ratio")
    p.add_argument("--conf", type=float, default=0.30)
    p.add_argument("--match-threshold", type=float, default=0.5,
                   help="IOS threshold for merging duplicate boxes across tiles")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--preview", action="store_true", help="save images with boxes to runs/autolabel_preview/")
    p.add_argument("--overwrite", action="store_true", help="re-label images that already have a label file")
    args = p.parse_args()

    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=args.weights,
        confidence_threshold=args.conf,
        device=args.device,
    )

    for split in args.splits:
        img_dir = DATA / "images" / split
        lbl_dir = DATA / "labels" / split
        lbl_dir.mkdir(parents=True, exist_ok=True)
        prev_dir = ROOT / "runs" / "autolabel_preview" / split
        if args.preview:
            prev_dir.mkdir(parents=True, exist_ok=True)

        images = sorted(f for f in img_dir.iterdir() if f.suffix.lower() in IMG_EXT)
        print(f"[{split}] {len(images)} images")
        total = 0
        for i, img in enumerate(images, 1):
            out = lbl_dir / f"{img.stem}.txt"
            if out.exists() and not args.overwrite:
                continue

            kw = dict(image=str(img), detection_model=model)
            # sliced pass (small objects) + full-image pass (large objects), merged by SAHI
            res = get_sliced_prediction(
                **kw,
                slice_height=args.slice, slice_width=args.slice,
                overlap_height_ratio=args.overlap, overlap_width_ratio=args.overlap,
                perform_standard_pred=True,
                postprocess_type="GREEDYNMM",
                postprocess_match_metric="IOS",
                postprocess_match_threshold=args.match_threshold,
                verbose=0,
            )

            h, w = res.image_height, res.image_width
            lines, boxes = [], []
            for obj in res.object_prediction_list:
                if obj.category.id not in COCO_VEHICLE:
                    continue
                x1, y1, x2, y2 = obj.bbox.to_xyxy()
                x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                lines.append(f"0 {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
                boxes.append((int(x1), int(y1), int(x2), int(y2)))
            out.write_text("\n".join(lines) + ("\n" if lines else ""))
            total += len(lines)

            if args.preview:
                im = cv2.imread(str(img))
                for b in boxes:
                    cv2.rectangle(im, b[:2], b[2:], (0, 255, 0), 2)
                cv2.imwrite(str(prev_dir / img.name), im)

            if i % 20 == 0 or i == len(images):
                print(f"  {i}/{len(images)}  ({total} boxes so far)")
        print(f"[{split}] done: {total} boxes")


if __name__ == "__main__":
    main()
