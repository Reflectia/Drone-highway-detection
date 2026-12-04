"""Build CVAT import packages, one per video (= one CVAT task per video).

For each video, in data/cvat_package/<split>/<video>/ :
    images.zip                 frames (jpg, stored flat)  -> use to CREATE the task
    yolo11_annotations.zip     labels, CVAT "YOLO 1.1" format   -> Task menu > Upload annotations > YOLO 1.1
    cvat11_annotations.zip     labels, CVAT "CVAT 1.1" xml      -> fallback if the YOLO import complains

The CVAT task must have ONE label named exactly:  vehicle  (shape: rectangle).

Usage:
    python scripts/make_cvat_package.py --labels labels_v3 --split test
    python scripts/make_cvat_package.py --labels labels_v3 --split train
"""
import argparse
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import quoteattr

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMG_EXT = {".jpg", ".jpeg", ".png"}
LABEL = "vehicle"


def read_boxes(txt: Path, w: int, h: int):
    """YOLO txt -> list of (x1, y1, x2, y2) in pixels."""
    out = []
    if txt.exists():
        for line in txt.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--labels", default="labels_v3", help="folder under data/ with the labels to import")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="data/cvat_package", help="output folder, relative to the project root")
    ap.add_argument("--video", default=None, help="only videos whose id starts with this")
    ap.add_argument("--every", type=int, default=1, help="use frames 0, N, 2N, ... only")
    a = ap.parse_args()

    img_dir = ROOT / "data" / "images" / a.split
    lab_dir = ROOT / "data" / a.labels / a.split
    by_video = defaultdict(list)
    for f in sorted(img_dir.iterdir()):
        if f.suffix.lower() in IMG_EXT:
            by_video[f.stem.rsplit("_", 1)[0]].append(f)

    for vid, imgs in by_video.items():
        if a.video and not vid.startswith(a.video):
            continue
        imgs = imgs[::a.every]
        missing = [f.name for f in imgs if not (lab_dir / f"{f.stem}.txt").exists()]
        if missing:
            print(f"[skip] {vid}: {len(missing)}/{len(imgs)} frames have no label file yet in {lab_dir.name}")
            continue
        out = ROOT / a.out / a.split / vid
        out.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(out / "images.zip", "w", zipfile.ZIP_STORED) as z:
            for f in imgs:
                z.write(f, f.name)

        sizes = {f.name: Image.open(f).size for f in imgs}
        boxes = {f.name: read_boxes(lab_dir / f"{f.stem}.txt", *sizes[f.name]) for f in imgs}
        n_boxes = sum(len(b) for b in boxes.values())

        # --- YOLO 1.1 ---
        with zipfile.ZipFile(out / "yolo11_annotations.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("obj.names", f"{LABEL}\n")
            z.writestr("obj.data", "classes = 1\nnames = data/obj.names\ntrain = data/train.txt\nbackup = backup/\n")
            z.writestr("train.txt", "".join(f"data/obj_train_data/{f.name}\n" for f in imgs))
            for f in imgs:
                z.write(lab_dir / f"{f.stem}.txt", f"obj_train_data/{f.stem}.txt")

        # --- CVAT 1.1 xml ---
        xml = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>", "  <version>1.1</version>",
               "  <meta><task><mode>annotation</mode><labels><label>"
               f"<name>{LABEL}</name><type>rectangle</type></label></labels></task></meta>"]
        for i, f in enumerate(imgs):
            w, h = sizes[f.name]
            xml.append(f"  <image id=\"{i}\" name={quoteattr(f.name)} width=\"{w}\" height=\"{h}\">")
            for x1, y1, x2, y2 in boxes[f.name]:
                xml.append(f'    <box label="{LABEL}" source="manual" occluded="0" '
                           f'xtl="{x1:.2f}" ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0"></box>')
            xml.append("  </image>")
        xml.append("</annotations>")
        with zipfile.ZipFile(out / "cvat11_annotations.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("annotations.xml", "\n".join(xml) + "\n")

        print(f"[ok] {vid}: {len(imgs)} frames, {n_boxes} boxes -> {out}")


if __name__ == "__main__":
    main()
