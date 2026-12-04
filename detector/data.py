"""Dataset: random crops from full frames + CenterNet targets at stride 4."""
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent
IMG_EXT = {".jpg", ".jpeg", ".png"}
STRIDE = 4
MAX_OBJ = 256
GRAY = 114


def video_id(stem: str) -> str:
    return stem.rsplit("_", 1)[0]


def frame_index(path) -> int:
    """Frame number inside its video, from the file name <video id>_<frame>.jpg."""
    return int(Path(path).stem.rsplit("_", 1)[1])


def load_split(split: str, labels: str = "labels"):
    """All images of data/images/<split> that have a label file in data/<labels>/<split>. Boxes in pixels (xyxy)."""
    samples = []
    for img in sorted((ROOT / "data" / "images" / split).iterdir()):
        if img.suffix.lower() not in IMG_EXT:
            continue
        lbl = ROOT / "data" / labels / split / f"{img.stem}.txt"
        if not lbl.exists():
            continue
        w, h = Image.open(img).size
        rows = [r.split() for r in lbl.read_text().splitlines() if r.strip()]
        a = np.array([[float(v) for v in r[1:5]] for r in rows], dtype=np.float32).reshape(-1, 4)
        if len(a):
            boxes = np.stack([(a[:, 0] - a[:, 2] / 2) * w, (a[:, 1] - a[:, 3] / 2) * h,
                              (a[:, 0] + a[:, 2] / 2) * w, (a[:, 1] + a[:, 3] / 2) * h], 1)
        else:
            boxes = a
        samples.append(dict(path=str(img), vid=video_id(img.stem), boxes=boxes, size=(w, h)))
    return samples


def make_targets(boxes, size, stride=STRIDE):
    """boxes: (n,4) xyxy in crop pixels. Returns hm, ind, mask, wh, off."""
    g = size // stride
    hm = np.zeros((1, g, g), np.float32)
    ind = np.zeros(MAX_OBJ, np.int64)
    mask = np.zeros(MAX_OBJ, np.float32)
    wh = np.zeros((MAX_OBJ, 2), np.float32)
    off = np.zeros((MAX_OBJ, 2), np.float32)
    for k, (x1, y1, x2, y2) in enumerate(boxes[:MAX_OBJ]):
        cx, cy = (x1 + x2) / 2 / stride, (y1 + y2) / 2 / stride
        w, h = (x2 - x1) / stride, (y2 - y1) / stride
        ix, iy = min(max(int(cx), 0), g - 1), min(max(int(cy), 0), g - 1)
        sigma = max(0.6, (w + h) / 2 / 6)
        r = int(math.ceil(3 * sigma))
        y0, y1_, x0, x1_ = max(iy - r, 0), min(iy + r + 1, g), max(ix - r, 0), min(ix + r + 1, g)
        yy, xx = np.ogrid[y0:y1_, x0:x1_]
        gauss = np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2 * sigma ** 2))
        hm[0, y0:y1_, x0:x1_] = np.maximum(hm[0, y0:y1_, x0:x1_], gauss)
        ind[k], mask[k] = iy * g + ix, 1.0
        wh[k], off[k] = (w, h), (cx - ix, cy - iy)
    return hm, ind, mask, wh, off


class CropDataset(Dataset):
    def __init__(self, samples, size=512, length=1600, aug=True, center_p=0.7, scale_range=(0.6, 1.5),
                 encoder=None):
        """encoder(boxes_xyxy_crop_px, size) -> tuple of numpy targets for the model's loss (default: CenterNet).
        Must be a module-level function (DataLoader workers pickle it)."""
        self.encoder = encoder or make_targets
        self.samples, self.size, self.length, self.aug = samples, size, length, aug
        self.center_p, self.scale_range = center_p, scale_range

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        s = random.choice(self.samples)
        img = cv2.imread(s["path"])
        H, W = img.shape[:2]
        boxes, size = s["boxes"], self.size
        lo, hi = self.scale_range
        scale = math.exp(random.uniform(math.log(lo), math.log(hi))) if self.aug else 1.0
        if len(boxes) and random.random() < self.center_p:
            b = boxes[random.randrange(len(boxes))]
            j = size / scale * 0.3
            cx = (b[0] + b[2]) / 2 + random.uniform(-j, j)
            cy = (b[1] + b[3]) / 2 + random.uniform(-j, j)
        else:
            cx, cy = random.uniform(0, W), random.uniform(0, H)
        flip = self.aug and random.random() < 0.5
        tx, ty = size / 2 - scale * cx, size / 2 - scale * cy
        if flip:
            M = np.float32([[-scale, 0, size - tx], [0, scale, ty]])
        else:
            M = np.float32([[scale, 0, tx], [0, scale, ty]])
        patch = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(GRAY,) * 3)

        if len(boxes):
            xs = M[0, 0] * boxes[:, [0, 2]] + M[0, 2]
            ys = M[1, 1] * boxes[:, [1, 3]] + M[1, 2]
            b = np.stack([xs.min(1), ys.min(1), xs.max(1), ys.max(1)], 1)
            area0 = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            b = np.clip(b, 0, size)
            bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
            keep = (bw * bh > 0.5 * area0) & (bw >= 2) & (bh >= 2)
            b = b[keep]
        else:
            b = np.zeros((0, 4), np.float32)

        if self.aug:
            patch = self._photometric(patch)
        targets = self.encoder(b, size)
        x = torch.from_numpy(np.ascontiguousarray(patch[:, :, ::-1].transpose(2, 0, 1))).float() / 255.0
        return (x, *[torch.from_numpy(t) for t in targets])

    @staticmethod
    def _photometric(img):
        img = cv2.convertScaleAbs(img, alpha=random.uniform(0.7, 1.3), beta=random.uniform(-25, 25))
        if random.random() < 0.3:
            k = random.choice((3, 5))
            img = cv2.GaussianBlur(img, (k, k), 0)
        if random.random() < 0.3:
            ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, random.randint(30, 80)])
            if ok:
                img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return img
