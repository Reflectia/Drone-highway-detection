"""Tiled inference + peak decoding."""
import cv2
import numpy as np
import torch
from torchvision.ops import nms

GRAY = 114


@torch.no_grad()
def predict(model, img_bgr, device="cuda", tile=640, overlap=0.25, scale=1.0, thr=0.05,
            nms_iou=0.5, batch=8, k=300):
    """Returns (boxes Nx4 xyxy in original image pixels, scores N)."""
    H0, W0 = img_bgr.shape[:2]
    img = cv2.resize(img_bgr, (round(W0 * scale), round(H0 * scale))) if scale != 1 else img_bgr
    H, W = img.shape[:2]
    step = int(tile * (1 - overlap))
    xs = list(range(0, max(W - int(tile * overlap), 1), step))
    ys = list(range(0, max(H - int(tile * overlap), 1), step))
    origins = [(x, y) for y in ys for x in xs]

    all_b, all_s = [], []
    use_amp = str(device).startswith("cuda")
    for i in range(0, len(origins), batch):
        crops = []
        for x, y in origins[i:i + batch]:
            c = img[y:y + tile, x:x + tile]
            ph, pw = tile - c.shape[0], tile - c.shape[1]
            if ph or pw:
                c = cv2.copyMakeBorder(c, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(GRAY,) * 3)
            crops.append(c[:, :, ::-1])
        t = torch.from_numpy(np.ascontiguousarray(np.stack(crops))).to(device).permute(0, 3, 1, 2).float() / 255.0
        with torch.autocast(device_type="cuda", enabled=use_amp):
            out = model(t)
        boxes, scores = model.decode(out, k)  # every model decodes its own output
        for j, (x, y) in enumerate(origins[i:i + batch]):
            keep = scores[j] >= thr
            b = boxes[j][keep] + torch.tensor([x, y, x, y], device=boxes.device, dtype=boxes.dtype)
            all_b.append(b)
            all_s.append(scores[j][keep])
    b, s = torch.cat(all_b), torch.cat(all_s)
    if len(b) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    b[:, [0, 2]] = b[:, [0, 2]].clamp(0, W)
    b[:, [1, 3]] = b[:, [1, 3]].clamp(0, H)
    ok = ((b[:, 2] - b[:, 0]) >= 1) & ((b[:, 3] - b[:, 1]) >= 1)
    b, s = b[ok], s[ok]
    keep = nms(b, s, nms_iou)
    return (b[keep] / scale).cpu().numpy(), s[keep].cpu().numpy()
