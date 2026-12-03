import cv2
import numpy as np

from .infer import predict

SIZE_BINS = [("<12", 0, 12), ("12-32", 12, 32), (">32", 32, 1e9)]


def iou_matrix(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)

    def area(x):
        return (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])

    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def evaluate(preds, gts, thr=0.3, iou_thr=0.5):
    """preds: list of (boxes, scores); gts: list of boxes (n,4). Greedy matching by score, IoU>=iou_thr."""
    recs = []  # (score, is_tp)
    n_gt = sum(len(g) for g in gts)
    gt_sizes, gt_hit = [], []  # per GT: max side, score of matching prediction (or -1)
    for (pb, ps), g in zip(preds, gts):
        order = np.argsort(-ps)
        pb, ps = pb[order], ps[order]
        matched = np.full(len(g), -1.0)
        ious = iou_matrix(pb, g) if len(pb) and len(g) else np.zeros((len(pb), len(g)))
        for i in range(len(pb)):
            tp = False
            if len(g):
                cand = np.where((matched < 0) & (ious[i] >= iou_thr))[0]
                if len(cand):
                    matched[cand[np.argmax(ious[i][cand])]] = ps[i]
                    tp = True
            recs.append((float(ps[i]), tp))
        if len(g):
            gt_sizes.extend(np.maximum(g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]))
            gt_hit.extend(matched)
    out = {"n_gt": n_gt}
    if recs:
        recs.sort(key=lambda r: -r[0])
        flags = np.array([r[1] for r in recs])
        tp, fp = np.cumsum(flags), np.cumsum(~flags)
        rec, prec = tp / max(n_gt, 1), tp / np.maximum(tp + fp, 1)
        mrec = np.concatenate([[0], rec, [1]])
        mpre = np.concatenate([[0], prec, [0]])
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        out["AP50"] = float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())
    else:
        out["AP50"] = 0.0
    sel = [r for r in recs if r[0] >= thr]
    ntp = sum(r[1] for r in sel)
    out["precision"] = ntp / max(len(sel), 1)
    out["recall"] = ntp / max(n_gt, 1)
    gt_sizes, gt_hit = np.array(gt_sizes), np.array(gt_hit)
    for name, lo, hi in SIZE_BINS:
        m = (gt_sizes >= lo) & (gt_sizes < hi)
        out[f"recall{name}"] = float((gt_hit[m] >= thr).sum() / m.sum()) if m.sum() else float("nan")
        out[f"n{name}"] = int(m.sum())
    return out


def evaluate_samples(model, samples, device="cuda", thr=0.3, **pred_kw):
    model.eval()
    preds, gts = [], []
    for s in samples:
        img = cv2.imread(s["path"])
        preds.append(predict(model, img, device, thr=0.01, **pred_kw))
        gts.append(s["boxes"])
    return evaluate(preds, gts, thr=thr)


def fmt(m):
    sizes = "  ".join(f"R{n}={m[f'recall{n}']:.3f}(n={m[f'n{n}']})" for n, _, _ in SIZE_BINS)
    return f"AP50={m['AP50']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}  | {sizes}"
