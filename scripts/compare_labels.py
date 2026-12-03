"""Compare two label sets (e.g. pseudo-labels vs manually corrected) and print markdown tables.

"new" is treated as the reference (ground truth), "old" as the labeler being judged:
  precision = old boxes that match a new box / all old boxes
  recall    = new boxes that an old box found / all new boxes
Matching: one-to-one, greedy by IoU, IoU >= 0.5. Only frames that have labels in BOTH folders are used.
Sizes = longer box side, normalised to a 1920 px long image side (same bins as the evaluation report);
use --raw-px for plain pixels.

Usage:
    python scripts/compare_labels.py --old labels_v3 --new labels_cvat --split test --video 2836001
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from detector.data import load_split  # noqa: E402
from detector.metrics import iou_matrix  # noqa: E402

BINS = [("<14 px", 0, 14), ("14-28 px", 14, 28), (">=28 px", 28, np.inf)]


def sizes(boxes, w, h, raw):
    if not len(boxes):
        return np.zeros(0)
    s = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    return s if raw else s * 1920 / max(w, h)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--old", required=True, help="labels folder under data/ (the labeler being judged)")
    ap.add_argument("--new", required=True, help="labels folder under data/ (reference, e.g. labels_cvat)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--video", nargs="+", default=None, help="video id prefix(es) to include")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--raw-px", action="store_true")
    a = ap.parse_args()

    new = {s["path"]: s for s in load_split(a.split, a.new)}
    old = {s["path"]: s for s in load_split(a.split, a.old)}
    keys = [k for k in new if k in old and (not a.video or any(new[k]["vid"].startswith(v) for v in a.video))]
    skipped = len([k for k in new if k not in old])
    if skipped:
        print(f"(note: {skipped} frames have new labels but no old labels, skipped)\n")
    if not keys:
        sys.exit("no frames with labels in both folders")

    tp = fp = fn = 0
    n_new = np.zeros(len(BINS), int); n_miss = np.zeros(len(BINS), int)
    n_old = np.zeros(len(BINS), int); n_false = np.zeros(len(BINS), int)
    for k in keys:
        o, n, (w, h) = old[k]["boxes"], new[k]["boxes"], new[k]["size"]
        so, sn = sizes(o, w, h, a.raw_px), sizes(n, w, h, a.raw_px)
        used_o, used_n = np.zeros(len(o), bool), np.zeros(len(n), bool)
        if len(o) and len(n):
            m = iou_matrix(o, n)
            ii, jj = np.where(m >= a.iou)
            for _, i, j in sorted(zip(m[ii, jj], ii, jj), reverse=True):
                if not used_o[i] and not used_n[j]:
                    used_o[i] = used_n[j] = True
        tp += used_n.sum(); fp += (~used_o).sum(); fn += (~used_n).sum()
        for b, (_, lo, hi) in enumerate(BINS):
            n_new[b] += ((sn >= lo) & (sn < hi)).sum(); n_miss[b] += ((sn >= lo) & (sn < hi) & ~used_n).sum()
            n_old[b] += ((so >= lo) & (so < hi)).sum(); n_false[b] += ((so >= lo) & (so < hi) & ~used_o).sum()

    print(f"{len(keys)} frames, `{a.old}` judged against `{a.new}`, IoU >= {a.iou}, "
          f"sizes in {'raw px' if a.raw_px else 'px at 1920 long side'}\n")
    print("| | Result |\n|---|---|")
    print(f"| Precision | {tp / max(tp + fp, 1):.2f} |")
    print(f"| Recall | {tp / max(tp + fn, 1):.2f} |")
    print(f"| Boxes: reference / judged | {tp + fn} / {tp + fp} |\n")
    print("| Box size | Reference boxes | Missed by the labeler | Judged boxes | False boxes |")
    print("|---|---|---|---|---|")
    for b, (name, _, _) in enumerate(BINS):
        print(f"| {name} | {n_new[b]} | {n_miss[b]} ({n_miss[b] / max(n_new[b], 1):.0%}) | "
              f"{n_old[b]} | {n_false[b]} ({n_false[b] / max(n_old[b], 1):.0%}) |")


if __name__ == "__main__":
    main()
