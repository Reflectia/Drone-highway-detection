"""Count how many boxes were deleted / added / modified when the pseudo-labels were corrected in CVAT.

Per frame, pseudo boxes (--old) and corrected boxes (--new) are matched one-to-one, greedily by IoU >= --iou.
  deleted  = pseudo box without a corrected match
  added    = corrected box without a pseudo match
  modified = matched pair with IoU < --modified-iou (box was moved or resized)
Only frames that have a label file in --new are used (e.g. 8968356 has 29 corrected frames, not 116).
A box that was moved/resized so much that IoU falls below --iou counts as one deletion plus one addition.

    python scripts/count_label_edits.py
    python scripts/count_label_edits.py --iou 0.3
"""
import argparse
import collections
import glob
import os
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def load(p):
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return np.zeros((0, 4))
    b = np.loadtxt(p, ndmin=2)[:, 1:5]
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)


def ious(a, B):
    ix = np.maximum(0, np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0])) * \
         np.maximum(0, np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]))
    return ix / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - ix + 1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--old", default="labels_v3", help="folder under data/ with the pseudo-labels")
    ap.add_argument("--new", default="labels_cvat", help="folder under data/ with the corrected labels")
    ap.add_argument("--iou", type=float, default=0.5, help="matching IoU")
    ap.add_argument("--modified-iou", type=float, default=0.95, help="matched pairs below this IoU count as modified")
    a = ap.parse_args()

    R = collections.defaultdict(lambda: np.zeros(5, int))  # pseudo, corrected, deleted, added, modified
    for sp in ("train", "test"):
        for f in sorted(glob.glob(str(DATA / a.new / sp / "*.txt"))):
            vid = os.path.basename(f).rsplit("_", 1)[0]
            C = load(f)
            P = load(f.replace(a.new, a.old))
            pairs = []
            if len(P) and len(C):
                for i, p in enumerate(P):
                    v = ious(p, C)
                    pairs += [(v[j], i, j) for j in np.where(v >= a.iou)[0]]
            used_p, used_c, mod = set(), set(), 0
            for s, i, j in sorted(pairs, reverse=True):
                if i in used_p or j in used_c:
                    continue
                used_p.add(i)
                used_c.add(j)
                mod += s < a.modified_iou
            R[(sp, vid)] += [len(P), len(C), len(P) - len(used_p), len(C) - len(used_c), mod]

    print(f"IoU {a.iou}: {a.old} -> {a.new}")
    print("| split | video | pseudo | corrected | deleted | added | modified |")
    print("|---|---|---|---|---|---|---|")
    tot = np.zeros(5, int)
    for (sp, vid), r in sorted(R.items()):
        print(f"| {sp} | {vid} | " + " | ".join(map(str, r)) + " |")
        tot += r
    print("| **total** | | " + " | ".join(map(str, tot)) + " |")
    print(f"deleted + added = {tot[2] + tot[3]}")


if __name__ == "__main__":
    main()
