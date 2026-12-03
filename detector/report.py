"""Full evaluation report: overall, by box size (A), by distance with FOV sensitivity (B), using a
ground-plane size model (C) and marking top-down videos as distance N/A (D).

Metrics (single class -> mAP@0.5 == AP50):
  AP50                        all-point AP, IoU >= 0.5
  detection rate              TP / (TP + FN)            at score threshold `thr`
  precision                   TP / (TP + FP)            at score threshold `thr`
  false alarms / min          FP * 60 * fps / N_frames  (N_frames / fps = duration in s)
  time to first detection, s  per GT track: (first detected frame - first frame of track) / fps

Bin membership: a GT belongs to the bin of its own size/distance; a TP to the bin of its matched GT;
an unmatched prediction (FP) to the bin of its own box.
"""
import math
from collections import defaultdict

import cv2
import numpy as np

from .distance import DIST_BINS, Camera, focal_px, load_camera
from .infer import predict
from .metrics import iou_matrix

MIN_TRACK_LEN = 3   # frames
REF_LONG_SIDE = 1920
# A: box size bins (longer side, px, normalised to a 1920 px long image side)
SIZE_BINS = [("size >=28px", 28.0, math.inf, "~0-200 m"),
             ("size 14-28px", 14.0, 28.0, "~200-400 m"),
             ("size <14px", 0.0, 14.0, "~>400 m")]
MIN_SIZE_FIT = 3.0  # px, floor for the fitted size (avoids blow-up near the horizon)


def collect_predictions(model, samples, device="cuda", **pred_kw):
    model.eval()
    return [predict(model, cv2.imread(s["path"]), device, thr=0.01, **pred_kw) for s in samples]


def ap_from_records(scores, flags, n_gt):
    if not len(scores) or n_gt == 0:
        return 0.0
    o = np.argsort(-np.asarray(scores))
    f = np.asarray(flags)[o]
    tp, fp = np.cumsum(f), np.cumsum(~f)
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1)
    mrec, mpre = np.concatenate([[0], rec, [1]]), np.concatenate([[0], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[i + 1] - mrec[i]) * mpre[i + 1]).sum())


def build_tracks(frames, centers, sizes, gate=2.0):
    """Greedy nearest-centre association of GT boxes across consecutive frames."""
    tracks, active = [], []
    for ids in frames:
        pairs = []
        for ti, (tidx, c, s) in enumerate(active):
            for g in ids:
                d = np.hypot(*(centers[g] - c))
                if d < gate * max(s, sizes[g]):
                    pairs.append((d, ti, g))
        pairs.sort()
        used_t, used_g, new_active = set(), set(), []
        for d, ti, g in pairs:
            if ti in used_t or g in used_g:
                continue
            used_t.add(ti); used_g.add(g)
            tracks[active[ti][0]].append(g)
            new_active.append((active[ti][0], centers[g], sizes[g]))
        for g in ids:
            if g not in used_g:
                tracks.append([g])
                new_active.append((len(tracks) - 1, centers[g], sizes[g]))
        active = new_active
    return tracks


def match(samples, preds, iou_thr=0.5):
    """Greedy (by score) matching, once. Returns GT records, prediction records, tracks."""
    G, P, frame_ids = [], [], defaultdict(list)

    def rec(box, vid, w, h, **kw):
        s = max(box[2] - box[0], box[3] - box[1])
        return dict(vid=vid, size=float(s), sn=float(s) * REF_LONG_SIDE / max(w, h),
                    yc=float((box[1] + box[3]) / 2), c=np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]),
                    w=w, h=h, **kw)

    for fi, (s, (pb, ps)) in enumerate(zip(samples, preds)):
        w, h = s["size"]
        g = s["boxes"]
        base = len(G)
        for j in range(len(g)):
            G.append(rec(g[j], s["vid"], w, h, frame=fi, hit=-1.0))
        frame_ids[s["vid"]].append(list(range(base, base + len(g))))
        ious = iou_matrix(pb, g) if len(pb) and len(g) else np.zeros((len(pb), len(g)))
        taken = np.zeros(len(g), bool)
        for i in np.argsort(-ps):
            gid = -1
            if len(g):
                cand = np.where(~taken & (ious[i] >= iou_thr))[0]
                if len(cand):
                    j = cand[np.argmax(ious[i][cand])]
                    taken[j] = True
                    gid = base + j
                    G[gid]["hit"] = float(ps[i])
            P.append(rec(pb[i], s["vid"], w, h, score=float(ps[i]), gt=gid))
    centers = {i: g["c"] for i, g in enumerate(G)}
    sizes = {i: g["size"] for i, g in enumerate(G)}
    tracks = []
    for frames in frame_ids.values():
        tracks += [t for t in build_tracks(frames, centers, sizes) if len(t) >= MIN_TRACK_LEN]
    return G, P, tracks


def fit_geometry(G):
    """C/D: per video, robust linear fit  size = a*y + b  (ground-plane: apparent size ~ distance from horizon).
    'oblique' if the trend is strong enough to give distances, else 'topdown' (distance N/A)."""
    geo = {}
    for vid in sorted({g["vid"] for g in G}):
        rows = [g for g in G if g["vid"] == vid]
        if len(rows) < 30:
            geo[vid] = dict(kind="unknown", n=len(rows))
            continue
        y, s = np.array([g["yc"] for g in rows]), np.array([g["size"] for g in rows])
        keep = np.ones(len(y), bool)
        for _ in range(4):
            a, b = np.polyfit(y[keep], s[keep], 1)
            res = s - (a * y + b)
            mad = np.median(np.abs(res[keep] - np.median(res[keep]))) * 1.4826 + 1e-6
            keep = np.abs(res) < 3 * mad
        r2 = 1 - (res[keep] ** 2).sum() / max(((s[keep] - s[keep].mean()) ** 2).sum(), 1e-9)
        lo, hi = sorted([a * np.percentile(y, 10) + b, a * np.percentile(y, 90) + b])
        ratio = hi / lo if lo > 1e-3 else math.inf
        oblique = r2 >= 0.25 and ratio >= 1.5 and lo > 0
        geo[vid] = dict(kind="oblique" if oblique else "topdown", a=float(a), b=float(b), r2=float(r2),
                        ratio=float(min(ratio, 99)), median_size=float(np.median(s)), n=len(rows))
    return geo


def distance_of(r, geo, fov):
    """C: distance from the fitted (class-agnostic) size at the box's image row. NaN for top-down videos."""
    gm = geo[r["vid"]]
    if gm["kind"] == "unknown":
        return math.nan
    cam = load_camera(r["vid"])
    f = focal_px(Camera(fov, cam.car_length_m), r["w"], r["h"])
    if gm["kind"] == "topdown":  # D: all objects ~ same range = camera height, from the video's median box
        return f * cam.car_length_m / max(gm["median_size"], MIN_SIZE_FIT)
    return f * cam.car_length_m / max(gm["a"] * r["yc"] + gm["b"], MIN_SIZE_FIT)


def metrics_for(G, P, tracks, gin, pin, n_frames, thr, fps):
    """gin(g)->bool for GT records, pin(p)->bool for unmatched predictions."""
    n_gt = sum(1 for g in G if gin(g))
    recs = [(p["score"], p["gt"] >= 0) for p in P if (gin(G[p["gt"]]) if p["gt"] >= 0 else pin(p))]
    tp = sum(1 for sc, ok in recs if ok and sc >= thr)
    fp = sum(1 for sc, ok in recs if not ok and sc >= thr)
    ttfd, n_tr = [], 0
    for t in tracks:
        if not gin(G[t[0]]):
            continue
        n_tr += 1
        det = [G[g]["frame"] for g in t if G[g]["hit"] >= thr]
        if det:
            ttfd.append((min(det) - G[t[0]]["frame"]) / fps)
    nan = float("nan")
    return dict(
        n_gt=n_gt, AP50=ap_from_records([r[0] for r in recs], [r[1] for r in recs], n_gt),
        detection_rate=tp / n_gt if n_gt else nan, precision=tp / (tp + fp) if tp + fp else nan,
        false_alarms_per_min=fp * 60 * fps / max(n_frames, 1),
        n_tracks=n_tr, tracks_detected=len(ttfd) / n_tr if n_tr else nan,
        ttfd_mean_s=float(np.mean(ttfd)) if ttfd else nan, ttfd_median_s=float(np.median(ttfd)) if ttfd else nan)


def analyze(samples, preds, thr=0.3, fps=6.0, iou_thr=0.5):
    G, P, tracks = match(samples, preds, iou_thr)
    geo = fit_geometry(G)
    n = len(samples)
    res = {"overall": metrics_for(G, P, tracks, lambda g: True, lambda p: True, n, thr, fps), "size": {}, "distance": {},
           "geometry": geo}
    for name, lo, hi, nominal in SIZE_BINS:
        inb = lambda r, lo=lo, hi=hi: lo <= r["sn"] < hi
        res["size"][f"{name} ({nominal})"] = metrics_for(G, P, tracks, inb, inb, n, thr, fps)
    base = load_camera("").fov_deg
    for fov in sorted({60.0, base, 90.0}):
        key = f"FOV {fov:g} deg" + (" (assumed default)" if fov == base else "")
        for r in G + P:
            r["d"] = distance_of(r, geo, fov)
        res["distance"][key] = {}
        for name, lo, hi in DIST_BINS:
            inb = lambda r, lo=lo, hi=hi: lo <= r["d"] < hi  # NaN (top-down) is never in a bin
            res["distance"][key][name] = metrics_for(G, P, tracks, inb, inb, n, thr, fps)
    return res


HEAD = ("| {k} | GT | AP50 | detection rate | precision | false alarms/min | tracks | tracks detected | "
        "TTFD mean/median, s |\n|---|---|---|---|---|---|---|---|---|")


def _row(k, r):
    return (f"| {k} | {r['n_gt']} | {r['AP50']:.3f} | {r['detection_rate']:.3f} | {r['precision']:.3f} | "
            f"{r['false_alarms_per_min']:.1f} | {r['n_tracks']} | {r['tracks_detected']:.2f} | "
            f"{r['ttfd_mean_s']:.2f} / {r['ttfd_median_s']:.2f} |")


def to_markdown(res, samples, thr, fps, scale):
    vids = sorted({s["vid"] for s in samples})
    L = ["# Evaluation report", "",
         f"Frames: {len(samples)} | videos: {', '.join(vids)} | score thr: {thr} | frame rate: {fps} fps | "
         f"inference scale: {scale}", "", "## Overall", "", HEAD.format(k="all"), _row("all", res["overall"]), "",
         "## A. By box size (no FOV needed; size = longer box side at 1920 px image long side)", "",
         HEAD.format(k="size bin")] + [_row(k, r) for k, r in res["size"].items()]
    L += ["", "## C/D. By estimated distance (oblique: fitted size per image row; top-down: one distance per video)", ""]
    for fov, bins in res["distance"].items():
        L += [f"### {fov}", "", HEAD.format(k="range")] + [_row(k, r) for k, r in bins.items()] + [""]
    L += ["## Video geometry", ""]
    cam0 = load_camera("")
    for s in {s["vid"]: s for s in samples}.values():
        gm, (w, h) = res["geometry"][s["vid"]], s["size"]
        cam = load_camera(s["vid"])
        if gm["kind"] == "oblique":
            L.append(f"- `{s['vid']}` ({w}x{h}): OBLIQUE - box size grows with image row (R2={gm['r2']:.2f}, size ratio "
                     f"row90/row10 = {gm['ratio']:.1f}); distances come from the fitted size at the box's row, FOV {cam.fov_deg:g} deg assumed.")
        elif gm["kind"] == "topdown":
            alt = focal_px(cam, w, h) * cam.car_length_m / max(gm["median_size"], 1)
            L.append(f"- `{s['vid']}` ({w}x{h}): TOP-DOWN / no size-vs-row trend (R2={gm['r2']:.2f}, ratio {gm['ratio']:.1f}) -> "
                     f"every object gets ONE distance = camera height ~{alt:.0f} m (median box {gm['median_size']:.0f} px, "
                     "assumed FOV), so the whole video falls into a single distance bin.")
        else:
            L.append(f"- `{s['vid']}`: too few labelled objects ({gm['n']}) to fit geometry -> distance N/A.")
    L += ["", "## Assumptions", "",
          f"- FOV is NOT known; default {cam0.fov_deg:g} deg along the longer image side (`configs/camera.json`). The FOV table above "
          "shows how the distance bins change at 60 and 90 deg. Distance is proportional to the focal length.",
          f"- Reference vehicle length {cam0.car_length_m} m. The size model is fitted to the median labelled vehicle, so it is "
          "class-agnostic: trucks/buses/motorcycles do not shift their own distance.",
          "- Oblique videos: distance = f * L_ref / fitted_size(row). Top-down videos (no size-vs-row trend): one constant distance "
          "f * L_ref / median_size (the camera height; off-nadir slant is ignored). Needs a roughly flat scene; pinhole, no distortion. "
          "Both use the GT boxes of the video itself (calibration at evaluation time), so a video with few or wrong labels gets a wrong distance.",
          f"- Fitted size is floored at {MIN_SIZE_FIT:g} px; objects near the horizon are very uncertain.",
          "- A GT belongs to the bin of its own size/distance; a TP to its GT's bin; a FP to the bin of its own box.",
          "- Size bins: 28 px and 14 px are the 200 m / 400 m sizes of a 4.5 m car at 74 deg on a 1920 px long side; the "
          "metre labels next to them are nominal.",
          "- False alarms/min = FP * 60 * fps / N_frames (the plain FP*60/N_frames is only right at 1 fps).",
          "- Time to first detection needs object identity: GT tracks via greedy nearest-centre association between consecutive "
          f"frames (min {MIN_TRACK_LEN} frames). Tracks present in frame 0 count from frame 0. Only detected tracks enter the "
          "mean/median; read 'tracks detected' with it.",
          "- Labels are SAHI+YOLOv8x pseudo-labels unless corrected in CVAT: metrics measure agreement with them."]
    return "\n".join(L) + "\n"
