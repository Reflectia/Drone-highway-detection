"""Distance estimate from box size (pinhole camera).

    f_px = (max(W, H) / 2) / tan(fov / 2)        fov is along the longer image side
    d    = f_px * L_ref / s_px                   s_px = longer side of the box, L_ref = reference car length

Assumptions / limitations (also written into every report):
  * the longer box side corresponds to a car length L_ref (default 4.5 m); trucks/buses (~12 m) are
    under-estimated in distance, motorcycles (~2 m) over-estimated, and a car seen from behind/front
    (apparent size ~ width 1.8 m) is over-estimated in distance;
  * result is slant range from the camera (not ground distance), no lens distortion, no camera tilt model;
  * the FOV is a guess unless set per video in configs/camera.json.

Settings in configs/camera.json: "default" applies to every video, "videos": {"<video id>": {...}} overrides it per
video. Top level "distance_bins_m": [200, 400] sets the distance bin edges. All optional:
  fov_deg         known FOV (deg, along the longer side). Used in every row of the report, the 60/90 deg
                  sensitivity sweep only applies to videos without it.
  car_length_m    reference vehicle length.
  time_window_s   top-down videos whose height changes: distance follows the median box size of the labelled
                  vehicles within +-time_window_s seconds of each frame (0 / absent = one constant distance).
  view            "auto" (default), "topdown" or "oblique": which distance model the video uses. auto = decided from
                  the labelled boxes (size-vs-image-row trend, see the oblique_* settings); the other two force it.
  oblique_min_r2, oblique_min_ratio, min_boxes, min_size_px
                  auto-detection thresholds (R2 of the size-vs-row fit, size ratio between the 90th and 10th
                  percentile row, labelled boxes needed to fit at all) and the floor of the fitted size in px.
                  Usually set once under "default".
  distance_m      top-down videos with a known height: [[t_s, metres], ...], linear interpolation over the video
                  time (frame number / fps). Independent of the FOV, takes priority over time_window_s.
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CFG = Path(__file__).resolve().parent.parent / "configs" / "camera.json"
DEFAULT_EDGES = (200.0, 400.0)


@dataclass(frozen=True)
class Camera:
    fov_deg: float = 74.0
    car_length_m: float = 4.5
    fov_known: bool = False          # True when fov_deg was set for this video in camera.json
    time_window_s: float = 0.0       # >0: per-frame distance from a sliding window (top-down videos)
    distance_m: tuple = ()           # ((t_s, metres), ...) known distance over time (top-down videos)
    view: str = "auto"               # auto | topdown | oblique
    oblique_min_r2: float = 0.25
    oblique_min_ratio: float = 1.5
    min_boxes: int = 30
    min_size_px: float = 3.0


def dist_bins():
    """[(label, lo, hi), ...] from "distance_bins_m" in camera.json (default 200, 400 m)."""
    cfg = json.loads(CFG.read_text()) if CFG.exists() else {}
    e = [0.0] + sorted(float(x) for x in cfg.get("distance_bins_m", DEFAULT_EDGES)) + [math.inf]
    return [((f"{e[i]:g}-{e[i + 1]:g}m" if e[i + 1] != math.inf else f">{e[i]:g}m"), e[i], e[i + 1])
            for i in range(len(e) - 1)]


def load_camera(vid: str) -> Camera:
    cfg = json.loads(CFG.read_text()) if CFG.exists() else {}
    own = cfg.get("videos", {}).get(vid, {})
    d = {**cfg.get("default", {}), **own}
    kf = tuple(sorted((float(t), float(m)) for t, m in d.get("distance_m", [])))
    return Camera(float(d.get("fov_deg", 74.0)), float(d.get("car_length_m", 4.5)), "fov_deg" in own,
                  float(d.get("time_window_s", 0.0)), kf, str(d.get("view", "auto")),
                  float(d.get("oblique_min_r2", 0.25)), float(d.get("oblique_min_ratio", 1.5)),
                  int(d.get("min_boxes", 30)), float(d.get("min_size_px", 3.0)))


def focal_px(cam: Camera, w: int, h: int) -> float:
    return max(w, h) / 2 / math.tan(math.radians(cam.fov_deg) / 2)


def distance_m(boxes, cam: Camera, w: int, h: int):
    """boxes (n,4) xyxy pixels -> distance in metres (n,)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    s = np.maximum(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]), 1e-6)
    return focal_px(cam, w, h) * cam.car_length_m / s


def px_for_distance(d_m: float, cam: Camera, w: int, h: int) -> float:
    """Box size (px) of a reference car at distance d_m."""
    return focal_px(cam, w, h) * cam.car_length_m / d_m
