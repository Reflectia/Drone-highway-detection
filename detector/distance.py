"""Distance estimate from box size (pinhole camera).

    f_px = (max(W, H) / 2) / tan(fov / 2)        fov is along the longer image side
    d    = f_px * L_ref / s_px                   s_px = longer side of the box, L_ref = reference car length

Assumptions / limitations (also written into every report):
  * the longer box side corresponds to a car length L_ref (default 4.5 m); trucks/buses (~12 m) are
    under-estimated in distance, motorcycles (~2 m) over-estimated, and a car seen from behind/front
    (apparent size ~ width 1.8 m) is over-estimated in distance;
  * result is slant range from the camera (not ground distance), no lens distortion, no camera tilt model;
  * the FOV is a guess unless set per video in configs/camera.json.
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CFG = Path(__file__).resolve().parent.parent / "configs" / "camera.json"
DIST_BINS = [("0-200m", 0.0, 200.0), ("200-400m", 200.0, 400.0), (">400m", 400.0, math.inf)]


@dataclass(frozen=True)
class Camera:
    fov_deg: float = 74.0
    car_length_m: float = 4.5


def load_camera(vid: str) -> Camera:
    cfg = json.loads(CFG.read_text()) if CFG.exists() else {}
    d = {**cfg.get("default", {}), **cfg.get("videos", {}).get(vid, {})}
    return Camera(float(d.get("fov_deg", 74.0)), float(d.get("car_length_m", 4.5)))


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
