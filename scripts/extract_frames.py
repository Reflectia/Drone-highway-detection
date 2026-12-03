"""Extract frames from videos at a fixed rate (default 6 fps).

Videos are read from data/<split>/ and frames are written to
data/images/<split>/<video_stem>_<frame_no>.jpg, so labels can later live in
the mirrored data/labels/<split>/ folder (YOLO layout).

Usage:
    python scripts/extract_frames.py                  # all splits, 6 fps
    python scripts/extract_frames.py --fps 3 --splits train
"""
import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}


def extract(video: Path, out_dir: Path, target_fps: float, quality: int) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  ! cannot open {video.name}")
        return 0
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(src_fps / target_fps, 1.0)  # may be fractional (e.g. 29.97/6)
    out_dir.mkdir(parents=True, exist_ok=True)

    idx, saved, next_keep = 0, 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx >= next_keep:
            name = f"{video.stem}_{saved:05d}.jpg"
            cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            saved += 1
            next_keep += step
        idx += 1
    cap.release()
    print(f"  {video.name}: {src_fps:.2f} fps, {idx} frames read -> {saved} saved")
    return saved


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--fps", type=float, default=6.0, help="frames per second to keep")
    p.add_argument("--splits", nargs="+", default=["train", "test"])
    p.add_argument("--quality", type=int, default=95, help="JPEG quality")
    args = p.parse_args()

    total = 0
    for split in args.splits:
        videos = sorted(v for v in (DATA / split).glob("*") if v.suffix.lower() in VIDEO_EXT)
        print(f"[{split}] {len(videos)} video(s)")
        for v in videos:
            total += extract(v, DATA / "images" / split, args.fps, args.quality)
    print(f"Done: {total} frames")


if __name__ == "__main__":
    main()
