"""Bring CORRECTED labels back from CVAT (export format "YOLO 1.1", without images).

Each exported zip contains obj_train_data/<frame>.txt. They are copied to data/<out>/<split>/ (several zips,
e.g. one per video, can be passed together). Nothing in data/labels is overwritten unless you pass --out labels.

Usage:
    python scripts/from_cvat_export.py export_2836001.zip export_13722963.zip --split test
    python -m detector.evaluate --weights runs/<run>/best.pt --split test --labels labels_cvat
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("zips", nargs="+")
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", default="labels_cvat", help="folder under data/")
    a = ap.parse_args()

    dst = ROOT / "data" / a.out / a.split
    dst.mkdir(parents=True, exist_ok=True)
    frames = {f.stem for f in (ROOT / "data" / "images" / a.split).iterdir()}
    n_files = n_boxes = 0
    for zp in a.zips:
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                p = Path(name)
                if p.suffix != ".txt" or "obj_" not in name or not name.split("/")[-2].endswith("_data"):
                    continue
                if p.stem not in frames:
                    print(f"  ! {p.name}: no frame with this name in data/images/{a.split}, skipped")
                    continue
                lines = [l for l in z.read(name).decode().splitlines() if l.strip()]
                bad = [l for l in lines if l.split()[0] != "0"]
                assert not bad, f"{name}: unexpected class id in {bad[0]!r} (expected only 0 = vehicle)"
                (dst / p.name).write_text("\n".join(lines) + ("\n" if lines else ""))
                n_files += 1
                n_boxes += len(lines)
    missing = frames - {f.stem for f in dst.glob("*.txt")}
    print(f"copied {n_files} label files ({n_boxes} boxes) to {dst}")
    if missing:
        print(f"WARNING: {len(missing)} frames in data/images/{a.split} still have no label file, e.g. {sorted(missing)[:3]}")


if __name__ == "__main__":
    main()
