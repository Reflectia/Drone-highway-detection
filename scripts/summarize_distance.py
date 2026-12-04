"""Distance-bin table from runs/<name>/report_*.json (one row per run and distance bin, at the configured FOV row).

Usage:
    python scripts/summarize_distance.py cn050_val_8968356 fd_val_8968356:report_train_s1.5 ...
    python scripts/summarize_distance.py --fov 60 ...      # another FOV row of the sweep (60 / 74 / 90)
"""
import argparse
import json
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--report", default="report_train")
    ap.add_argument("--fov", default="74")
    a = ap.parse_args()
    print("| run | distance bin | GT | AP50 | detection rate | precision | false alarms/min | tracks detected | TTFD median, s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for spec in a.runs:
        name, _, rep = spec.partition(":")
        f = RUNS / name / f"{rep or a.report}.json"
        if not f.exists():
            print(f"| {spec} | (no report) | | | | | | | |")
            continue
        res = json.loads(f.read_text())
        key = next((k for k in res["distance"] if k.startswith(f"FOV {a.fov} ")), None)
        label = f"{name} ({rep.replace(a.report, '').strip('_')})" if rep else name
        for b, r in res["distance"][key].items():
            if r["n_gt"] == 0:
                continue
            print(f"| {label} | {b} | {r['n_gt']} | {r['AP50']:.3f} | {r['detection_rate']:.3f} | {r['precision']:.3f} | "
                  f"{r['false_alarms_per_min']:.0f} | {r['tracks_detected']:.2f} | {r['ttfd_median_s']:.2f} |")


if __name__ == "__main__":
    main()
