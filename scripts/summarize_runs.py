"""One markdown table comparing validation runs (reads runs/<name>.log and runs/<name>/report_*.json).

Usage:
    python scripts/summarize_runs.py cn050_val_8968356 cn075_val_8968356 cn100_val_8968356 fd_val_8968356
    python scripts/summarize_runs.py --report report_train ...      # which report json to read
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--report", default="report_train", help="json file name (without .json) inside each run folder")
    a = ap.parse_args()

    rows = []
    for spec in a.runs:  # "run" or "run:report_train_s1.5" (another report of the same run)
        name, _, rep_name = spec.partition(":")
        log = (RUNS / f"{name}.log")
        text = log.read_text(errors="ignore") if log.exists() else ""
        m = re.search(r"model: (\S+) \(\S+\)\s+parameters: ([\d,]+)", text)
        model, params = (m.group(1), m.group(2)) if m else ("?", "?")
        epochs = len(re.findall(r"^ep +\d+", text, re.M))
        vals = [float(x) for x in re.findall(r"val: AP50=([\d.]+)", text)]
        rep = RUNS / name / f"{rep_name or a.report}.json"
        r = json.loads(rep.read_text()) if rep.exists() else None
        label = f"{name} ({rep_name.replace(a.report, '').strip('_')})" if rep_name else name
        rows.append((label, model, params, epochs, max(vals) if vals else None, r))

    print("| run | model | params | epochs done | best val AP50 (training) | **AP50 (best.pt)** | detection rate | precision | "
          "false alarms/min | tracks detected | TTFD median, s | AP50 by size: >=28 / 14-28 / <14 px |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, model, params, ep, bv, r in rows:
        bvs = f"{bv:.3f}" if bv is not None else "-"
        if r is None:
            print(f"| {name} | {model} | {params} | {ep} | {bvs} | (no report yet) | | | | | | |")
            continue
        o = r["overall"]
        sz = [v["AP50"] for v in r["size"].values()]
        print(f"| {name} | {model} | {params} | {ep} | {bvs} | **{o['AP50']:.3f}** | {o['detection_rate']:.3f} | {o['precision']:.3f} | "
              f"{o['false_alarms_per_min']:.0f} | {o['tracks_detected']:.2f} | {o['ttfd_median_s']:.2f} | "
              f"{' / '.join(f'{x:.3f}' for x in sz)} |")


if __name__ == "__main__":
    main()
