"""python -m detector.evaluate [--model fastestdet] [--weights runs/<name>/best.pt] [--split test] [--scale 1.5] [--thr 0.3]

The model and its weights come from configs/experiment.yaml (test.model, test.weights.<model>); options given here
override the file. Prints the report and writes runs/<name>/report_<split>.md and .json next to the weights."""
import argparse
import json
from pathlib import Path

import torch

from .config import load_config, resolve
from .data import ROOT, load_split
from .registry import load_checkpoint
from .report import analyze, collect_predictions, to_markdown


def main():
    p = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    p.add_argument("--config", default=None)
    p.add_argument("--model", help="model name from the config's `models:`")
    p.add_argument("--weights", help="checkpoint; default: test.weights.<model> from the config")
    p.add_argument("--split")
    p.add_argument("--video", nargs="+", help="only these video id(s)")
    p.add_argument("--labels", help="labels folder under data/")
    p.add_argument("--scale", type=float, help="upscale frames before tiling (small cars)")
    p.add_argument("--tile", type=int)
    p.add_argument("--thr", type=float)
    p.add_argument("--fps", type=float, help="frame rate the frames were extracted at")
    p.add_argument("--tag", help="suffix for the report file names, e.g. _s1.5 -> report_train_s1.5.md")
    cli = vars(p.parse_args())
    tag = cli.pop("tag", "")
    cfg = load_config(cli.pop("config", None))
    a, spec = resolve(cfg, "test", cli)

    weights = a["weights"]  # a path from --weights, or the config's per-model mapping
    if isinstance(weights, dict):
        weights = weights.get(a["model"])
    if not weights:
        raise SystemExit(f"no weights for model {a['model']!r}: set test.weights.{a['model']} in the config or pass --weights")
    weights = Path(weights) if Path(weights).is_absolute() else ROOT / weights
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(weights, dev)
    if ck["spec"]["type"] != spec["type"]:
        raise SystemExit(f"wrong weights: {weights} holds a {ck['spec']['type']!r} model, but the selected model "
                         f"{a['model']!r} is of type {spec['type']!r}")
    print(f"model: {a['model']} ({spec['type']})  weights: {weights}")

    samples = load_split(a["split"], a["labels"])
    if a["video"]:
        samples = [s for s in samples if s["vid"] in a["video"]]
    assert samples, "no labelled frames found"
    preds = collect_predictions(model, samples, dev, scale=a["scale"], tile=a["tile"])
    res = analyze(samples, preds, thr=a["thr"], fps=a["fps"])
    md = to_markdown(res, samples, a["thr"], a["fps"], a["scale"])
    print(md)
    out = weights.parent
    (out / f"report_{a['split']}{tag}.md").write_text(md, encoding="utf-8")
    (out / f"report_{a['split']}{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
