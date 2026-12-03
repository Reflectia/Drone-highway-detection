"""Experiment config (configs/experiment.yaml): which model to train / test and with which settings.

Priority for every setting (highest first):  command line  >  train:/test: section  >  models.<name> section  >  defaults.
A value of null in the config means "not set here, use the next level".
"""
from pathlib import Path

import yaml

from .data import ROOT
from .registry import RUN_KEYS

DEFAULT_CONFIG = ROOT / "configs" / "experiment.yaml"

DEFAULTS = {
    "train": dict(model="centernet", val=["none"], epochs=60, iters=100, batch=16, imgsz=512, lr=2e-3, workers=4,
                  overfit=0, val_every=5, scale=1.0, thr=0.3, tile=640, labels="labels_cvat", name=None),
    "test": dict(model="centernet", weights=None, split="test", video=None, labels="labels_cvat", scale=1.0,
                 thr=0.3, tile=640, fps=6.0),
}


def load_config(path=None):
    path = Path(path) if path else DEFAULT_CONFIG
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg.setdefault("models", {})
    return cfg


def model_spec(cfg, name):
    models = cfg["models"]
    if name not in models:
        raise SystemExit(f"model {name!r} is not defined in the config; available: {sorted(models)}")
    return {"name": name, **models[name]}


def resolve(cfg, section, cli):
    """-> flat dict of settings for 'train' or 'test'. cli: only the options the user really typed."""
    s = dict(DEFAULTS[section])
    sec = {k: v for k, v in (cfg.get(section) or {}).items() if v is not None}
    name = cli.get("model") or sec.get("model") or s["model"]
    spec = model_spec(cfg, name)
    s.update({k: spec[k] for k in RUN_KEYS if k in spec and k in s})  # model defaults
    s.update(sec)  # section values
    s.update(cli)  # command line
    s["model"] = name
    return s, spec
