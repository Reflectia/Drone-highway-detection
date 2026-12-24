"""Model registry: build a model by config name, save / load checkpoints that remember how the model was built.

To add a model: write a class with forward / decode / loss / loss_names, a module-level target encoder for the
dataset, and register both in TYPES.
"""
import torch

from .data import make_targets
from .fastestdet import FastestDet
from .fastestdet import encode_targets as fastestdet_encoder
from .model import CenterNetLite

MAX_PARAMS = 500_000
RUN_KEYS = ("imgsz", "lr", "tile", "scale", "thr")  # per-model run defaults; everything else is a build argument
# (exception: fastestdet also stores imgsz in the checkpoint spec, its decode needs the training crop size)

TYPES = {
    # type: (build function(build_kwargs, pretrained) -> nn.Module, dataset target encoder, build keys)
    "centernet": (lambda kw, pre: CenterNetLite(kw.get("backbone", "mobilenetv3_small_050"), pretrained=pre and kw.get("pretrained", True),
                                                neck_ch=kw.get("neck_ch", 32)),
                  make_targets, ("backbone", "pretrained", "neck_ch")),
    "fastestdet": (lambda kw, pre: FastestDet(init=kw.get("init", "coco") if pre else "none",
                                              stride=kw.get("stride", 16),
                                              train_size=kw.get("imgsz", 512)),
                   fastestdet_encoder, ("init", "stride", "imgsz")),
}


def _type(spec):
    t = spec.get("type")
    if t not in TYPES:
        raise ValueError(f"unknown model type {t!r}; available: {sorted(TYPES)}")
    return TYPES[t]


def build_model(spec, pretrained=True):
    """spec: one entry of `models:` in the config (type + build arguments). pretrained=False skips weight loading
    (used when a checkpoint is loaded afterwards)."""
    build, _, _ = _type(spec)
    return build(spec, pretrained)


def target_encoder(spec):
    return _type(spec)[1]


def build_spec(spec):
    """Only what is needed to rebuild the architecture (stored in checkpoints)."""
    _, _, keys = _type(spec)
    out = {"type": spec["type"], **{k: spec[k] for k in keys if k in spec}}
    if "name" in spec:
        out["name"] = spec["name"]
    return out


def save_checkpoint(path, model, spec, args):
    torch.save({"model": model.state_dict(), "spec": build_spec(spec), "args": args}, path)


def load_checkpoint(path, device="cpu"):
    """-> (model in eval-ready state with weights loaded, checkpoint dict). Also reads old CenterNet checkpoints."""
    ck = torch.load(path, map_location=device, weights_only=False)  # our own checkpoints (contain args dict)
    spec = ck.get("spec") or {"type": "centernet", "backbone": ck["backbone"]}
    model = build_model(spec, pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    return model, {**ck, "spec": spec}
