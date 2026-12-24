"""Train. The model is chosen in configs/experiment.yaml (train.model) or with --model. Examples:
  python -m detector.train --overfit 20 --epochs 40          # sanity: loss -> ~0
  python -m detector.train --val 3405804-hd_1920_1080_30fps  # leave-one-video-out
  python -m detector.train --val none --epochs 80            # final, all train videos
  python -m detector.train --model fastestdet --overfit 8    # other model, same commands
Every option given here overrides configs/experiment.yaml.
"""
import argparse
import random
import time

import torch
from torch.utils.data import DataLoader

from .config import load_config, resolve
from .data import ROOT, CropDataset, load_split
from .metrics import evaluate_samples, fmt
from .model import count_params
from .registry import MAX_PARAMS, build_model, save_checkpoint, target_encoder


def parse_cli():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter,
                                argument_default=argparse.SUPPRESS)  # only options really typed end up in args
    p.add_argument("--config", default=None, help="config file (default configs/experiment.yaml)")
    p.add_argument("--model", help="model name from the config's `models:`")
    p.add_argument("--val", nargs="+", help="video id(s) to hold out, or 'none'")
    p.add_argument("--epochs", type=int)
    p.add_argument("--iters", type=int, help="steps per epoch")
    p.add_argument("--batch", type=int)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--workers", type=int)
    p.add_argument("--backbone", help="centernet only: timm backbone name")
    p.add_argument("--no-pretrained", action="store_true", help="random init (centernet: no ImageNet; fastestdet: init none)")
    p.add_argument("--overfit", type=int, help="train on N frames, no augmentation")
    p.add_argument("--val-every", type=int)
    p.add_argument("--eval-scale", type=float, dest="scale")
    p.add_argument("--tile", type=int)
    p.add_argument("--thr", type=float)
    p.add_argument("--name")
    p.add_argument("--labels", help="labels folder under data/")
    return vars(p.parse_args())


def main():
    cli = parse_cli()
    cfg = load_config(cli.pop("config", None))
    backbone, no_pre = cli.pop("backbone", None), cli.pop("no_pretrained", False)
    a, spec = resolve(cfg, "train", cli)
    if backbone:
        spec["backbone"] = backbone
    if no_pre:
        spec["pretrained"], spec["init"] = False, "none"
    spec["imgsz"] = a["imgsz"]  # crop size actually used (CLI wins); stored in the checkpoint, FastestDet.decode needs it
    random.seed(0)
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    samples = load_split("train", a["labels"])
    assert samples, f"no labelled images in data/{a['labels']}/train"
    vids = sorted({s["vid"] for s in samples})
    print("videos:", vids)
    val = a["val"]
    if a["overfit"]:
        train_s = random.Random(0).sample(samples, a["overfit"])
        val_s = train_s
    elif val != ["none"]:
        assert all(v in vids for v in val), f"val must be from {vids}"
        train_s = [s for s in samples if s["vid"] not in val]
        val_s = [s for s in samples if s["vid"] in val]
    else:
        train_s, val_s = samples, []
    print(f"train frames: {len(train_s)}  val frames: {len(val_s)}")

    model = build_model(spec).to(dev)
    n = count_params(model)
    print(f"model: {a['model']} ({spec['type']})  parameters: {n:,}")
    assert n < MAX_PARAMS, f"{n} params >= {MAX_PARAMS}"

    tag = "overfit" if a["overfit"] else ("final" if val == ["none"] else "val_" + "_".join(v[:7] for v in val))
    name = a["name"] or f"{a['model']}_{tag}"
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"settings: imgsz {a['imgsz']}  lr {a['lr']}  epochs {a['epochs']}  batch {a['batch']}  -> runs/{name}")

    iters, epochs, dl_workers = a["iters"], a["epochs"], a["workers"]
    ds = CropDataset(train_s, a["imgsz"], length=iters * a["batch"], aug=not a["overfit"], encoder=target_encoder(spec))
    dl = DataLoader(ds, a["batch"], shuffle=False, num_workers=dl_workers, drop_last=True,
                    persistent_workers=dl_workers > 0, pin_memory=dev == "cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=a["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a["lr"], total_steps=epochs * iters)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    names = model.loss_names

    best = -1.0
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        acc = [0.0] * (1 + len(names))
        for x, *tg in dl:
            x, tg = x.to(dev, non_blocking=True), [t.to(dev, non_blocking=True) for t in tg]
            with torch.autocast(device_type="cuda", enabled=dev == "cuda"):
                pred = model(x)
            loss, parts = model.loss(pred, *tg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            for i, v in enumerate((loss.item(), *parts)):
                acc[i] += v / iters
        detail = " ".join(f"{k} {v:.4f}" for k, v in zip(names, acc[1:]))
        msg = f"ep {ep:3d}  loss {acc[0]:.4f} ({detail})  {time.time() - t0:.0f}s"
        save_checkpoint(out / "last.pt", model, spec, a)
        if val_s and (ep % a["val_every"] == 0 or ep == epochs):
            m = evaluate_samples(model, val_s, dev, thr=a["thr"], scale=a["scale"], tile=a["tile"])
            msg += "\n      val: " + fmt(m)
            if m["AP50"] > best:
                best = m["AP50"]
                save_checkpoint(out / "best.pt", model, spec, a)
        print(msg, flush=True)


if __name__ == "__main__":
    main()
