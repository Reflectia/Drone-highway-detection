"""FastestDet wrapper (baseline): ShuffleNetV2 + SPP neck + one stride-16 head, adapted to ONE class.

Architecture, loss idea and COCO weights are from https://github.com/dog-qiuqiu/FastestDet
(BSD 3-Clause, Copyright (c) 2022 xuehao.ma). The code below is a re-implementation, not an import of that repo.
Layer names are kept identical so the upstream COCO checkpoint loads.

Changes against the original:
  * single class: the class branch (cls_layers, softmax) is removed -> 234,058 params instead of 244,490
  * output = 5 channels [obj(sigmoid), tx, ty, tw, th]; score = obj
  * loss: classification term dropped; the IoU-aware objectness target is detached and clamped to >= 0,
    SIoU gets an eps against a zero centre distance, box filter uses >= (single positive no longer gives NaN),
    cells in row/column 0 are no longer skipped, W and H are handled separately
  * channel order: the upstream model was trained on BGR (cv2) images in [0,1] without mean/std,
    so the wrapper takes the project's RGB input and flips it to BGR itself
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import MAX_OBJ, ROOT

STRIDE = 16
COCO_WEIGHTS = ROOT / "weights" / "fastestdet_coco.pth"
IMAGENET_WEIGHTS = ROOT / "weights" / "shufflenetv2_imagenet.pth"


# ---------------------------------------------------------------- layers
class ShuffleV2Block(nn.Module):
    def __init__(self, inp, oup, mid_channels, *, ksize, stride):
        super().__init__()
        self.stride = stride
        pad = ksize // 2
        outputs = oup - inp
        self.branch_main = nn.Sequential(
            nn.Conv2d(inp, mid_channels, 1, 1, 0, bias=False), nn.BatchNorm2d(mid_channels), nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, ksize, stride, pad, groups=mid_channels, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.Conv2d(mid_channels, outputs, 1, 1, 0, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
        )
        if stride == 2:
            self.branch_proj = nn.Sequential(
                nn.Conv2d(inp, inp, ksize, stride, pad, groups=inp, bias=False), nn.BatchNorm2d(inp),
                nn.Conv2d(inp, inp, 1, 1, 0, bias=False), nn.BatchNorm2d(inp), nn.ReLU(inplace=True),
            )
        else:
            self.branch_proj = None

    @staticmethod
    def channel_shuffle(x):
        b, c, h, w = x.shape
        x = x.reshape(b * c // 2, 2, h * w).permute(1, 0, 2).reshape(2, -1, c // 2, h, w)
        return x[0], x[1]

    def forward(self, x):
        if self.stride == 1:
            x_proj, x = self.channel_shuffle(x)
            return torch.cat((x_proj, self.branch_main(x)), 1)
        return torch.cat((self.branch_proj(x), self.branch_main(x)), 1)


class ShuffleNetV2(nn.Module):
    def __init__(self, stage_repeats, stage_out_channels):
        super().__init__()
        c = stage_out_channels[1]
        self.first_conv = nn.Sequential(nn.Conv2d(3, c, 3, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        for i, (rep, name) in enumerate(zip(stage_repeats, ("stage2", "stage3", "stage4"))):
            out = stage_out_channels[i + 2]
            blocks = []
            for j in range(rep):
                blocks.append(ShuffleV2Block(c if j == 0 else c // 2, out, out // 2, ksize=3, stride=2 if j == 0 else 1))
                c = out
            setattr(self, name, nn.Sequential(*blocks))

    def forward(self, x):
        x = self.maxpool(self.first_conv(x))
        p1 = self.stage2(x)
        p2 = self.stage3(p1)
        p3 = self.stage4(p2)
        return p1, p2, p3


def _dw5_chain(c, n):
    """n x (depthwise 5x5, BN, ReLU) as ONE flat Sequential (layer indices must match the upstream checkpoint)."""
    layers = []
    for _ in range(n):
        layers += [nn.Conv2d(c, c, 5, 1, 2, groups=c, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class Conv1x1(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1x1 = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.conv1x1(x)


class Head(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv5x5 = nn.Sequential(
            nn.Conv2d(cin, cin, 5, 1, 2, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
            nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return self.conv5x5(x)


class SPP(nn.Module):
    def __init__(self, cin, c):
        super().__init__()
        self.Conv1x1 = Conv1x1(cin, c)
        self.S1, self.S2, self.S3 = _dw5_chain(c, 1), _dw5_chain(c, 2), _dw5_chain(c, 3)
        self.output = nn.Sequential(nn.Conv2d(c * 3, c, 1, bias=False), nn.BatchNorm2d(c))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.Conv1x1(x)
        y = torch.cat((self.S1(x), self.S2(x), self.S3(x)), 1)
        return self.relu(x + self.output(y))


class DetectHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1x1 = Conv1x1(c, c)
        self.obj_layers = Head(c, 1)
        self.reg_layers = Head(c, 4)

    def forward(self, x):
        x = self.conv1x1(x)
        return torch.cat((torch.sigmoid(self.obj_layers(x)), self.reg_layers(x)), 1)


# ---------------------------------------------------------------- model
class FastestDet(nn.Module):
    """Input: float RGB in [0,1], B x 3 x H x W with H, W multiples of 32.
    Output: B x 5 x H/16 x W/16 = [obj (sigmoid), tx, ty, tw, th] (raw box values, see decode)."""

    loss_names = ("iou", "obj")

    def __init__(self, init="coco", stride=STRIDE, train_size=512):
        """train_size = crop size used in training (config `imgsz`): the size head predicts a fraction of it, see decode.
        stride 16 = upstream design. stride 8 = finer grid: P1 is not pooled, P2 / P3 are upsampled x2 / x4
        (same layers and parameter count, 4x the neck + head compute)."""
        super().__init__()
        if stride not in (8, 16):
            raise ValueError(f"stride must be 8 or 16, got {stride!r}")
        self.stride = stride
        self.train_size = train_size
        chans = [-1, 24, 48, 96, 192]
        self.backbone = ShuffleNetV2([4, 8, 4], chans)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.upsample4 = nn.Upsample(scale_factor=4, mode="nearest")  # stride 8 only (no parameters)
        self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.SPP = SPP(sum(chans[-3:]), chans[-2])
        self.detect_head = DetectHead(chans[-2])  # one class: no class branch
        self._init_weights(init)

    def _init_weights(self, init):
        if init == "coco":
            sd = torch.load(COCO_WEIGHTS, map_location="cpu", weights_only=True)
            sd = {k: v for k, v in sd.items() if not k.startswith("detect_head.cls_layers")}
            self.load_state_dict(sd, strict=True)  # everything except the dropped class branch must match
        elif init == "imagenet":
            sd = torch.load(IMAGENET_WEIGHTS, map_location="cpu", weights_only=True)
            self.backbone.load_state_dict(sd, strict=True)
        elif init not in ("none", None):
            raise ValueError(f"init must be coco | imagenet | none, got {init!r}")

    def forward(self, x):
        assert x.shape[-1] % 32 == 0 and x.shape[-2] % 32 == 0, f"input {tuple(x.shape[-2:])} not a multiple of 32"
        x = x.flip(1)  # RGB -> BGR, as upstream
        p1, p2, p3 = self.backbone(x)
        if self.stride == 16:
            p = torch.cat((self.avg_pool(p1), p2, self.upsample(p3)), 1)
        else:
            p = torch.cat((p1, self.upsample(p2), self.upsample4(p3)), 1)
        return self.detect_head(self.SPP(p))

    # -- decoding -> boxes in input pixels
    def decode(self, out, k=300):
        """-> boxes B x K x 4 (xyxy, input pixels), scores B x K. Up to 4 neighbouring cells fire per object,
        so 4*k cells are kept; the NMS in infer.predict removes the duplicates."""
        out = out.float()
        b, _, h, w = out.shape
        obj = out[:, 0]
        gy, gx = torch.meshgrid(torch.arange(h, device=out.device), torch.arange(w, device=out.device), indexing="ij")
        s = self.stride
        cx = (out[:, 1].tanh() + gx) * s
        cy = (out[:, 2].tanh() + gy) * s
        # The loss trains w, h as a fraction of the TRAINING crop (train_size); scaling by the input size (w * s) would
        # inflate boxes by input / train_size (tile 640 vs crop 512 = x1.25).
        bw = out[:, 3].sigmoid() * self.train_size
        bh = out[:, 4].sigmoid() * self.train_size
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1).reshape(b, h * w, 4)
        scores, idx = obj.reshape(b, -1).topk(min(4 * k, h * w))
        return boxes.gather(1, idx[..., None].expand(-1, -1, 4)), scores

    # -- loss
    def loss(self, out, tb, mask):
        return fastestdet_loss(out, tb, mask)


def encode_targets(boxes, size):
    """boxes: (n,4) xyxy crop pixels -> (tb (MAX_OBJ,4) [cx,cy,w,h] / size, mask (MAX_OBJ,)). Module-level so
    DataLoader workers can pickle it."""
    tb = np.zeros((MAX_OBJ, 4), np.float32)
    mask = np.zeros(MAX_OBJ, np.float32)
    for k, (x1, y1, x2, y2) in enumerate(boxes[:MAX_OBJ]):
        tb[k] = ((x1 + x2) / 2 / size, (y1 + y2) / 2 / size, (x2 - x1) / size, (y2 - y1) / size)
        mask[k] = 1.0
    return tb, mask


def _siou(b1, b2, eps=1e-7):
    """SIoU between paired boxes in [cx, cy, w, h] format, n x 4 each (as in the upstream loss, + eps)."""
    b1_x1, b1_x2 = b1[:, 0] - b1[:, 2] / 2, b1[:, 0] + b1[:, 2] / 2
    b1_y1, b1_y2 = b1[:, 1] - b1[:, 3] / 2, b1[:, 1] + b1[:, 3] / 2
    b2_x1, b2_x2 = b2[:, 0] - b2[:, 2] / 2, b2[:, 0] + b2[:, 2] / 2
    b2_y1, b2_y2 = b2[:, 1] - b2[:, 3] / 2, b2[:, 1] + b2[:, 3] / 2
    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
    iou = inter / (w1 * h1 + w2 * h2 - inter + eps)
    cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
    ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
    s_cw = (b2_x1 + b2_x2 - b1_x1 - b1_x2) * 0.5
    s_ch = (b2_y1 + b2_y2 - b1_y1 - b1_y2) * 0.5
    sigma = (s_cw ** 2 + s_ch ** 2).pow(0.5) + eps
    sin_a1, sin_a2 = s_cw.abs() / sigma, s_ch.abs() / sigma
    sin_a = torch.where(sin_a1 > math.sqrt(2) / 2, sin_a2, sin_a1)
    angle_cost = torch.cos(torch.arcsin(sin_a.clamp(0, 1)) * 2 - math.pi / 2)
    gamma = angle_cost - 2
    dist_cost = 2 - torch.exp(gamma * (s_cw / (cw + eps)) ** 2) - torch.exp(gamma * (s_ch / (ch + eps)) ** 2)
    ow = (w1 - w2).abs() / torch.max(w1, w2).clamp(min=eps)
    oh = (h1 - h2).abs() / torch.max(h1, h2).clamp(min=eps)
    shape_cost = (1 - torch.exp(-ow)) ** 4 + (1 - torch.exp(-oh)) ** 4
    return iou - 0.5 * (dist_cost + shape_cost)


def fastestdet_loss(out, tb, mask):
    """out: B x 5 x H x W (model output), tb: B x K x 4 normalised [cx,cy,w,h], mask: B x K (1 = real box).
    Each GT is assigned to the 4 cells around its centre (floor + {0,1}); only candidates with IoU >= mean are
    kept; objectness target = their IoU (IoU-aware). Returns (loss, (iou_loss, obj_loss))."""
    out = out.float()
    B, _, H, W = out.shape
    pobj = out[:, 0]
    preg = out[:, 1:5].permute(0, 2, 3, 1)  # B,H,W,4
    tobj = torch.zeros_like(pobj)
    factor = torch.full_like(pobj, 0.75)
    iou_loss = out.new_zeros(())

    sel = mask > 0
    if sel.any():
        bidx = torch.arange(B, device=out.device)[:, None].expand_as(mask)[sel]  # n
        g = tb[sel].float() * torch.tensor([W, H, W, H], device=out.device)  # n x 4, grid units
        corner = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], device=out.device)
        gij = g[:, None, :2].long() + corner[None]  # n x 4 x 2 (gi, gj)
        ok = (gij[..., 0] < W) & (gij[..., 1] < H)
        gi, gj = gij[..., 0][ok], gij[..., 1][ok]
        b = bidx[:, None].expand(-1, 4)[ok]
        gbox = g[:, None, :].expand(-1, 4, -1)[ok]
        r = preg[b, gj, gi]
        pbox = torch.stack([r[:, 0].tanh() + gi, r[:, 1].tanh() + gj, r[:, 2].sigmoid() * W, r[:, 3].sigmoid() * H], 1)
        iou = _siou(pbox, gbox)
        f = iou >= iou.mean()
        b, gj, gi, iou = b[f], gj[f], gi[f], iou[f]
        iou_loss = (1.0 - iou).mean()
        tobj[b, gj, gi] = iou.detach().clamp(min=0)
        n = torch.bincount(b, minlength=B)
        factor[b, gj, gi] = (1.0 / (n[b].float() / (H * W))) * 0.25

    obj_loss = (F.smooth_l1_loss(pobj, tobj, reduction="none") * factor).mean()
    return iou_loss * 8 + obj_loss * 16, (iou_loss.item(), obj_loss.item())
