"""CenterNet-style single-class detector: timm backbone (stride 4/8/16) + light FPN -> stride-4 heads."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .loss import total_loss

STRIDE = 4
MAX_PARAMS = 500_000


def dw_block(c: int) -> nn.Sequential:
    """3x3 depthwise + 1x1 pointwise."""
    return nn.Sequential(
        nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
        nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
    )


class CenterNetLite(nn.Module):
    """Input: float RGB in [0,1], B x 3 x H x W with H, W multiples of 16.
    Output: (heatmap logits B x 1 x H/4 x W/4, regression B x 4 x H/4 x W/4)
    regression channels: [w, h] in grid cells, [dx, dy] sub-cell centre offset.
    """

    def __init__(self, backbone="mobilenetv3_small_050", pretrained=True, neck_ch=32):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3))
        assert self.backbone.feature_info.reduction() == [4, 8, 16], self.backbone.feature_info.reduction()
        # timm still builds (and runs) every stage after the last tapped one; drop the unused stride-32 stages.
        # Tapped feature i comes out of blocks[i], so keep blocks[:3 + 1]. Pretrained weights are already loaded.
        if hasattr(self.backbone, "blocks"):
            self.backbone.blocks = nn.Sequential(*list(self.backbone.blocks)[:4])
        chs = self.backbone.feature_info.channels()
        self.lat = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, neck_ch, 1, bias=False), nn.BatchNorm2d(neck_ch)) for c in chs)
        self.smooth = dw_block(neck_ch)
        self.head_blk = dw_block(neck_ch)
        self.hm = nn.Conv2d(neck_ch, 1, 1)
        self.reg = nn.Conv2d(neck_ch, 4, 1)
        nn.init.constant_(self.hm.bias, -torch.log(torch.tensor(0.9 / 0.1)).item())  # prior p = 0.1
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    stride = STRIDE
    loss_names = ("hm", "wh", "off")

    def forward(self, x):
        x = (x - self.mean) / self.std
        f4, f8, f16 = self.backbone(x)
        p = self.lat[2](f16)
        p = self.lat[1](f8) + F.interpolate(p, size=f8.shape[-2:], mode="nearest")
        p = self.lat[0](f4) + F.interpolate(p, size=f4.shape[-2:], mode="nearest")
        p = self.head_blk(self.smooth(p))
        return self.hm(p), self.reg(p)

    def decode(self, out, k=300):
        """out = forward() output -> boxes B x K x 4 (xyxy, input pixels), scores B x K."""
        hm_logits, reg = out
        hm = torch.sigmoid(hm_logits.float())
        hm = hm * (hm == F.max_pool2d(hm, 3, 1, 1)).float()  # peak = local max (NMS)
        b, _, h, w = hm.shape
        scores, idx = hm.reshape(b, -1).topk(min(k, h * w))
        ys, xs = (idx // w).float(), (idx % w).float()
        r = reg.float().reshape(b, 4, -1).gather(2, idx[:, None, :].expand(-1, 4, -1))
        bw, bh = r[:, 0].clamp(min=0) * STRIDE, r[:, 1].clamp(min=0) * STRIDE
        cx, cy = (xs + r[:, 2]) * STRIDE, (ys + r[:, 3]) * STRIDE
        return torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1), scores

    def loss(self, out, hm, ind, mask, wh, off):
        return total_loss(out[0], out[1], hm, ind, mask, wh, off)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
