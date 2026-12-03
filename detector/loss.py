import torch
import torch.nn.functional as F


def focal_loss(logits, gt):
    """CenterNet focal loss, normalised by the number of positives."""
    pred = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    pos_loss = (torch.log(pred) * (1 - pred) ** 2 * pos).sum()
    neg_loss = (torch.log(1 - pred) * pred ** 2 * (1 - gt) ** 4 * neg).sum()
    n = pos.sum().clamp(min=1)
    return -(pos_loss + neg_loss) / n


def gather_at(reg, ind):
    """reg: B x C x H x W, ind: B x K (flat cell index) -> B x K x C."""
    b, c = reg.shape[:2]
    flat = reg.float().reshape(b, c, -1)
    return flat.gather(2, ind[:, None, :].expand(-1, c, -1)).permute(0, 2, 1)


def total_loss(hm_logits, reg, hm_gt, ind, mask, wh_gt, off_gt, w_wh=0.1, w_off=1.0):
    l_hm = focal_loss(hm_logits, hm_gt)
    pr = gather_at(reg, ind)
    m = mask.unsqueeze(-1)
    n = mask.sum().clamp(min=1)
    l_wh = (F.l1_loss(pr[..., :2], wh_gt, reduction="none") * m).sum() / n
    l_off = (F.l1_loss(pr[..., 2:], off_gt, reduction="none") * m).sum() / n
    return l_hm + w_wh * l_wh + w_off * l_off, (l_hm.item(), l_wh.item(), l_off.item())
