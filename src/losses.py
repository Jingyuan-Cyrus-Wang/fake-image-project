"""Custom segmentation loss: Focal loss (Lin et al., ICCV 2017) + soft Dice loss (Milletari et al., 3DV 2016).

Why: in CASIA the median tampered region covers only 3.1 % of the image, so plain per-pixel BCE is dominated by
easy authentic pixels. Focal loss down-weights well-classified pixels; Dice directly optimises region overlap.

  focal = mean over pixels of (1 - p_t)^gamma * BCE         p_t = probability of the true class
  dice  = 1 - (2 * sum(p * y) + eps) / (sum(p) + sum(y) + eps)   computed over the whole batch, because
                                                                  authentic images have empty masks
  loss  = focal_weight * focal + dice_weight * dice
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, dice_weight=1.0, focal_weight=1.0, eps=1.0):
        super().__init__()
        self.gamma, self.wd, self.wf, self.eps = gamma, dice_weight, focal_weight, eps

    def forward(self, logits, target):
        logits, target = logits.float(), target.float()
        p = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p_t = p * target + (1 - p) * (1 - target)
        focal = ((1 - p_t) ** self.gamma * bce).mean()
        dice = 1 - (2 * (p * target).sum() + self.eps) / (p.sum() + target.sum() + self.eps)
        return self.wf * focal + self.wd * dice


def build_loss(name, cfg):
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "dice_focal":
        return DiceFocalLoss(cfg["focal_gamma"], cfg["dice_weight"], cfg["focal_weight"])
    raise ValueError(name)
