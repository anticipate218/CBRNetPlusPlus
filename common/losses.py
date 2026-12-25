"""Training losses of the baselines, all evaluated in float32 on a binary target [B,1,H,W].

Every loss takes the model's output dict and returns a scalar.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def lovasz_hinge(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Binary Lovasz hinge (Berman et al., CVPR 2018), averaged per image."""
    losses = []
    for lg, lb in zip(logits.flatten(1), labels.flatten(1)):
        errors = 1.0 - lg * (2.0 * lb - 1.0)
        errors_sorted, perm = torch.sort(errors, descending=True)
        gt = lb[perm]
        total = gt.sum()
        jaccard = 1.0 - (total - gt.cumsum(0)) / (total + (1.0 - gt).cumsum(0))
        if gt.numel() > 1:
            jaccard[1:] = jaccard[1:] - jaccard[:-1]
        losses.append(torch.dot(F.relu(errors_sorted), jaccard))
    return torch.stack(losses).mean()


def truncated_sdf(mask: torch.Tensor, tau: int = 8) -> torch.Tensor:
    """Truncated signed chessboard distance in [-1, 1], positive inside (iterated 3x3 erosion)."""
    inside = mask.float()
    outside = 1.0 - inside

    def depth(m):
        acc, cur = torch.zeros_like(m), m
        for _ in range(tau):
            cur = -F.max_pool2d(-cur, 3, stride=1, padding=1)
            acc = acc + cur
        return acc

    return ((depth(inside) + 1.0) * inside - (depth(outside) + 1.0) * outside) / float(tau + 1)


def _binary(target: torch.Tensor) -> torch.Tensor:
    return (target.float() > 0.5).float()


class BCELovasz(nn.Module):
    """Binary cross-entropy + Lovasz hinge (general networks, UAGLNet, DSAT-Net, SDSC-UNet)."""

    def forward(self, out: dict, target: torch.Tensor) -> torch.Tensor:
        with torch.autocast(target.device.type, enabled=False):
            target, logits = _binary(target), out["logits"].float()
            return F.binary_cross_entropy_with_logits(logits, target) + lovasz_hinge(logits, target)


class FPNLoss(nn.Module):
    """The semantic terms of the CBRNet++ loss: BCE + Lovasz + 0.2 aux BCE + 0.5 truncated-SDF L1."""

    def forward(self, out: dict, target: torch.Tensor) -> torch.Tensor:
        with torch.autocast(target.device.type, enabled=False):
            target, coarse = _binary(target), out["coarse_logits"].float()
            loss = F.binary_cross_entropy_with_logits(coarse, target) + lovasz_hinge(coarse, target)
            aux = F.interpolate(out["aux_logits"].float(), size=target.shape[-2:], mode="bilinear",
                                align_corners=False)
            sdf = out["sdf"].float()
            small = (F.interpolate(target, size=sdf.shape[-2:], mode="area") > 0.5).float()
            return (loss + 0.2 * F.binary_cross_entropy_with_logits(aux, target)
                    + 0.5 * F.l1_loss(sdf, truncated_sdf(small)))


class UANetLoss(nn.Module):
    """Sum of the pixel-mean cross-entropies of the four UANet heads (class 0 = building)."""

    def forward(self, out: dict, target: torch.Tensor) -> torch.Tensor:
        labels = (target[:, 0] < 0.5).long()
        return sum(F.cross_entropy(head.float(), labels) for head in out["heads"])


class BuildFormerLoss(nn.Module):
    """Label-smoothed cross-entropy + Dice over both classes (class 0 = building), as upstream."""

    def forward(self, out: dict, target: torch.Tensor) -> torch.Tensor:
        ids = (target[:, 0] < 0.5).long()
        logits = out["two_class"].float()
        ce = F.cross_entropy(logits, ids, reduction="none", label_smoothing=0.05)
        probs = logits.softmax(dim=1)
        truth = F.one_hot(ids, 2).movedim(-1, 1)
        axes = (0, 2, 3)
        count = truth.sum(axes)
        dice = (2 * (truth * probs).sum(axes) + 0.05) / (count + probs.sum(axes) + 0.05)
        return ce.mean() + ((1 - dice) * (count > 0)).mean()
