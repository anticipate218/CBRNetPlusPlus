"""Small building blocks shared by CBRNet++ and FPN-PVT."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def group_norm(channels: int) -> nn.GroupNorm:
    for groups in (32, 16, 8, 4, 2):
        if channels % groups == 0 and channels // groups >= 2:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


class ConvGNAct(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, groups: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, padding=k // 2, groups=groups, bias=False),
            group_norm(out_ch),
            nn.GELU(),
        )


def resize(x: torch.Tensor, size) -> torch.Tensor:
    size = tuple(size.shape[-2:]) if isinstance(size, torch.Tensor) else tuple(size)
    if tuple(x.shape[-2:]) == size:
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def pad_to_multiple(x: torch.Tensor, multiple: int = 32):
    h, w = x.shape[-2:]
    ph, pw = (multiple - h % multiple) % multiple, (multiple - w % multiple) % multiple
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    return x, (h, w)


def point_sample(inp: torch.Tensor, coords: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
    """Sample [B,C,H,W] at (x, y) coordinates in [0, 1] of shape [B,N,2] -> [B,C,N]."""
    grid = (2.0 * coords - 1.0).unsqueeze(2).to(inp.dtype)
    return F.grid_sample(inp, grid, mode=mode, padding_mode="border", align_corners=False).squeeze(3)
