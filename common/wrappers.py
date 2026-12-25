"""Give every baseline the same interface: RGB in [0, 1] -> {"logits": [B,1,H,W] building logit, ...}."""
from __future__ import annotations

import torch
import torch.nn as nn

from common.layers import IMAGENET_MEAN, IMAGENET_STD, pad_to_multiple


class NormalizedInput(nn.Module):
    """ImageNet normalisation and replicate padding to a multiple of 32."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def prepare(self, x: torch.Tensor):
        x, size = pad_to_multiple(x, 32)
        return (x - self.mean.to(x.dtype)) / self.std.to(x.dtype), size


class SingleLogit(NormalizedInput):
    """For networks with one foreground logit."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> dict:
        x, (h, w) = self.prepare(x)
        return {"logits": self.net(x)[..., :h, :w]}


class TwoClass(NormalizedInput):
    """For networks with (building, background) logits; the binary logit is their difference."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> dict:
        x, (h, w) = self.prepare(x)
        out = self.net(x)
        main = (out[0] if isinstance(out, tuple) else out)[..., :h, :w].float()
        return {"logits": main[:, :1] - main[:, 1:2]}
