"""FPN-PVT: a Panoptic-FPN decoder on the same PVT-v2-B2 encoder as CBRNet++.

It keeps CBRNet++'s semantic supervision (auxiliary and truncated-SDF heads) but has no context block,
detail stream, router or point refiner, so the gap to CBRNet++ is what the decoder and refiner add.
"""
from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.layers import IMAGENET_MEAN, IMAGENET_STD, ConvGNAct, pad_to_multiple, resize
from common.losses import FPNLoss

PRECISION = "fp16"


class FPNDecoder(nn.Module):
    def __init__(self, in_chs, dim: int = 128):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, dim, 1) for c in in_chs])
        self.smooth = nn.ModuleList([nn.Conv2d(dim, dim, 3, padding=1) for _ in in_chs])
        self.branches = nn.ModuleList(
            [nn.ModuleList([ConvGNAct(dim, dim, 3) for _ in range(max(1, i))]) for i in range(4)])

    def forward(self, feats):
        lat = [layer(f) for layer, f in zip(self.lateral, feats)]
        pyr = list(lat)
        for i in (2, 1, 0):
            pyr[i] = lat[i] + F.interpolate(pyr[i + 1], size=lat[i].shape[-2:], mode="nearest")
        pyr = [conv(p) for conv, p in zip(self.smooth, pyr)]
        ref, merged = pyr[0].shape[-2:], 0
        for i, (blocks, x) in enumerate(zip(self.branches, pyr)):
            for block in blocks:
                x = block(x)
                if i > 0:
                    x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            merged = merged + resize(x, ref)
        return merged, pyr[2]


class FPNPVT(nn.Module):
    def __init__(self, pretrained: bool = True, drop_path_rate: float = 0.1, dim: int = 128):
        super().__init__()
        self.encoder = timm.create_model("pvt_v2_b2", pretrained=pretrained, features_only=True,
                                         out_indices=(0, 1, 2, 3), drop_path_rate=drop_path_rate)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.decoder = FPNDecoder(list(self.encoder.feature_info.channels()), dim)
        self.coarse_head = nn.Sequential(ConvGNAct(dim, dim, 3), nn.Conv2d(dim, 1, 1))
        self.aux_head = nn.Conv2d(dim, 1, 1)
        self.sdf_head = nn.Sequential(ConvGNAct(dim, dim // 2, 3), nn.Conv2d(dim // 2, 1, 1))

    def forward(self, x):
        x, (h0, w0) = pad_to_multiple(x, 32)
        xn = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)
        fused, p3 = self.decoder(self.encoder(xn))
        logits = resize(self.coarse_head(fused), x.shape[-2:])[..., :h0, :w0]
        out = {"logits": logits, "coarse_logits": logits}
        if self.training:
            out["aux_logits"] = self.aux_head(p3)[..., :math.ceil(h0 / 16), :math.ceil(w0 / 16)]
            out["sdf"] = torch.tanh(self.sdf_head(fused))[..., :math.ceil(h0 / 4), :math.ceil(w0 / 4)]
        return out


def build(pretrained: bool = True):
    return FPNPVT(pretrained), FPNLoss(), lambda name: name.startswith("encoder.")
