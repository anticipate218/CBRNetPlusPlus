"""CBRNet++: coarse-to-point refinement for building extraction.

A PVT-v2-B2 encoder-decoder predicts a coarse mask at stride 4. A point-wise MLP then re-predicts the
1/32 most uncertain pixels from the fused features and fixed Haar wavelet detail maps. An error router,
used in training only, learns where the coarse mask is wrong and chooses the training points.

Input: RGB [B,3,H,W] in [0, 1]; ImageNet normalisation happens inside the model.
Output: dict with "logits" (refined, full resolution) and "coarse_logits".
"""
from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.layers import (IMAGENET_MEAN, IMAGENET_STD, ConvGNAct, group_norm, pad_to_multiple,
                           point_sample, resize)


class HaarDWT(nn.Module):
    """One-level orthonormal 2-D Haar transform, [B,C,H,W] -> [B,4C,H/2,W/2] (lossless downsampling)."""

    def __init__(self):
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]])
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]])
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
        self.register_buffer("weight", torch.stack([ll, lh, hl, hh]).unsqueeze(1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if h % 2 or w % 2:
            x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
            h, w = x.shape[-2:]
        y = F.conv2d(x.reshape(b * c, 1, h, w), self.weight.to(x.dtype), stride=2)
        return y.reshape(b, c * 4, h // 2, w // 2)


class WaveletDetailStream(nn.Module):
    """RGB -> D2 (stride 2) and D4 (stride 4), downsampled only by the Haar transform."""

    def __init__(self, in_ch: int = 3, c2: int = 32, c4: int = 64):
        super().__init__()
        self.dwt = HaarDWT()
        self.s2 = nn.Sequential(ConvGNAct(in_ch * 4, c2, 1), ConvGNAct(c2, c2, 3, groups=c2), ConvGNAct(c2, c2, 1))
        self.s4 = nn.Sequential(ConvGNAct(c2 * 4, c4, 1), ConvGNAct(c4, c4, 3, groups=c4), ConvGNAct(c4, c4, 1))

    def forward(self, x: torch.Tensor):
        d2 = self.s2(self.dwt(x))
        return d2, self.s4(self.dwt(d2))


class GlobalContextBlock(nn.Module):
    """Self-attention and a 7x7 depthwise convolution in parallel, then an MLP (stride 32 only)."""

    def __init__(self, dim: int, heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        self.cpe = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.local = nn.Sequential(nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=False), group_norm(dim))
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.cpe(x)
        b, c, h, w = x.shape
        q = self.norm1(x.flatten(2).transpose(1, 2))
        a = self.attn(q, q, q, need_weights=False)[0].transpose(1, 2).reshape(b, c, h, w)
        x = x + a + self.local(x)
        t = x.flatten(2).transpose(1, 2)
        t = t + self.mlp(self.norm2(t))
        return t.transpose(1, 2).reshape(b, c, h, w)


class PyramidDecoder(nn.Module):
    """Top-down fusion of the four encoder stages into stride-4 features Z (and P3 for the aux head)."""

    def __init__(self, in_chs, dim: int = 128, heads: int = 4):
        super().__init__()
        self.lateral = nn.ModuleList([ConvGNAct(c, dim, 1) for c in in_chs])
        self.global_ctx = nn.Sequential(GlobalContextBlock(dim, heads))
        self.smooth = nn.ModuleList([ConvGNAct(dim, dim, 3) for _ in range(3)])
        self.fuse = nn.Sequential(ConvGNAct(dim * 4, dim, 1), ConvGNAct(dim, dim, 3))

    def forward(self, feats):
        f1, f2, f3, f4 = [layer(f) for layer, f in zip(self.lateral, feats)]
        p4 = self.global_ctx(f4)
        p3 = self.smooth[2](f3 + resize(p4, f3))
        p2 = self.smooth[1](f2 + resize(p3, f2))
        p1 = self.smooth[0](f1 + resize(p2, f1))
        return self.fuse(torch.cat([p1, resize(p2, p1), resize(p3, p1), resize(p4, p1)], dim=1)), p3


class CBRNetPP(nn.Module):
    def __init__(self, pretrained: bool = False, drop_path_rate: float = 0.2, selection: str = "uncertainty",
                 dim: int = 128, point_ratio: float = 1.0 / 32.0, train_points: int = 4096,
                 oversample: int = 3, importance_ratio: float = 0.75):
        super().__init__()
        if selection not in ("uncertainty", "router"):
            raise ValueError("selection must be 'uncertainty' or 'router'")
        self.selection, self.point_ratio = selection, point_ratio
        self.train_points, self.oversample, self.importance_ratio = train_points, oversample, importance_ratio
        self.encoder = timm.create_model("pvt_v2_b2", pretrained=pretrained, features_only=True,
                                         out_indices=(0, 1, 2, 3), drop_path_rate=drop_path_rate)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

        d = dim
        self.decoder = PyramidDecoder(list(self.encoder.feature_info.channels()), d)
        self.coarse_head = nn.Sequential(ConvGNAct(d, d, 3), nn.Conv2d(d, 1, 1))
        self.aux_head = nn.Conv2d(d, 1, 1)
        self.sdf_head = nn.Sequential(ConvGNAct(d, d // 2, 3), nn.Conv2d(d // 2, 1, 1))
        self.router = nn.Sequential(ConvGNAct(d + 2, 64, 3), ConvGNAct(64, 64, 3), nn.Conv2d(64, 1, 1))

        fd, c2, c4 = 64, 32, 64
        self.detail = WaveletDetailStream(3, c2, c4)
        self.fine4 = ConvGNAct(d + c4, fd, 3)
        self.fine2 = ConvGNAct(fd + c2, fd, 3)
        self.point_mlp = nn.Sequential(nn.Conv1d(fd + fd + d + 2, 256, 1), nn.GELU(),
                                       nn.Conv1d(256, 256, 1), nn.GELU(), nn.Conv1d(256, 1, 1))
        nn.init.zeros_(self.point_mlp[-1].weight)
        nn.init.zeros_(self.point_mlp[-1].bias)

    def _route(self, fused, coarse4, sdf4):
        return self.router(torch.cat([fused, coarse4.detach(), sdf4.detach()], dim=1))

    def _training_points(self, err4: torch.Tensor) -> torch.Tensor:
        b, n = err4.shape[0], self.train_points
        n_imp = int(round(n * self.importance_ratio))
        cand = torch.rand(b, n * self.oversample, 2, device=err4.device)
        idx = point_sample(err4.detach().float(), cand).squeeze(1).topk(n_imp, dim=1).indices
        important = torch.gather(cand, 1, idx.unsqueeze(-1).expand(-1, -1, 2))
        return torch.cat([important, torch.rand(b, n - n_imp, 2, device=err4.device)], dim=1)

    def _refine(self, coords, fine2, fine4, fused, coarse4, sdf4) -> torch.Tensor:
        dtype = fine2.dtype
        feats = [point_sample(t.to(dtype), coords) for t in (fine2, fine4, fused, sdf4)]
        coarse = point_sample(coarse4.to(dtype), coords)
        return self.point_mlp(torch.cat(feats + [coarse], dim=1)) + coarse

    def forward(self, x: torch.Tensor) -> dict:
        x, (h0, w0) = pad_to_multiple(x, 32)
        hp, wp = x.shape[-2:]
        xn = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)

        fused, p3 = self.decoder(self.encoder(xn))
        coarse4 = self.coarse_head(fused)
        sdf4 = torch.tanh(self.sdf_head(fused))
        coarse = resize(coarse4, (hp, wp))
        d2, d4 = self.detail(xn)
        fine4 = self.fine4(torch.cat([fused, resize(d4, fused)], dim=1))
        fine2 = self.fine2(torch.cat([resize(fine4, d2), d2], dim=1))

        out = {"coarse_logits": coarse[..., :h0, :w0]}
        if self.training:
            err4 = self._route(fused, coarse4, sdf4)
            coords = self._training_points(err4)
            out["point_logits"] = self._refine(coords, fine2, fine4, fused, coarse4, sdf4)
            out["point_coords"] = coords * coords.new_tensor([wp / w0, hp / h0])
            out["coarse_logits_s4"] = coarse4[..., :math.ceil(h0 / 4), :math.ceil(w0 / 4)]
            out["aux_logits"] = self.aux_head(p3)[..., :math.ceil(h0 / 16), :math.ceil(w0 / 16)]
            out["sdf"] = sdf4[..., :math.ceil(h0 / 4), :math.ceil(w0 / 4)]
            out["error_logits"] = err4[..., :math.ceil(h0 / 4), :math.ceil(w0 / 4)]
            out["logits"] = out["coarse_logits"]
            return out

        k = max(1, min(hp * wp, int(round(self.point_ratio * hp * wp))))
        if self.selection == "uncertainty":
            p = torch.sigmoid(coarse.float())
            score = (4.0 * p * (1.0 - p)).flatten(1)
        else:
            score = resize(self._route(fused, coarse4, sdf4).float(), (hp, wp)).flatten(1)
        idx = score.topk(k, dim=1).indices
        xs = ((idx % wp).float() + 0.5) / wp
        ys = (torch.div(idx, wp, rounding_mode="floor").float() + 0.5) / hp
        refined = self._refine(torch.stack([xs, ys], dim=-1), fine2, fine4, fused, coarse4, sdf4).squeeze(1)
        flat = coarse.flatten(1).clone()
        flat.scatter_(1, idx, refined.to(flat.dtype))
        out["logits"] = flat.view(x.shape[0], 1, hp, wp)[..., :h0, :w0]
        return out
