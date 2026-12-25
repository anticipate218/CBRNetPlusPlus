# BuildFormer (L. Wang et al., "Building Extraction With Vision Transformer," IEEE TGRS, 2022).
#
# PyTorch-only re-implementation of BuildFormerSegDP, the WHU / Massachusetts configuration of the official
# code at https://github.com/WangLibo1995/BuildFormer (commit c20f158), written for this benchmark in 2026.
# Changes: no timm or catalyst dependency; padded window attention never divides by a zero norm.
# Like the original, this file is distributed under the GNU General Public License v3.0 (see LICENSE).
import torch
from torch import nn
from torch.nn import functional as F


def _cbr(a, b, k=3, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, k, stride, k // 2, bias=False), nn.BatchNorm2d(b), nn.ReLU6())


class _Position(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c), nn.BatchNorm2d(c))

    def forward(self, x):
        return x + self.local(x)


class _WindowAttention(nn.Module):
    def __init__(self, c, heads, window=16):
        super().__init__()
        self.heads, self.window = heads, window
        self.qkv = nn.Conv2d(c, 3 * c, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        s, heads = self.window, self.heads
        x = F.pad(x, (0, -w % s, 0, -h % s))
        rows, cols = x.shape[2] // s, x.shape[3] // s
        # [3, batch*windows, heads, tokens, head_dim]
        packed = self.qkv(x).reshape(b, 3, heads, c // heads, rows, s, cols, s)
        packed = packed.permute(1, 0, 4, 6, 2, 5, 7, 3).reshape(3, -1, heads, s * s, c // heads)
        q, k, v = packed.unbind()
        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)
        denom = s * s + (q * (k.sum(-2, keepdim=True) + 1e-6)).sum(-1, keepdim=True)
        y = (q @ (k.transpose(-1, -2) @ v) + v.sum(-2, keepdim=True)) / denom.clamp_min(1e-6)
        y = y.reshape(b, rows, cols, heads, s, s, c // heads).permute(0, 3, 6, 1, 4, 2, 5)
        return y.reshape(b, c, rows * s, cols * s)[:, :, :h, :w]


class _Block(nn.Module):
    def __init__(self, c, heads, drop):
        super().__init__()
        self.norm = nn.BatchNorm2d(c)
        self.attention = _WindowAttention(c, heads)
        self.drop = drop
        self.mlp = nn.Sequential(_cbr(c, c * 4, 1), nn.Conv2d(c * 4, c * 4, 3, padding=1, groups=c * 4),
                                 nn.BatchNorm2d(c * 4), nn.ReLU6(), nn.Conv2d(c * 4, c, 1, bias=False),
                                 nn.BatchNorm2d(c))

    def residual(self, y):
        if self.training and self.drop:
            keep = 1 - self.drop
            return y * y.new_empty(y.shape[0], 1, 1, 1).bernoulli_(keep) / keep
        return y

    def forward(self, x):
        x = x + self.residual(self.attention(self.norm(x)))
        return x + self.residual(self.mlp(x))


class BuildFormerNet(nn.Module):
    """Normalised RGB [B,3,H,W] -> two-class logits (class 0 = building)."""

    def __init__(self):
        super().__init__()
        dims, depths, heads = (96, 192, 384, 768), (2, 2, 6, 2), (4, 8, 16, 32)
        d = 384
        self.encoder = nn.Module()
        self.encoder.stem = nn.Sequential(_cbr(3, 48, stride=2), _cbr(48, 96, stride=2), _Position(96))
        self.encoder.stages = nn.ModuleList()
        self.lateral = nn.ModuleList()
        self.post = nn.ModuleList()
        for i, (c, depth, nh) in enumerate(zip(dims, depths, heads)):
            stage = []
            if i:
                stage.extend([nn.BatchNorm2d(dims[i - 1]), nn.Conv2d(dims[i - 1], c, 2, 2, bias=False), _Position(c)])
            stage.extend(_Block(c, nh, i * 0.1) for _ in range(depth))
            self.encoder.stages.append(nn.Sequential(*stage))
            self.lateral.append(nn.Conv2d(c, d, 1, bias=False))
            refine = [_cbr(d, d)]
            for _ in range(i - 1):
                refine.extend([nn.UpsamplingBilinear2d(scale_factor=2), _cbr(d, d)])
            self.post.append(nn.Sequential(*refine))
        self.detail = nn.Sequential(_cbr(3, d // 4, stride=2), _cbr(d // 4, d // 4),
                                    _cbr(d // 4, d // 2, stride=2), _cbr(d // 2, d // 2),
                                    _cbr(d // 2, d), _cbr(d, d))
        self.head = nn.Sequential(_cbr(d, dims[0]), nn.Dropout(0.1), nn.UpsamplingBilinear2d(scale_factor=2),
                                  nn.Conv2d(dims[0], 2, 1, bias=False))
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.trunc_normal_(module.weight, std=0.02)

    def forward(self, image):
        x = self.encoder.stem(image)
        pyramid = []
        for stage, lateral in zip(self.encoder.stages, self.lateral):
            x = stage(x)
            pyramid.append(lateral(x))
        for i in (2, 1, 0):
            pyramid[i] = pyramid[i] + F.interpolate(pyramid[i + 1], size=pyramid[i].shape[-2:], mode="nearest")
        fused = self.post[0](pyramid[0])
        for i in (3, 2, 1):
            fused = fused + F.interpolate(self.post[i](pyramid[i]), size=fused.shape[-2:], mode="bilinear",
                                          align_corners=False)
        logits = self.head(fused + self.detail(image))
        return F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)
