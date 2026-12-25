"""BuildFormer (Wang et al., IEEE TGRS 2022), trained from scratch with its official objective.

The official edge term is computed on an argmax and has no gradient, so the loss is its label-smoothed
cross-entropy + Dice.
"""
from __future__ import annotations

from baselines.buildformer.buildformer import BuildFormerNet
from common.layers import IMAGENET_MEAN, IMAGENET_STD, pad_to_multiple
from common.losses import BuildFormerLoss

PRECISION = "bf16"


class BuildFormer(BuildFormerNet):
    def forward(self, x):
        x, (h, w) = pad_to_multiple(x, 32)
        mean, std = x.new_tensor(IMAGENET_MEAN), x.new_tensor(IMAGENET_STD)
        two_class = super().forward((x - mean[None, :, None, None]) / std[None, :, None, None])[..., :h, :w]
        final = two_class.float()
        return {"logits": final[:, :1] - final[:, 1:], "two_class": two_class}


def build(pretrained: bool = True):
    return BuildFormer(), BuildFormerLoss(), lambda name: False
