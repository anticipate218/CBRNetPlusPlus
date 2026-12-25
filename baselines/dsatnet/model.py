"""DSAT-Net (Zhang et al., IEEE GRSL 2023). DSATNet.py is unmodified from
https://github.com/stdcoutzrh/BuildingExtraction (commit bcb7fa1, GPL-3.0)."""
from __future__ import annotations

import torch

from baselines.dsatnet.DSATNet import Model
from common.losses import BCELovasz
from common.wrappers import TwoClass

PRECISION = "bf16"
CONVNEXT = "https://dl.fbaipublicfiles.com/convnext/convnext_tiny_22k_224.pth"


def build(pretrained: bool = True):
    model = TwoClass(Model(n_class=2, pretrained=pretrained))  # pretrained: ImageNet-22k ConvNeXt-T
    prefixes = ("net.backbone.",)
    if pretrained:
        # DSAT inserts new spatial attention into ConvNeXt, so only the loaded tensors train at x0.2.
        state = torch.hub.load_state_dict_from_url(CONVNEXT, map_location="cpu")["model"]
        own = model.net.backbone.state_dict()
        hit = [k for k in state if k in own and own[k].shape == state[k].shape]
        if len(hit) < 150 or not all(torch.equal(own[k], state[k]) for k in hit):
            raise RuntimeError(f"ConvNeXt weights were not loaded ({len(hit)} matching tensors)")
        prefixes = tuple("net.backbone." + k for k in hit)
    return model, BCELovasz(), lambda name: name.startswith(prefixes)
