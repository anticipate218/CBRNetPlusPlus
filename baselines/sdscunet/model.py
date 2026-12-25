"""SDSC-UNet (Zhang et al., IEEE GRSL 2023). SDSCUNet.py is unmodified from
https://github.com/stdcoutzrh/BuildingExtraction (commit bcb7fa1, GPL-3.0).

The encoder starts from the official ImageNet Shunted-T weights (ckpt_T.pth, from
https://github.com/OliverRensu/Shunted-Transformer), expected in pretrained/ckpt_T.pth."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import torch

from baselines.sdscunet.SDSCUNet import create_shunted_unet_model
from common.losses import BCELovasz
from common.wrappers import TwoClass

PRECISION = "bf16"
SHUNTED_T = Path(__file__).resolve().parents[2] / "pretrained" / "ckpt_T.pth"


def build(pretrained: bool = True):
    with contextlib.redirect_stdout(io.StringIO()):
        net = create_shunted_unet_model(pretrained=False, n_classes=2)
    if pretrained:
        if not SHUNTED_T.is_file():
            raise FileNotFoundError(f"download the Shunted-T ImageNet weights to {SHUNTED_T} (see README)")
        state = torch.load(SHUNTED_T, map_location="cpu", weights_only=True)
        state = state.get("model", state)
        own = net.shunted_unet.state_dict()
        keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        if len(keep) < 100:
            raise RuntimeError(f"Shunted-T mismatch: only {len(keep)} tensors match")
        net.shunted_unet.load_state_dict(keep, strict=False)

    pre = "net.shunted_unet."
    prefixes = (pre + "patch_embed", pre + "block", pre + "norm")

    def is_encoder(name: str) -> bool:
        return name.startswith(prefixes) and not name.startswith(pre + "norm_up")

    return TwoClass(net), BCELovasz(), is_encoder
