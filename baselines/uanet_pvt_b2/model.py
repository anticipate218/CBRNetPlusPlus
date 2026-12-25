"""UANet (Li et al., IEEE TGRS 2024) with a PVT-v2-B2 encoder, run from the authors' own code.

The official repository has no licence, so it is not redistributed here: `python tools/fetch_uanet.py`
clones it (commit 66dfef3) into official/. This adapter builds its UANet_pvt, removes the ufm_layer1
module that UANet_pvt never calls, and loads the ImageNet PVT-v2-B2 weights from timm.
"""
from __future__ import annotations

import contextlib
import importlib
import sys
import types
import warnings
from pathlib import Path

import torch

from common.losses import UANetLoss
from common.wrappers import NormalizedInput

PRECISION = "fp16"
OFFICIAL = Path(__file__).resolve().parent / "official" / "geoseg" / "models"


@contextlib.contextmanager
def _building_upstream():
    """The upstream code registers its own `pvt_v2_b2` in timm (which would replace timm's model) and
    torch.loads ImageNet weights from a relative path. Neutralise both while it is imported and built."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import timm.models.registry as registry

        register, load = registry.register_model, torch.load

        def load_stub(f, *args, **kwargs):
            if str(f).replace("\\", "/").endswith("pretrain_model/pvt_v2_b2.pth"):
                return {}
            return load(f, *args, **kwargs)

        registry.register_model, torch.load = (lambda fn: fn), load_stub
        try:
            yield
        finally:
            registry.register_model, torch.load = register, load


def _official_module():
    if not (OFFICIAL / "UANet.py").is_file():
        raise FileNotFoundError("UANet is not vendored (upstream has no licence): run python tools/fetch_uanet.py")
    if "uanet_official" not in sys.modules:
        package = types.ModuleType("uanet_official")
        package.__path__ = [str(OFFICIAL)]
        sys.modules["uanet_official"] = package
    return importlib.import_module("uanet_official.UANet")


def timm_to_official(key: str) -> str:
    """timm pvt_v2_b2 state-dict names -> names of the upstream PyramidVisionTransformerImpr."""
    if key.startswith("patch_embed."):
        return "patch_embed1" + key[len("patch_embed"):]
    _, stage, part, rest = key.split(".", 3)
    n = int(stage) + 1
    if part == "downsample":
        return f"patch_embed{n}.{rest}"
    if part == "norm":
        return f"norm{n}.{rest}"
    return f"block{n}.{rest}".replace(".mlp.dwconv.", ".mlp.dwconv.dwconv.")


class UANet(NormalizedInput):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        x, (h, w) = self.prepare(x)
        heads = [p[..., :h, :w] for p in self.net(x)]  # (p5, p4, p3, p2), two classes, 0 = building
        final = heads[-1].float()
        return {"logits": final[:, :1] - final[:, 1:], "heads": heads}


def build(pretrained: bool = True):
    with _building_upstream():
        net = _official_module().UANet_pvt(channel=32, num_classes=2)
    del net.ufm_layer1
    if pretrained:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        state = load_file(hf_hub_download("timm/pvt_v2_b2.in1k", "model.safetensors"))
        net.backbone.load_state_dict({timm_to_official(k): v for k, v in state.items() if not k.startswith("head.")})
    return UANet(net), UANetLoss(), lambda name: name.startswith("net.backbone.")
