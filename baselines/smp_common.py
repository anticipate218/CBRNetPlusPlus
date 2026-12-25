"""The six general networks, built with segmentation_models.pytorch (MIT).

ResNet-50 encoders start from torchvision's IMAGENET1K_V2 weights; SegFormer uses the ImageNet MiT-B2.
"""
from __future__ import annotations

import segmentation_models_pytorch as smp

from common.losses import BCELovasz
from common.wrappers import SingleLogit


def build(arch: str, encoder: str, pretrained: bool = True):
    weights = "imagenet" if pretrained and encoder != "resnet50" else None
    net = getattr(smp, arch)(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=1)
    if pretrained and encoder == "resnet50":
        from torchvision.models import ResNet50_Weights

        state = ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=True)
        net.encoder.load_state_dict({k: v for k, v in state.items() if not k.startswith("fc.")}, strict=False)
    return SingleLogit(net), BCELovasz(), lambda name: name.startswith("net.encoder.")
