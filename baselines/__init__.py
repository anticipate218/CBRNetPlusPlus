"""The twelve compared methods.

Each folder holds a model.py with PRECISION (the mixed precision used in the paper) and
build(pretrained) -> (model, loss, is_encoder), where is_encoder(name) marks the pretrained
parameters that train at 0.2 x the base learning rate.
"""
import importlib

NAMES = ("unet_r50", "unetpp_r50", "deeplabv3p_r50", "pspnet_r50", "manet_r50", "segformer_b2",
         "fpn_pvt_b2", "uanet_pvt_b2", "buildformer", "uaglnet", "dsatnet", "sdscunet")
FIXED_SIZE = ("dsatnet", "sdscunet")  # built for 512 x 512 inputs only, so no mass_x2


def build(name: str, pretrained: bool = True):
    if name not in NAMES:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(NAMES)}")
    module = importlib.import_module(f"baselines.{name}.model")
    model, loss, is_encoder = module.build(pretrained)
    return model, loss, is_encoder, module.PRECISION
