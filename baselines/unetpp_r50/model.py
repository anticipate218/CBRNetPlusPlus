"""UNet++ (Zhou et al., IEEE TMI 2020) with a ResNet-50 encoder."""
from baselines import smp_common

PRECISION = "bf16"


def build(pretrained: bool = True):
    return smp_common.build("UnetPlusPlus", "resnet50", pretrained)
