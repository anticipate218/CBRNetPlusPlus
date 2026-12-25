"""U-Net (Ronneberger et al., MICCAI 2015) with a ResNet-50 encoder."""
from baselines import smp_common

PRECISION = "bf16"


def build(pretrained: bool = True):
    return smp_common.build("Unet", "resnet50", pretrained)
