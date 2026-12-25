"""MA-Net (Fan et al., IEEE Access 2020) with a ResNet-50 encoder."""
from baselines import smp_common

PRECISION = "bf16"


def build(pretrained: bool = True):
    return smp_common.build("MAnet", "resnet50", pretrained)
