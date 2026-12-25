"""PSPNet (Zhao et al., CVPR 2017) with a ResNet-50 encoder."""
from baselines import smp_common

PRECISION = "bf16"


def build(pretrained: bool = True):
    return smp_common.build("PSPNet", "resnet50", pretrained)
