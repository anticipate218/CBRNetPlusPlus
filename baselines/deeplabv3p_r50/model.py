"""DeepLabV3+ (Chen et al., ECCV 2018) with a ResNet-50 encoder."""
from baselines import smp_common

PRECISION = "bf16"


def build(pretrained: bool = True):
    return smp_common.build("DeepLabV3Plus", "resnet50", pretrained)
