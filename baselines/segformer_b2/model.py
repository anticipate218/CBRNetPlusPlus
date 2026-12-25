"""SegFormer-B2 (Xie et al., NeurIPS 2021)."""
from baselines import smp_common

PRECISION = "bf16"


def build(pretrained: bool = True):
    return smp_common.build("Segformer", "mit_b2", pretrained)
