"""UAGLNet (Yao et al., IEEE TGRS 2026). UAGLNet.py is unmodified from https://github.com/Dstate/UAGLNet
(commit 1f1d7dd, Apache-2.0). The encoder starts from the authors' ImageNet backbone."""
from __future__ import annotations

from baselines.uaglnet.UAGLNet import UAGLNet
from common.losses import BCELovasz
from common.wrappers import TwoClass

PRECISION = "bf16"


def build(pretrained: bool = True):
    net = UAGLNet(drop_path_rate=0.2)
    if pretrained:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        state = load_file(hf_hub_download("ldxxx/UAGLNet_Backbone", "model.safetensors"))
        own = net.CoE.state_dict()
        keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        if len(keep) < 0.95 * len(own):
            raise RuntimeError(f"UAGLNet backbone mismatch: only {len(keep)}/{len(own)} tensors match")
        net.CoE.load_state_dict(keep, strict=False)
    return TwoClass(net), BCELovasz(), lambda name: name.startswith("net.CoE.")
