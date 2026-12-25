"""Optimiser groups, learning-rate schedule, EMA and evaluation shared by all models."""
from __future__ import annotations

import copy
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.metrics import Meter

LEARNING_RATE, WEIGHT_DECAY, ENCODER_LR_MULT = 3e-4, 0.01, 0.2
BATCH_SIZE, WARMUP_EPOCHS, EMA_DECAY, MIN_LR = 8, 3, 0.999, 1e-6


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def autocast(precision: str, device: torch.device):
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device.type, enabled=precision != "fp32" and device.type == "cuda", dtype=dtype)


def make_optimizer(model, is_encoder) -> torch.optim.AdamW:
    """AdamW with pretrained-encoder learning rate x0.2 and no weight decay on 1-D tensors."""
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = (bool(is_encoder(name)), p.ndim > 1 and "pos_embed" not in name)
        groups.setdefault(key, []).append(p)
    return torch.optim.AdamW(
        [{"params": params, "lr_mult": ENCODER_LR_MULT if enc else 1.0,
          "weight_decay": WEIGHT_DECAY if decay else 0.0} for (enc, decay), params in groups.items()],
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)


def lr_at(step: int, total: int, warmup: int) -> float:
    """Linear warm-up followed by cosine decay to 1e-6."""
    if step < warmup:
        return MIN_LR + (LEARNING_RATE - MIN_LR) * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return MIN_LR + 0.5 * (LEARNING_RATE - MIN_LR) * (1.0 + math.cos(math.pi * t))


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = EMA_DECAY):
        self.module = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        source = model.state_dict()
        for key, value in self.module.state_dict().items():
            if value.dtype.is_floating_point:
                value.mul_(d).add_(source[key].detach().to(value.dtype), alpha=1.0 - d)
            else:
                value.copy_(source[key])


# The eight dihedral views used for test-time augmentation; the identity comes first.
VIEWS = [(k, flip) for flip in (False, True) for k in range(4)]


def _forward_view(x, k, flip):
    x = torch.flip(x, dims=(3,)) if flip else x
    return torch.rot90(x, k, dims=(2, 3)) if k else x


def _inverse_view(y, k, flip):
    y = torch.rot90(y, -k, dims=(2, 3)) if k else y
    return torch.flip(y, dims=(3,)) if flip else y


@torch.no_grad()
def predict(model, images, precision, device, scale=1, tta=False):
    """Building probability on the label grid (2x inputs are average-pooled back to 1x)."""
    views = VIEWS if tta else VIEWS[:1]
    total = 0
    for k, flip in views:
        with autocast(precision, device):
            logits = model(_forward_view(images, k, flip))["logits"]
        prob = torch.sigmoid(_inverse_view(logits.float(), k, flip))
        if scale > 1:
            prob = F.avg_pool2d(prob, scale, scale)
        total = total + prob
    return total / len(views)


@torch.no_grad()
def evaluate(model, dataset, device, precision, scale=1, tta=False, distances=True,
             batch_size=8, workers=4, on_batch=None) -> dict:
    model.eval()
    meter = Meter(distances=distances)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=device.type == "cuda")
    for batch in loader:
        prob = predict(model, batch["image"].to(device, non_blocking=True), precision, device, scale, tta)
        pred = prob >= 0.5
        meter.update(pred, batch["mask"].to(device, non_blocking=True) > 0.5)
        if on_batch is not None:
            on_batch(batch["name"], pred)
    return meter.compute()


def format_metrics(m: dict) -> str:
    keys = ("iou", "f1", "precision", "recall", "miou", "oa", "kappa", "mcc", "boundary_iou", "boundary_f1")
    text = "  ".join(f"{k}={100 * m[k]:.2f}" for k in keys)
    if "hd95" in m:
        text += f"  hd95={m['hd95']:.2f}px  assd={m['assd']:.2f}px"
    return text
