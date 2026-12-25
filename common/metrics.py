"""Region, agreement and boundary metrics, computed exactly as in the paper.

Pixel counts are accumulated over the whole test set. Boundary IoU compares 2-px inner contour bands;
boundary F1 matches 1-px contours within 2 px. HD95 and ASSD (pixels) are averaged over the images in
which both the prediction and the label have a contour.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

KEYS = ("tp", "fp", "fn", "tn", "bpm", "bgm", "bp", "bg", "bi", "bu")


def _inner_boundary(mask: torch.Tensor, width: int) -> torch.Tensor:
    """Foreground pixels of [B,1,H,W] within `width` px of the background (zero-padded erosion)."""
    size = 2 * width + 1
    kernel = torch.ones(1, 1, size, size, device=mask.device)
    eroded = F.conv2d(F.pad(mask.float(), (width,) * 4), kernel) == size * size
    return mask & ~eroded


def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    return F.max_pool2d(F.pad(mask.float(), (radius,) * 4), 2 * radius + 1, stride=1) > 0


def _distances(pair):
    pred, truth = pair
    if not pred.any() or not truth.any():
        return math.nan, math.nan
    a = distance_transform_edt(~truth)[pred]
    b = distance_transform_edt(~pred)[truth]
    return max(np.percentile(a, 95), np.percentile(b, 95)), 0.5 * (a.mean() + b.mean())


def _ratio(num: float, den: float) -> float:
    return num / den if den else float(num == 0)


class Meter:
    def __init__(self, distances: bool = True, threads: int = 8):
        self.counts = {k: 0 for k in KEYS}
        self.hd95, self.assd = [], []
        self.images = 0
        self.pool = ThreadPoolExecutor(threads) if distances else None

    def update(self, pred: torch.Tensor, truth: torch.Tensor) -> None:
        """pred and truth: boolean [B,1,H,W] on the same device."""
        pb, gb = _inner_boundary(pred, 1), _inner_boundary(truth, 1)
        pband, gband = _inner_boundary(pred, 2), _inner_boundary(truth, 2)
        per_pixel = {
            "tp": pred & truth, "fp": pred & ~truth, "fn": ~pred & truth, "tn": ~pred & ~truth,
            "bpm": pb & _dilate(gb, 2), "bgm": gb & _dilate(pb, 2), "bp": pb, "bg": gb,
            "bi": pband & gband, "bu": pband | gband,
        }
        for key, value in per_pixel.items():
            self.counts[key] += int(value.sum())
        self.images += len(pred)
        if self.pool is not None:
            pairs = zip(pb[:, 0].cpu().numpy(), gb[:, 0].cpu().numpy())
            for hd95, assd in self.pool.map(_distances, pairs):
                self.hd95.append(hd95)
                self.assd.append(assd)

    def compute(self) -> dict:
        tp, fp, fn, tn = (float(self.counts[k]) for k in ("tp", "fp", "fn", "tn"))
        bpm, bgm, bp, bg = (float(self.counts[k]) for k in ("bpm", "bgm", "bp", "bg"))
        total = tp + fp + fn + tn
        iou_fg, iou_bg = _ratio(tp, tp + fp + fn), _ratio(tn, tn + fp + fn)
        oa = _ratio(tp + tn, total)
        pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (total * total)
        mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        prec_b, rec_b = bpm / max(bp, 1.0), bgm / max(bg, 1.0)
        out = {
            "iou": iou_fg,
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "precision": tp / (tp + fp) if tp + fp else float(tp + fn == 0),
            "recall": tp / (tp + fn) if tp + fn else float(tp + fp == 0),
            "oa": oa,
            "miou": 0.5 * (iou_fg + iou_bg),
            "kappa": (oa - pe) / (1 - pe) if pe < 1 else 1.0,
            "mcc": (tp * tn - fp * fn) / mcc_den if mcc_den else 0.0,
            "boundary_iou": _ratio(float(self.counts["bi"]), float(self.counts["bu"])),
            "boundary_f1": 2 * prec_b * rec_b / max(prec_b + rec_b, 1e-30) if bp + bg else 1.0,
            "images": self.images,
        }
        if self.pool is not None:
            out["hd95"] = float(np.nanmean(self.hd95))
            out["assd"] = float(np.nanmean(self.assd))
        return out
