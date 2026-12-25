"""Evaluate CBRNet++ or a trained baseline on a test (or validation) split.

    python test.py --model cbrnetpp --dataset whu
    python test.py --model cbrnetpp --dataset mass_x2 --tta --save-masks outputs/mass_x2
    python test.py --model fpn_pvt_b2 --dataset inria --weights runs/inria_fpn_pvt_b2_s42/best_ema.pt

Metrics are computed on the 1x label grid (2x predictions are average-pooled back before thresholding).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import baselines
from common.data import DATASETS, dataset_for
from common.engine import evaluate, format_metrics


def build(name: str, selection: str):
    if name == "cbrnetpp":
        from cbrnetpp import CBRNetPP

        return CBRNetPP(pretrained=False, selection=selection), "fp16"
    model, _, _, precision = baselines.build(name, pretrained=False)
    return model, precision


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=("cbrnetpp",) + baselines.NAMES)
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--data-root", default="datasets")
    ap.add_argument("--weights", help="default: weights/<model>_<dataset>.pt")
    ap.add_argument("--split", default="test", choices=("val", "test"))
    ap.add_argument("--tta", action="store_true", help="average the eight dihedral views")
    ap.add_argument("--selection", default="uncertainty", choices=("uncertainty", "router"),
                    help="CBRNet++ test-time point selection (the paper uses uncertainty)")
    ap.add_argument("--precision", choices=("fp16", "bf16", "fp32"), help="default: as used in the paper")
    ap.add_argument("--batch-size", type=int, help="default: 8 (4 for mass_x2)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-masks", help="folder for the predicted masks (PNG)")
    ap.add_argument("--out", help="write the metrics to this JSON file")
    args = ap.parse_args()

    weights = Path(args.weights or f"weights/{args.model}_{args.dataset}.pt")
    if not weights.is_file():
        raise SystemExit(f"{weights} not found (python tools/download_weights.py fetches the CBRNet++ weights)")
    spec = DATASETS[args.dataset]
    data = dataset_for(args.data_root, args.dataset, args.split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, precision = build(args.model, args.selection)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state))
    model.to(device).eval()

    on_batch = None
    if args.save_masks:
        folder = Path(args.save_masks)
        folder.mkdir(parents=True, exist_ok=True)

        def on_batch(names, pred):
            for name, mask in zip(names, pred[:, 0].cpu().numpy()):
                Image.fromarray(mask.astype(np.uint8) * 255).save(folder / f"{Path(name).stem}.png")

    metrics = evaluate(model, data, device, args.precision or precision, scale=spec["scale"], tta=args.tta,
                       batch_size=args.batch_size or (4 if spec["scale"] > 1 else 8), workers=args.workers,
                       on_batch=on_batch)
    print(f"{args.model} on {args.dataset}/{args.split}: {metrics['images']} images"
          f"{', eight-view TTA' if args.tta else ''}")
    print(format_metrics(metrics))
    if args.out:
        record = {"model": args.model, "dataset": args.dataset, "split": args.split, "tta": args.tta, **metrics}
        Path(args.out).write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
