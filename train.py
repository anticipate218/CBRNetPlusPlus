"""Train one of the twelve compared methods with the protocol of the paper.

    python train.py --model fpn_pvt_b2 --dataset whu

Dihedral, random-scale and photometric augmentation; AdamW (3e-4, pretrained encoder x0.2); 3-epoch
warm-up and cosine decay; EMA of the weights. The EMA checkpoint with the best validation IoU is tested
with and without eight-view test-time augmentation. An interrupted run resumes from last.pt.
The CBRNet++ training code and loss will be released after the paper is published.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import baselines
from common.data import DATASETS, AugmentedCrops, AugmentedTiles, TileDataset, dataset_for
from common.engine import (BATCH_SIZE, WARMUP_EPOCHS, ModelEMA, autocast, evaluate, format_metrics, lr_at,
                           make_optimizer, seed_all)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=baselines.NAMES)
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--data-root", default="datasets")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, help="default: 30 (WHU, Inria) or 60 (Massachusetts)")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--precision", choices=("fp16", "bf16", "fp32"), help="default: as used in the paper")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.dataset == "mass_x2" and args.model in baselines.FIXED_SIZE:
        ap.error(f"{args.model} accepts 512 x 512 inputs only; mass_x2 is tested on 1024 x 1024 inputs")
    return args


def all_finite(module) -> bool:
    return all(bool(torch.isfinite(v).all()) for v in module.state_dict().values() if v.is_floating_point())


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("training needs a CUDA GPU")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    seed_all(args.seed)

    spec = DATASETS[args.dataset]
    epochs = args.epochs or spec["epochs"]
    x2 = spec["scale"] > 1
    train_tiles = TileDataset(Path(args.data_root) / spec["folder"], "train")
    train_set = (AugmentedCrops if x2 else AugmentedTiles)(train_tiles, args.seed)
    val_set = dataset_for(args.data_root, args.dataset, "val")
    test_set = dataset_for(args.data_root, args.dataset, "test")

    model, criterion, is_encoder, precision = baselines.build(args.model, pretrained=True)
    precision = args.precision or precision
    model, criterion = model.to(device), criterion.to(device)
    ema = ModelEMA(model)
    optimizer = make_optimizer(model, is_encoder)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16", init_scale=256.0)

    # A final batch of one image would break the BatchNorm of the pooling branches.
    drop_last = not x2 and len(train_set) % args.batch_size == 1
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        pin_memory=True, drop_last=drop_last)
    total_steps, warmup = len(loader) * epochs, max(1, WARMUP_EPOCHS * len(loader))
    eval_args = dict(device=device, precision=precision, scale=spec["scale"], batch_size=4 if x2 else 8,
                     workers=args.workers)

    run = Path(args.out) / f"{args.dataset}_{args.model}_s{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    step, done, best_iou, best_epoch, history = 0, 0, -1.0, 0, []
    last = run / "last.pt"
    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        ema.module.load_state_dict(state["ema"])
        ema.updates = state["ema_updates"]
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step, done, best_iou, best_epoch, history = (state[k] for k in
                                                     ("step", "epoch", "best_iou", "best_epoch", "history"))
        print(f"resuming after epoch {done}", flush=True)

    print(f"{args.model} on {args.dataset}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, "
          f"{len(train_set)} training samples, {epochs} epochs, {precision}", flush=True)
    for epoch in range(done + 1, epochs + 1):
        started = time.time()
        train_set.set_epoch(epoch)
        model.train()
        loss_sum, seen, skipped = 0.0, 0, 0
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            lr = lr_at(step, total_steps, warmup)
            for group in optimizer.param_groups:
                group["lr"] = lr * group["lr_mult"]
            optimizer.zero_grad(set_to_none=True)
            with autocast(precision, device):
                outputs = model(images)
            loss = criterion(outputs, masks)
            if not torch.isfinite(loss):
                skipped += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            step += 1
            loss_sum += loss.item() * images.shape[0]
            seen += images.shape[0]
        if not seen or not all_finite(ema.module):
            raise SystemExit(f"training diverged in epoch {epoch}")

        val = evaluate(ema.module, val_set, distances=False, **eval_args)
        if val["iou"] > best_iou:
            best_iou, best_epoch = val["iou"], epoch
            torch.save({"model": ema.module.state_dict(), "epoch": epoch}, run / "best_ema.pt")
        history.append({"epoch": epoch, "lr": lr, "train_loss": loss_sum / seen, "val_iou": val["iou"],
                        "val_boundary_iou": val["boundary_iou"], "skipped": skipped})
        (run / "history.json").write_text(json.dumps(history, indent=1))
        torch.save({"model": model.state_dict(), "ema": ema.module.state_dict(), "ema_updates": ema.updates,
                    "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "epoch": epoch, "best_iou": best_iou, "best_epoch": best_epoch, "history": history},
                   run / "last.tmp")
        (run / "last.tmp").replace(last)
        print(f"epoch {epoch:3d}/{epochs}  loss {loss_sum / seen:.4f}  val IoU {100 * val['iou']:.2f}  "
              f"BIoU {100 * val['boundary_iou']:.2f}  best {100 * best_iou:.2f}@{best_epoch}  "
              f"({time.time() - started:.0f} s)", flush=True)

    model.load_state_dict(torch.load(run / "best_ema.pt", map_location="cpu", weights_only=True)["model"])
    result = {"model": args.model, "dataset": args.dataset, "seed": args.seed, "epochs": epochs,
              "best_epoch": best_epoch, "precision": precision,
              "test": evaluate(model, test_set, **eval_args),
              "test_tta": evaluate(model, test_set, tta=True, **eval_args)}
    (run / "result.json").write_text(json.dumps(result, indent=2))
    last.unlink(missing_ok=True)
    print("test        " + format_metrics(result["test"]))
    print("test (TTA)  " + format_metrics(result["test_tta"]))


if __name__ == "__main__":
    main()
