# SDSC-UNet

R. Zhang, Q. Zhang and G. Zhang, "SDSC-UNet: Dual Skip Connection ViT-Based U-Shaped Model for Building Extraction," IEEE GRSL 2023.

| | |
|---|---|
| Code | `SDSCUNet.py`, unmodified [BuildingExtraction](https://github.com/stdcoutzrh/BuildingExtraction) (commit bcb7fa1, GPL-3.0) |
| Encoder weights | Shunted-T, ImageNet |
| Loss | binary cross-entropy + Lovasz hinge |
| Mixed precision | bf16 |
| Parameters / GFLOPs / FPS | 21.3 M / 59.0 / 43 (512 x 512, FP16, RTX 5880 Ada) |

Test results of the manuscript (single pass, %):

| Test set | IoU | F1 | Boundary IoU | Boundary F1 |
|---|---|---|---|---|
| WHU | 90.03 | 94.75 | 53.29 | 93.39 |
| Massachusetts | 71.09 | 83.10 | 34.47 | 86.92 |
| Inria | 80.96 | 89.48 | 26.89 | 72.58 |

```bash
python train.py --model sdscunet --dataset whu    # or mass, inria
python test.py --model sdscunet --dataset whu --weights runs/whu_sdscunet_s42/best_ema.pt
```

Download `ckpt_T.pth` (Shunted-T, ImageNet) from the [Shunted Transformer repository](https://github.com/OliverRensu/Shunted-Transformer) to `pretrained/ckpt_T.pth` before training. The network is built for 512 x 512 inputs, so it has no 2x result.
