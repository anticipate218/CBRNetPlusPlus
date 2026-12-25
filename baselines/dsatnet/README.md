# DSAT-Net

R. Zhang, Z. Wan, Q. Zhang and G. Zhang, "DSAT-Net: Dual Spatial Attention Transformer for Building Extraction From Aerial Images," IEEE GRSL 2023.

| | |
|---|---|
| Code | `DSATNet.py`, unmodified [BuildingExtraction](https://github.com/stdcoutzrh/BuildingExtraction) (commit bcb7fa1, GPL-3.0) |
| Encoder weights | ConvNeXt-T, ImageNet-22k (downloaded from Meta) |
| Loss | binary cross-entropy + Lovasz hinge |
| Mixed precision | bf16 |
| Parameters / GFLOPs / FPS | 48.5 M / 115.1 / 67 (512 x 512, FP16, RTX 5880 Ada) |

Test results of the manuscript (single pass, %):

| Test set | IoU | F1 | Boundary IoU | Boundary F1 |
|---|---|---|---|---|
| WHU | 90.49 | 95.01 | 54.20 | 94.01 |
| Massachusetts | 72.79 | 84.25 | 37.62 | 88.92 |
| Inria | 80.45 | 89.16 | 26.49 | 71.72 |

```bash
python train.py --model dsatnet --dataset whu    # or mass, inria
python test.py --model dsatnet --dataset whu --weights runs/whu_dsatnet_s42/best_ema.pt
```

Only the loaded ConvNeXt tensors train at the encoder learning rate (x0.2); the attention modules inserted by DSAT-Net train at the base rate. The network is built for 512 x 512 inputs, so it has no 2x result.
