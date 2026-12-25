# FPN-PVT (PVT-v2-B2)

Built for this comparison from T.-Y. Lin et al. (FPN, CVPR 2017) and W. Wang et al. (PVT v2, CVMJ 2022).

| | |
|---|---|
| Code | this repository: a Panoptic-FPN decoder on the encoder of CBRNet++, with CBRNet++'s auxiliary and truncated-SDF heads but no context block, detail stream, router or point refiner |
| Encoder weights | PVT-v2-B2, ImageNet (timm) |
| Loss | BCE + Lovasz hinge + 0.2 auxiliary BCE + 0.5 truncated-SDF L1 |
| Mixed precision | fp16 |
| Parameters / GFLOPs / FPS | 26.8 M / 71.7 / 99 (512 x 512, FP16, RTX 5880 Ada) |

Test results of the manuscript (single pass, %):

| Test set | IoU | F1 | Boundary IoU | Boundary F1 |
|---|---|---|---|---|
| WHU | 90.09 | 94.79 | 52.67 | 93.76 |
| Massachusetts | 71.99 | 83.71 | 35.91 | 88.16 |
| Inria | 81.25 | 89.66 | 27.36 | 73.31 |
| Massachusetts, 2x input | 74.14 | | 39.76 | 90.51 |

```bash
python train.py --model fpn_pvt_b2 --dataset whu    # or mass, inria, mass_x2
python test.py --model fpn_pvt_b2 --dataset whu --weights runs/whu_fpn_pvt_b2_s42/best_ema.pt
```
