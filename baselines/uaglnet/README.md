# UAGLNet

S. Yao, D. Liu, T. Li, S. Li, W. Ren and X. Cao, "UAGLNet: Uncertainty-Aggregated Global-Local Fusion Network With Cooperative CNN-Transformer for Building Extraction," IEEE TGRS 2026.

| | |
|---|---|
| Code | `UAGLNet.py`, unmodified [official code](https://github.com/Dstate/UAGLNet) (commit 1f1d7dd, Apache-2.0) |
| Encoder weights | the authors' ImageNet backbone (`ldxxx/UAGLNet_Backbone` on Hugging Face) |
| Loss | binary cross-entropy + Lovasz hinge |
| Mixed precision | bf16 |
| Parameters / GFLOPs / FPS | 15.3 M / 57.6 / 67 (512 x 512, FP16, RTX 5880 Ada) |

Test results of the manuscript (single pass, %):

| Test set | IoU | F1 | Boundary IoU | Boundary F1 |
|---|---|---|---|---|
| WHU | 90.61 | 95.07 | 54.18 | 94.01 |
| Massachusetts | 72.07 | 83.77 | 36.27 | 88.03 |
| Inria | 80.75 | 89.35 | 26.98 | 72.43 |

```bash
python train.py --model uaglnet --dataset whu    # or mass, inria, mass_x2
python test.py --model uaglnet --dataset whu --weights runs/whu_uaglnet_s42/best_ema.pt
```
