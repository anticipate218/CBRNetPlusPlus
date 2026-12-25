# BuildFormer

L. Wang, S. Fang, X. Meng and R. Li, "Building Extraction With Vision Transformer," IEEE TGRS 2022.

| | |
|---|---|
| Code | `buildformer.py`, a PyTorch-only re-implementation of the official WHU / Massachusetts configuration ([source](https://github.com/WangLibo1995/BuildFormer), GPL-3.0) |
| Encoder weights | none: trained from scratch, as in the official configuration |
| Loss | label-smoothed cross-entropy + Dice (the official edge term has no gradient) |
| Mixed precision | bf16 |
| Parameters / GFLOPs / FPS | 38.4 M / 232.6 / 78 (512 x 512, FP16, RTX 5880 Ada) |

Test results of the manuscript (single pass, %):

| Test set | IoU | F1 | Boundary IoU | Boundary F1 |
|---|---|---|---|---|
| WHU | 89.19 | 94.28 | 51.05 | 92.78 |
| Massachusetts | 69.78 | 82.20 | 35.63 | 86.78 |
| Inria | 78.14 | 87.73 | 23.52 | 67.72 |

```bash
python train.py --model buildformer --dataset whu    # or mass, inria, mass_x2
python test.py --model buildformer --dataset whu --weights runs/whu_buildformer_s42/best_ema.pt
```
