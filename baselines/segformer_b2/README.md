# SegFormer-B2

E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez and P. Luo, "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers," NeurIPS 2021.

| | |
|---|---|
| Code | [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) `Segformer` (MIT) |
| Encoder weights | MiT-B2, ImageNet |
| Loss | binary cross-entropy + Lovasz hinge |
| Mixed precision | bf16 |
| Parameters / GFLOPs / FPS | 24.7 M / 50.1 / 96 (512 x 512, FP16, RTX 5880 Ada) |

Test results of the manuscript (single pass, %):

| Test set | IoU | F1 | Boundary IoU | Boundary F1 |
|---|---|---|---|---|
| WHU | 89.40 | 94.40 | 49.55 | 92.72 |
| Massachusetts | 70.43 | 82.65 | 34.49 | 86.95 |
| Inria | 80.19 | 89.01 | 25.25 | 70.86 |

```bash
python train.py --model segformer_b2 --dataset whu    # or mass, inria, mass_x2
python test.py --model segformer_b2 --dataset whu --weights runs/whu_segformer_b2_s42/best_ema.pt
```

The MiT-B2 ImageNet weights are released by NVIDIA for non-commercial use only.
