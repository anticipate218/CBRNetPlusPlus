# MA-Net (ResNet-50)

T. Fan, G. Wang, Y. Li and H. Wang, "MA-Net: A Multi-Scale Attention Network for Liver and Tumor Segmentation," IEEE Access 2020.

| | |
|---|---|
| Code | [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) `MAnet` (MIT) |
| Encoder weights | ResNet-50, torchvision `IMAGENET1K_V2` |
| Loss | binary cross-entropy + Lovasz hinge |
| Mixed precision | bf16 |
| Parameters / GFLOPs / FPS | 147.4 M / 148.8 / 125 (512 x 512, FP16, RTX 5880 Ada) |

Test results of the manuscript (single pass, %):

| Test set | IoU | F1 | Boundary IoU | Boundary F1 |
|---|---|---|---|---|
| WHU | 89.86 | 94.66 | 52.40 | 93.10 |
| Massachusetts | 71.26 | 83.22 | 35.89 | 87.52 |
| Inria | 78.50 | 87.96 | 24.46 | 68.04 |

```bash
python train.py --model manet_r50 --dataset whu    # or mass, inria, mass_x2
python test.py --model manet_r50 --dataset whu --weights runs/whu_manet_r50_s42/best_ema.pt
```
