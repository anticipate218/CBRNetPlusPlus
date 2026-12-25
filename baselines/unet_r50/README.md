# U-Net (ResNet-50)

O. Ronneberger, P. Fischer and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI 2015.

| | |
|---|---|
| Code | [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) `Unet` (MIT) |
| Encoder weights | ResNet-50, torchvision `IMAGENET1K_V2` |
| Loss | binary cross-entropy + Lovasz hinge |
| Mixed precision | bf16 |
| Parameters / GFLOPs / FPS | 32.5 M / 85.1 / 203 (512 x 512, FP16, RTX 5880 Ada) |

Test results of the manuscript (single pass, %):

| Test set | IoU | F1 | Boundary IoU | Boundary F1 |
|---|---|---|---|---|
| WHU | 89.42 | 94.41 | 51.78 | 92.62 |
| Massachusetts | 70.94 | 83.00 | 35.58 | 87.19 |
| Inria | 78.55 | 87.99 | 24.39 | 68.09 |

```bash
python train.py --model unet_r50 --dataset whu    # or mass, inria, mass_x2
python test.py --model unet_r50 --dataset whu --weights runs/whu_unet_r50_s42/best_ema.pt
```
