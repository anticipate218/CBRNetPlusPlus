# U-Net++ (ResNet-50)

Z. Zhou, M. M. R. Siddiquee, N. Tajbakhsh and J. Liang, "UNet++: Redesigning Skip Connections to Exploit Multiscale Features in Image Segmentation," IEEE TMI 2020.

| | |
|---|---|
| Code | [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) `UnetPlusPlus` (MIT) |
| Encoder weights | ResNet-50, torchvision `IMAGENET1K_V2` |
| Loss | binary cross-entropy + Lovasz hinge |
| Mixed precision | bf16 |
| Parameters / GFLOPs / FPS | 49.0 M / 459.5 / 69 (512 x 512, FP16, RTX 5880 Ada) |

Test results of the manuscript (single pass, %):

| Test set | IoU | F1 | Boundary IoU | Boundary F1 |
|---|---|---|---|---|
| WHU | 89.76 | 94.61 | 52.55 | 92.98 |
| Massachusetts | 72.20 | 83.86 | 37.31 | 88.56 |
| Inria | 79.12 | 88.35 | 25.51 | 69.56 |

```bash
python train.py --model unetpp_r50 --dataset whu    # or mass, inria, mass_x2
python test.py --model unetpp_r50 --dataset whu --weights runs/whu_unetpp_r50_s42/best_ema.pt
```
