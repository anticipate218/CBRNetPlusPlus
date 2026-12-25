# PSPNet (ResNet-50)

H. Zhao, J. Shi, X. Qi, X. Wang and J. Jia, "Pyramid Scene Parsing Network," CVPR 2017.

| | |
|---|---|
| Code | [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) `PSPNet` (MIT) |
| Encoder weights | ResNet-50, torchvision `IMAGENET1K_V2` |
| Loss | binary cross-entropy + Lovasz hinge |
| Mixed precision | bf16 |
| Parameters / GFLOPs / FPS | 24.3 M / 23.3 / 446 (512 x 512, FP16, RTX 5880 Ada) |

Test results of the manuscript (single pass, %):

| Test set | IoU | F1 | Boundary IoU | Boundary F1 |
|---|---|---|---|---|
| WHU | 85.75 | 92.33 | 40.89 | 88.75 |
| Massachusetts | 63.64 | 77.78 | 24.98 | 77.59 |
| Inria | 75.14 | 85.80 | 19.25 | 60.56 |

```bash
python train.py --model pspnet_r50 --dataset whu    # or mass, inria, mass_x2
python test.py --model pspnet_r50 --dataset whu --weights runs/whu_pspnet_r50_s42/best_ema.pt
```
