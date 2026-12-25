# DeepLabV3+ (ResNet-50)

L.-C. Chen, Y. Zhu, G. Papandreou, F. Schroff and H. Adam, "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation," ECCV 2018.

| | |
|---|---|
| Code | [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) `DeepLabV3Plus` (MIT) |
| Encoder weights | ResNet-50, torchvision `IMAGENET1K_V2` |
| Loss | binary cross-entropy + Lovasz hinge |
| Mixed precision | bf16 |
| Parameters / GFLOPs / FPS | 26.7 M / 73.1 / 232 (512 x 512, FP16, RTX 5880 Ada) |

Test results of the manuscript (single pass, %):

| Test set | IoU | F1 | Boundary IoU | Boundary F1 |
|---|---|---|---|---|
| WHU | 88.79 | 94.06 | 47.88 | 91.95 |
| Massachusetts | 68.03 | 80.97 | 31.77 | 84.05 |
| Inria | 78.62 | 88.03 | 23.23 | 66.79 |

```bash
python train.py --model deeplabv3p_r50 --dataset whu    # or mass, inria, mass_x2
python test.py --model deeplabv3p_r50 --dataset whu --weights runs/whu_deeplabv3p_r50_s42/best_ema.pt
```
