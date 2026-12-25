# UANet (PVT-v2-B2)

J. Li, W. He, W. Cao, L. Zhang and H. Zhang, "UANet: An Uncertainty-Aware Network for Building Extraction From Remote Sensing Images," IEEE TGRS 2024.

| | |
|---|---|
| Code | the [official code](https://github.com/Henryjiepanli/Uncertainty-aware-Network) (commit 66dfef3), fetched at set-up time |
| Encoder weights | PVT-v2-B2, ImageNet (timm) |
| Loss | sum of the cross-entropies of the four heads |
| Mixed precision | fp16 |
| Parameters / GFLOPs / FPS | 25.6 M / 55.3 / 51 (512 x 512, FP16, RTX 5880 Ada) |

Test results of the manuscript (single pass, %):

| Test set | IoU | F1 | Boundary IoU | Boundary F1 |
|---|---|---|---|---|
| WHU | 89.94 | 94.71 | 51.56 | 93.45 |
| Massachusetts | 71.32 | 83.26 | 36.33 | 88.19 |
| Inria | 81.23 | 89.64 | 27.33 | 74.51 |
| Massachusetts, 2x input | 73.49 | | 39.60 | 90.28 |

```bash
python train.py --model uanet_pvt_b2 --dataset whu    # or mass, inria, mass_x2
python test.py --model uanet_pvt_b2 --dataset whu --weights runs/whu_uanet_pvt_b2_s42/best_ema.pt
```

The official repository has no licence, so its code is not redistributed here. Run `python tools/fetch_uanet.py` once; it clones the code into `official/`. The `ufm_layer1` module, which `UANet_pvt` never calls, is removed.
