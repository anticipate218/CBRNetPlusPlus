# CBRNet++

**Coarse-to-Point Refinement for Boundary-Accurate Building Extraction From Remote Sensing Images**

PyTorch code and trained weights of CBRNet++, together with the code of the twelve methods it is compared with, all trained and tested under one protocol.

![Overview of CBRNet++](assets/overview.png)

[Abstract](#abstract) · [Results](#results) · [Weights and evaluation](#weights-and-evaluation) · [Installation](#installation) · [Datasets](#datasets) · [Training](#training-the-compared-methods) · [Licence](#licence)

## Abstract

Building extraction from very-high-resolution remote sensing images underpins urban mapping and change monitoring. Modern encoder–decoders reach high region overlap, but their remaining errors gather along building outlines, and dense decoders spend the same effort on every pixel to remove them. We propose **CBRNet++**, a coarse-to-point refinement network. An encoder–decoder predicts a coarse mask at stride 4, and a light point-wise multilayer perceptron then re-predicts only the 1/32 most uncertain pixels from the fused features and fixed Haar wavelet detail maps. During training, an error router that learns where the coarse mask is wrong chooses the points for the refiner; it is removed for inference. Under one protocol with 12 baselines on the WHU, Massachusetts, and Inria benchmarks, CBRNet++ obtains the highest mean IoU (81.65%), Boundary IoU (40.79%), and boundary F1 (86.30%) with 26.31 M parameters, 83.2 GFLOPs, and 80.2 frames per second. Point refinement raises the Boundary IoU of the network's own coarse mask by 1.13 points on WHU and 0.73 points on Massachusetts (three training seeds). How the training points are chosen matters little: router-ranked and uncertainty-ranked training differ by less than the variation between seeds.

## What is released

| Item | Where |
|---|---|
| CBRNet++ model and test script | [`cbrnetpp/`](cbrnetpp/), [`test.py`](test.py) |
| CBRNet++ weights: WHU, Massachusetts, Inria, Massachusetts 2× | [release `weights-v1.0`](https://github.com/anticipate218/CBRNetPlusPlus/releases/tag/weights-v1.0) |
| Code of the 12 compared methods, training loop, metrics, data preparation | [`baselines/`](baselines/), [`train.py`](train.py), [`tools/`](tools/) |
| CBRNet++ training code and loss | after the paper is published |
| Checkpoints of the compared methods | later |

## Results

### Means over WHU, Massachusetts and Inria

Single pass, without test-time augmentation; cost for one 512 × 512 image (FP16, RTX 5880 Ada). Best in **bold**.

| Method | IoU | Boundary IoU | Boundary F1 | HD95 (px) ↓ | Params (M) | GFLOPs | FPS |
|---|---|---|---|---|---|---|---|
| [U-Net](baselines/unet_r50/) | 79.64 | 37.25 | 82.63 | 25.98 | 32.5 | 85.1 | 203 |
| [U-Net++](baselines/unetpp_r50/) | 80.36 | 38.46 | 83.70 | 28.28 | 49.0 | 459.5 | 69 |
| [DeepLabV3+](baselines/deeplabv3p_r50/) | 78.48 | 34.29 | 80.93 | 25.59 | 26.7 | 73.1 | 232 |
| [PSPNet](baselines/pspnet_r50/) | 74.84 | 28.37 | 75.63 | 29.47 | 24.3 | 23.3 | 446 |
| [MA-Net](baselines/manet_r50/) | 79.87 | 37.58 | 82.89 | 24.37 | 147.4 | 148.8 | 125 |
| [SegFormer](baselines/segformer_b2/) | 80.01 | 36.43 | 83.51 | 23.57 | 24.7 | 50.1 | 96 |
| [FPN-PVT](baselines/fpn_pvt_b2/) | 81.11 | 38.65 | 85.08 | 22.65 | 26.8 | 71.7 | 99 |
| [UANet](baselines/uanet_pvt_b2/) | 80.83 | 38.41 | 85.38 | 22.22 | 25.6 | 55.3 | 51 |
| [BuildFormer](baselines/buildformer/) | 79.04 | 36.73 | 82.43 | 28.13 | 38.4 | 232.6 | 78 |
| [UAGLNet](baselines/uaglnet/) | 81.14 | 39.14 | 84.82 | 23.20 | 15.3 | 57.6 | 67 |
| [DSAT-Net](baselines/dsatnet/) | 81.24 | 39.44 | 84.88 | 24.16 | 48.5 | 115.1 | 67 |
| [SDSC-UNet](baselines/sdscunet/) | 80.69 | 38.21 | 84.30 | 22.36 | 21.3 | 59.0 | 43 |
| **CBRNet++** | **81.65** | **40.79** | **86.30** | **21.96** | 26.3 | 83.2 | 80 |

### Each benchmark

| Method | WHU IoU | WHU BIoU | Mass. IoU | Mass. BIoU | Inria IoU | Inria BIoU |
|---|---|---|---|---|---|---|
| U-Net | 89.42 | 51.78 | 70.94 | 35.58 | 78.55 | 24.39 |
| U-Net++ | 89.76 | 52.55 | 72.20 | 37.31 | 79.12 | 25.51 |
| DeepLabV3+ | 88.79 | 47.88 | 68.03 | 31.77 | 78.62 | 23.23 |
| PSPNet | 85.75 | 40.89 | 63.64 | 24.98 | 75.14 | 19.25 |
| MA-Net | 89.86 | 52.40 | 71.26 | 35.89 | 78.50 | 24.46 |
| SegFormer | 89.40 | 49.55 | 70.43 | 34.49 | 80.19 | 25.25 |
| FPN-PVT | 90.09 | 52.67 | 71.99 | 35.91 | 81.25 | 27.36 |
| UANet | 89.94 | 51.56 | 71.32 | 36.33 | 81.23 | 27.33 |
| BuildFormer | 89.19 | 51.05 | 69.78 | 35.63 | 78.14 | 23.52 |
| UAGLNet | 90.61 | 54.18 | 72.07 | 36.27 | 80.75 | 26.98 |
| DSAT-Net | 90.49 | 54.20 | **72.79** | 37.62 | 80.45 | 26.49 |
| SDSC-UNet | 90.03 | 53.29 | 71.09 | 34.47 | 80.96 | 26.89 |
| **CBRNet++** | **90.74** | **55.36** | 72.39 | **37.98** | **81.82** | **29.03** |

With eight-view test-time augmentation CBRNet++ reaches 91.11 / 73.12 / 82.36 IoU and 56.26 / 38.60 / 29.70 Boundary IoU on WHU / Massachusetts / Inria.

### Massachusetts at 2× input

Trained and tested on bicubically upsampled images, scored on the original grid.

| Method | IoU | Boundary IoU | Boundary F1 | HD95 (px) ↓ |
|---|---|---|---|---|
| FPN-PVT | 74.14 | 39.76 | 90.51 | 8.30 |
| UANet | 73.49 | 39.60 | 90.28 | 8.34 |
| **CBRNet++** | **74.73** | **41.91** | **91.39** | **8.22** |

### Accuracy against cost

<p align="center"><img src="assets/efficiency.png" width="640" alt="Mean Boundary IoU against GFLOPs; bubble area shows parameters, numbers show FPS"></p>

## What point refinement does

<p align="center"><img src="assets/refinement.jpg" width="760" alt="Coarse errors, refined pixels and final errors on a WHU tile"></p>

Top: a WHU test tile chosen to show the effect, with the errors of the coarse mask (white: correct building, red: false positive, blue: missed), the 3.125 % of pixels re-predicted (yellow; magenta where the label changes) and the errors after refinement. Middle: the boxed window with its IoU. Bottom: test Boundary IoU of the best baseline, of the coarse mask and of the refined output.

## Qualitative comparison

![Error maps on WHU and Massachusetts](assets/comparison.jpg)

Error maps with window IoU (%). The tiles are those on which CBRNet++ has the highest Boundary IoU of all methods, at the median of its margin; the windows are where most other methods err and CBRNet++ does not.

![Predicted outlines coloured by their distance to the true outline](assets/boundary.jpg)

Every predicted outline is coloured by its distance to the true outline; the number is the Boundary IoU of the whole tile.

## Inside the network

![Internal maps of CBRNet++](assets/modules.jpg)

Haar detail response, predicted signed distance, error-router map (used in training only), the pixels refined at test time, the logit corrections, and the errors before and after refinement (share of wrong pixels in the corner).

## Installation

Tested with Python 3.10 and PyTorch 2.5.1 (CUDA 12.4). Run all commands from the repository root.

```bash
git clone https://github.com/anticipate218/CBRNetPlusPlus.git
cd CBRNetPlusPlus
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Datasets

Download the [WHU aerial imagery dataset](http://gpcv.whu.edu.cn/data/building_dataset.html) (cropped 512 px tiles), the [Massachusetts Buildings dataset](https://www.cs.toronto.edu/~vmnih/data/) and the [Inria Aerial Image Labeling dataset](https://project.inria.fr/aerialimagelabeling/), then cut them into tiles:

```bash
python tools/prepare_whu.py --src "/path/to/3. The cropped image tiles and raster labels"
python tools/prepare_mass.py --src /path/to/mass_buildings          # holds {train,valid,test}/{sat,map}
python tools/prepare_inria.py --src /path/to/AerialImageDataset/train
```

```
datasets/
  whu/      {train,val,test}/{img,label}
  mass/     {train,val,test}/{img,label}
  mass_x2/  {train,val,test}/{img,label}    # the same tiles at 2x
  inria/    {train,val,test}/{img,label}
```

| Dataset | GSD | Train | Val | Test |
|---|---|---|---|---|
| WHU | 0.3 m | 4,736 | 1,036 | 2,416 |
| Massachusetts | 1.0 m | 1,233 | 36 | 90 |
| Inria | 0.3 m | 15,500 | 2,500 | 2,500 |

The Inria test labels are not public, so images 1–5 of each city serve as both validation and test set.

## Weights and evaluation

```bash
python tools/download_weights.py                          # all four CBRNet++ weights, 106 MB each
python test.py --model cbrnetpp --dataset whu             # IoU 90.74, Boundary IoU 55.36
python test.py --model cbrnetpp --dataset whu --tta       # IoU 91.11, Boundary IoU 56.26
python test.py --model cbrnetpp --dataset mass_x2 --save-masks outputs/mass_x2
```

| Weights | Test set | IoU | F1 | Boundary IoU | Boundary F1 |
|---|---|---|---|---|---|
| `cbrnetpp_whu.pt` | WHU | 90.74 | 95.14 | 55.36 | 94.26 |
| `cbrnetpp_mass.pt` | Massachusetts | 72.39 | 83.98 | 37.98 | 89.24 |
| `cbrnetpp_inria.pt` | Inria | 81.82 | 90.00 | 29.03 | 75.41 |
| `cbrnetpp_mass_x2.pt` | Massachusetts, 2× input | 74.73 | 85.54 | 41.91 | 91.39 |

Each file holds the EMA weights of the epoch with the best validation IoU. The metrics are accumulated over all test pixels; Boundary IoU uses a 2 px band and Boundary F1 a 2 px tolerance. `--selection router` ranks the refined pixels with the error router instead of the uncertainty.

## Training the compared methods

```bash
python train.py --model fpn_pvt_b2 --dataset whu          # or mass, inria, mass_x2
python test.py --model fpn_pvt_b2 --dataset whu --weights runs/whu_fpn_pvt_b2_s42/best_ema.pt
```

DSAT-Net and SDSC-UNet are built for 512 × 512 inputs and cannot run `mass_x2`.

Models: `unet_r50`, `unetpp_r50`, `deeplabv3p_r50`, `pspnet_r50`, `manet_r50`, `segformer_b2`, `fpn_pvt_b2`, `uanet_pvt_b2`, `buildformer`, `uaglnet`, `dsatnet`, `sdscunet`. Each folder in [`baselines/`](baselines/) gives the source, encoder weights, loss and results of its method. Pretrained encoder weights are downloaded automatically, except Shunted-T for [SDSC-UNet](baselines/sdscunet/); run `python tools/fetch_uanet.py` once before using [UANet](baselines/uanet_pvt_b2/).

All methods share one protocol:

- 512 × 512 inputs; random flips and 90° rotations, random rescaling in [0.75, 1.25] (p = 0.7) and brightness, contrast and saturation jitter (p = 0.8);
- AdamW with learning rate 3e-4 (pretrained encoder × 0.2) and weight decay 0.01 (none on 1-D parameters), 3-epoch warm-up and cosine decay to 1e-6;
- batch size 8, gradient clipping at 1.0 and an exponential moving average of the weights (0.999);
- 30 epochs on WHU and Inria, 60 on Massachusetts; the EMA checkpoint with the best validation IoU is tested.

## Repository layout

```
cbrnetpp/     CBRNet++ model
baselines/    the 12 compared methods, one folder each
common/       data pipeline, training engine, losses, metrics
tools/        data preparation, weight download, UANet set-up
train.py      training of the compared methods
test.py       evaluation of CBRNet++ and the compared methods
```

## Licence

The code of this repository is released under the [Apache License 2.0](LICENSE), except for the third-party files below, which keep their own licences.

| Files | Source | Licence |
|---|---|---|
| `baselines/uaglnet/UAGLNet.py` | [Dstate/UAGLNet](https://github.com/Dstate/UAGLNet) `1f1d7dd`, unmodified | Apache-2.0 |
| `baselines/dsatnet/DSATNet.py`, `baselines/sdscunet/SDSCUNet.py` | [stdcoutzrh/BuildingExtraction](https://github.com/stdcoutzrh/BuildingExtraction) `bcb7fa1`, unmodified | GPL-3.0 |
| `baselines/buildformer/buildformer.py` | re-implementation of [WangLibo1995/BuildFormer](https://github.com/WangLibo1995/BuildFormer) `c20f158` | GPL-3.0 |
| UANet (not included) | [Henryjiepanli/Uncertainty-aware-Network](https://github.com/Henryjiepanli/Uncertainty-aware-Network) `66dfef3` | no licence; fetched by `tools/fetch_uanet.py` |

The vendored folders keep their upstream licence files. The general networks come from [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) (MIT) and the PVT-v2 encoder from [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0). Pretrained weights keep their own terms; in particular, the MiT-B2 weights used by SegFormer are for non-commercial use.

## Citation

The paper is in preparation; its BibTeX entry will be added here.

## Acknowledgements

We thank the authors of the compared methods, of timm and of segmentation_models.pytorch for releasing their code.
