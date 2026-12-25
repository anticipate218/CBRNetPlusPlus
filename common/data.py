"""512 x 512 tile datasets and the training augmentation used for every model in the paper."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

# name -> folder under the data root, training epochs, input upsampling factor, folder holding the 1x labels
DATASETS = {
    "whu": {"folder": "whu", "epochs": 30, "scale": 1, "labels": "whu"},
    "mass": {"folder": "mass", "epochs": 60, "scale": 1, "labels": "mass"},
    "inria": {"folder": "inria", "epochs": 30, "scale": 1, "labels": "inria"},
    "mass_x2": {"folder": "mass_x2", "epochs": 60, "scale": 2, "labels": "mass"},
}
EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
LUMA = (0.299, 0.587, 0.114)


def load_image(path) -> torch.Tensor:
    with Image.open(path) as im:
        array = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))


def load_mask(path) -> torch.Tensor:
    """Binary label [1, H, W]; accepts 0/1 or 0/255 encodings."""
    with Image.open(path) as im:
        array = np.asarray(im.convert("L"), dtype=np.uint8)
    values = np.unique(array)
    if not np.isin(values, [0, 1, 255]).all():
        raise ValueError(f"non-binary label {path}: values {values.tolist()[:8]}")
    return torch.from_numpy((array > 0).astype(np.float32))[None]


def _files(folder: Path) -> dict:
    if not folder.is_dir():
        raise FileNotFoundError(f"missing folder {folder} (see the data preparation section of the README)")
    return {p.stem: p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS}


class TileDataset(Dataset):
    """<root>/<split>/img paired with <label_root>/<split>/label by file stem, in file-name order."""

    def __init__(self, root, split: str, label_root=None):
        images = _files(Path(root) / split / "img")
        labels = _files(Path(label_root or root) / split / "label")
        if set(images) != set(labels):
            raise ValueError(f"{root}/{split}: images and labels do not match")
        self.items = sorted((images[k], labels[k]) for k in images)
        self.items.sort(key=lambda pair: pair[0].name)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        image_path, label_path = self.items[index]
        return {"image": load_image(image_path), "mask": load_mask(label_path), "name": image_path.name}


def dataset_for(data_root, name: str, split: str) -> TileDataset:
    """Evaluation dataset: network inputs with their 1x labels."""
    spec = DATASETS[name]
    root = Path(data_root)
    return TileDataset(root / spec["folder"], split, root / spec["labels"])


def photometric_jitter(image: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    b = 1.0 + float(rng.uniform(-0.15, 0.15))
    c = 1.0 + float(rng.uniform(-0.15, 0.15))
    s = 1.0 + float(rng.uniform(-0.10, 0.10))
    weights = image.new_tensor(LUMA).view(3, 1, 1)
    for op in rng.permutation(3):
        if op == 0:
            image = image * b
        elif op == 1:
            mean = (image * weights).sum(0, keepdim=True).mean()
            image = (image - mean) * c + mean
        else:
            gray = (image * weights).sum(0, keepdim=True)
            image = gray + (image - gray) * s
        image = image.clamp(0.0, 1.0)
    return image


def _resize_pair(image, mask, size, antialias):
    image = F.interpolate(image[None], size=size, mode="bilinear", align_corners=False, antialias=antialias)[0]
    mask = F.interpolate(mask[None], size=size, mode="bilinear", align_corners=False, antialias=antialias)[0]
    return image, (mask >= 0.5).to(image.dtype)


def _fit_to_size(image, mask, h, w, rng):
    nh, nw = image.shape[-2:]
    ph, pw = max(0, h - nh), max(0, w - nw)
    if ph or pw:
        top = int(rng.integers(0, ph + 1))
        left = int(rng.integers(0, pw + 1))
        pad = (left, pw - left, top, ph - top)
        mode = "reflect" if max(pad) < min(nh, nw) else "replicate"
        image = F.pad(image[None], pad, mode=mode)[0]
        mask = F.pad(mask[None], pad, mode=mode)[0]
    nh, nw = image.shape[-2:]
    y = int(rng.integers(0, nh - h + 1))
    x = int(rng.integers(0, nw - w + 1))
    return image[:, y:y + h, x:x + w], mask[:, y:y + h, x:x + w]


def _dihedral(image, mask, rng):
    k = int(rng.integers(4))
    if bool(rng.random() < 0.5):
        image, mask = torch.flip(image, dims=(2,)), torch.flip(mask, dims=(2,))
    if k:
        image, mask = torch.rot90(image, k, dims=(1, 2)), torch.rot90(mask, k, dims=(1, 2))
    return image, mask


def augment(image, mask, rng, scale_range=(0.75, 1.25), scale_prob=0.7, color_prob=0.8):
    """Dihedral transform, random rescale (same output size) and photometric jitter."""
    image, mask = _dihedral(image, mask, rng)
    h, w = image.shape[-2:]
    if rng.random() < scale_prob:
        lo, hi = scale_range
        s = math.exp(float(rng.uniform(math.log(lo), math.log(hi))))
        nh, nw = max(8, int(round(h * s))), max(8, int(round(w * s)))
        if (nh, nw) != (h, w):
            image, mask = _resize_pair(image, mask, (nh, nw), s < 1.0)
            image, mask = _fit_to_size(image, mask, h, w, rng)
    if rng.random() < color_prob:
        image = photometric_jitter(image, rng)
    return image.clamp(0.0, 1.0).contiguous(), mask.contiguous()


def augment_crop(image, mask, rng, crop=512, scale_range=(0.75, 1.25), scale_prob=0.7, color_prob=0.8):
    """Random crop of real context (for the 2x protocol): rescale by cropping crop/s and resizing."""
    h, w = image.shape[-2:]
    s = 1.0
    if rng.random() < scale_prob:
        lo, hi = scale_range
        s = math.exp(float(rng.uniform(math.log(lo), math.log(hi))))
    src = max(8, min(int(round(crop / s)), h, w))
    y = int(rng.integers(0, h - src + 1))
    x = int(rng.integers(0, w - src + 1))
    image, mask = image[:, y:y + src, x:x + src], mask[:, y:y + src, x:x + src]
    if src != crop:
        image, mask = _resize_pair(image, mask, (crop, crop), src > crop)
    image, mask = _dihedral(image, mask, rng)
    if rng.random() < color_prob:
        image = photometric_jitter(image, rng)
    return image.clamp(0.0, 1.0).contiguous(), mask.contiguous()


def _generator(key: str) -> np.random.Generator:
    digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


class AugmentedTiles(Dataset):
    """Training set with augmentation seeded by (seed, epoch, file name), so runs are repeatable."""

    def __init__(self, base: TileDataset, seed: int):
        self.base, self.seed, self.epoch = base, int(seed), 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        sample = self.base[index]
        rng = _generator(f"recipe_v2:{self.seed}:{self.epoch}:{sample['name']}")
        image, mask = augment(sample["image"], sample["mask"], rng)
        return {"image": image, "mask": mask, "name": sample["name"]}


class AugmentedCrops(AugmentedTiles):
    """2x protocol: every 1024 px training tile gives two random 512 px crops per epoch."""

    def __init__(self, base: TileDataset, seed: int, repeats: int = 2):
        super().__init__(base, seed)
        self.repeats = repeats

    def __len__(self) -> int:
        return len(self.base) * self.repeats

    def __getitem__(self, index: int):
        tile, rep = divmod(int(index), self.repeats)
        sample = self.base[tile]
        rng = _generator(f"x2crop:{self.seed}:{self.epoch}:{sample['name']}:{rep}")
        image, mask = augment_crop(sample["image"], sample["mask"], rng)
        return {"image": image, "mask": mask, "name": sample["name"]}
