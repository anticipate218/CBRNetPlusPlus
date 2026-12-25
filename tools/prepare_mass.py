"""Massachusetts Buildings -> datasets/mass (512 px tiles) and datasets/mass_x2 (the same tiles at 2x).

    python tools/prepare_mass.py --src /path/to/mass_buildings   # holds {train,valid,test}/{sat,map}

The UAGLNet / BuildingExtraction protocol: in training scenes pure-white no-data pixels become black
background; each 1500 px scene is padded to 1536 px and cut into 3 x 3 tiles. For mass_x2 the image is
upsampled bicubically and the label replicated, so a 2x prediction pools back onto the 1x tile.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

SPLITS = (("train", "train"), ("valid", "val"), ("test", "test"))
TILE, PAD_TO, GRID, FACTOR = 512, 1536, 3, 2


def read(path: Path) -> np.ndarray:
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        return np.asarray(im)


def to_rgb(a: np.ndarray) -> np.ndarray:
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    return np.ascontiguousarray(np.clip(a[..., :3], 0, 255).astype(np.uint8))


def to_mask(a: np.ndarray) -> np.ndarray:
    return ((a if a.ndim == 2 else a[..., 0]) > 127).astype(np.uint8)


def pad(a: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros((size, size) + a.shape[2:], dtype=a.dtype)
    out[: a.shape[0], : a.shape[1]] = a
    return out


def replicate(mask: np.ndarray, factor: int) -> np.ndarray:
    return np.repeat(np.repeat(mask, factor, axis=0), factor, axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="datasets/mass")
    ap.add_argument("--out-x2", default="datasets/mass_x2")
    args = ap.parse_args()
    roots = {1: Path(args.out), FACTOR: Path(args.out_x2)}

    for source, split in SPLITS:
        images = {p.stem: p for p in (Path(args.src) / source / "sat").glob("*.tif*")}
        labels = {p.stem: p for p in (Path(args.src) / source / "map").glob("*.tif*")}
        if not images or set(images) != set(labels):
            raise SystemExit(f"{source}: sat and map files are missing or do not match")
        for root in roots.values():
            for kind in ("img", "label"):
                (root / split / kind).mkdir(parents=True, exist_ok=True)
        for stem in sorted(images):
            image, mask = to_rgb(read(images[stem])), to_mask(read(labels[stem]))
            if split == "train":
                white = np.all(image == 255, axis=-1)
                image, mask = image.copy(), mask.copy()
                image[white] = 0
                mask[white] = 0
            h, w = image.shape[:2]
            big = np.asarray(Image.fromarray(image).resize((w * FACTOR, h * FACTOR), Image.BICUBIC))
            scales = {1: (pad(image, PAD_TO), pad(mask, PAD_TO)),
                      FACTOR: (pad(big, PAD_TO * FACTOR), pad(replicate(mask, FACTOR), PAD_TO * FACTOR))}
            for i in range(GRID):
                for j in range(GRID):
                    for scale, (img, lab) in scales.items():
                        size = TILE * scale
                        window = (slice(i * size, (i + 1) * size), slice(j * size, (j + 1) * size))
                        name = f"{stem}_r{i}_c{j}.png"
                        Image.fromarray(img[window]).save(roots[scale] / split / "img" / name, compress_level=1)
                        Image.fromarray(lab[window] * 255).save(roots[scale] / split / "label" / name,
                                                                compress_level=1)
        print(f"{split}: {len(images)} scenes, {len(images) * GRID * GRID} tiles", flush=True)


if __name__ == "__main__":
    main()
