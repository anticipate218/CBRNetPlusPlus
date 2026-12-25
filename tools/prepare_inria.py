"""Inria Aerial Image Labeling -> datasets/inria/{train,val,test}/{img,label}, 512 px tiles.

    python tools/prepare_inria.py --src /path/to/AerialImageDataset/train   # holds images/ and gt/

Images 1-5 of each city are the validation and test set (25 scenes), images 6-36 the training set (155).
Each 5000 px scene is padded to 5120 px and cut into 10 x 10 tiles.
"""
import argparse
import os
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

TILE, PAD_TO, GRID = 512, 5120, 10


def pad(a: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros((size, size) + a.shape[2:], dtype=a.dtype)
    out[: a.shape[0], : a.shape[1]] = a
    return out


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="datasets/inria")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    images = sorted(p for p in (src / "images").iterdir() if p.suffix.lower() in (".tif", ".tiff"))
    if not images:
        raise SystemExit(f"no scenes in {src / 'images'}")
    for split in ("train", "val", "test"):
        for kind in ("img", "label"):
            (out / split / kind).mkdir(parents=True, exist_ok=True)

    Image.MAX_IMAGE_PIXELS = None
    for n, path in enumerate(images, 1):
        number = int(re.search(r"(\d+)$", path.stem).group(1))
        split = "val" if number <= 5 else "train"
        with Image.open(path) as im:
            image = pad(np.asarray(im.convert("RGB")), PAD_TO)
        with Image.open(src / "gt" / path.name) as gt:
            mask = pad((np.asarray(gt.convert("L")) > 127).astype(np.uint8) * 255, PAD_TO)
        for r in range(GRID):
            for c in range(GRID):
                window = (slice(r * TILE, (r + 1) * TILE), slice(c * TILE, (c + 1) * TILE))
                name = f"{path.stem}_r{r}_c{c}.png"
                for kind, array in (("img", image), ("label", mask)):
                    target = out / split / kind / name
                    Image.fromarray(array[window]).save(target, compress_level=1)
                    if split == "val":
                        link_or_copy(target, out / "test" / kind / name)
        print(f"{n}/{len(images)} {path.stem} -> {split}", flush=True)


if __name__ == "__main__":
    main()
