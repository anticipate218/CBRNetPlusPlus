"""WHU Aerial Imagery Dataset (official 512 px crops) -> datasets/whu/{train,val,test}/{img,label}.

    python tools/prepare_whu.py --src "/path/to/3. The cropped image tiles and raster labels"

The source holds {train,val,test}/{image,label}; files are hard-linked (copied across drives).
"""
import argparse
import os
import shutil
from pathlib import Path

TILES = {"train": 4736, "val": 1036, "test": 2416}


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
    ap.add_argument("--out", default="datasets/whu")
    args = ap.parse_args()
    for split, expected in TILES.items():
        for source, target in (("image", "img"), ("label", "label")):
            folder = Path(args.src) / split / source
            if not folder.is_dir():
                raise SystemExit(f"missing {folder}")
            out = Path(args.out) / split / target
            out.mkdir(parents=True, exist_ok=True)
            files = [p for p in folder.iterdir() if p.suffix.lower() in (".tif", ".tiff", ".png")]
            for path in files:
                link_or_copy(path, out / path.name)
        count = len(files)
        print(f"{split}: {count} tiles" + ("" if count == expected else f" (expected {expected})"))


if __name__ == "__main__":
    main()
