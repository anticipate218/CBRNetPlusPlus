"""Download the released CBRNet++ weights into weights/ and check their SHA-256.

    python tools/download_weights.py                 # all four
    python tools/download_weights.py --datasets whu
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

RELEASE = "https://github.com/anticipate218/CBRNetPlusPlus/releases/download/weights-v1.0"
SHA256 = {
    "whu": "d30660dc7517733ead740791b0f53de2f05e8d5fdb365b9d4dea2b0a1e50e874",
    "mass": "5ac245a167cd57a95e1b8c571cbd8eb0d341da5bf211e0cb3dd7d7b21f61d68f",
    "inria": "a6cbe518bb364329df205af9127e113174349c1e964a17f7d68bdceaa3da46e3",
    "mass_x2": "e46ded0733ac1655c70e8e0768efd9461ec92a18a1daed308427bc7049abdbfe",
}
WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(SHA256), choices=list(SHA256))
    args = ap.parse_args()
    WEIGHTS.mkdir(exist_ok=True)
    for dataset in args.datasets:
        name = f"cbrnetpp_{dataset}.pt"
        target = WEIGHTS / name
        if target.is_file() and digest(target) == SHA256[dataset]:
            print(f"{name}: already downloaded")
            continue
        print(f"{name}: downloading (106 MB)", flush=True)
        part = WEIGHTS / f"{name}.part"
        urllib.request.urlretrieve(f"{RELEASE}/{name}", part)
        if digest(part) != SHA256[dataset]:
            part.unlink()
            sys.exit(f"{name}: checksum mismatch, please retry")
        part.replace(target)
        print(f"{name}: saved to {target}")


if __name__ == "__main__":
    main()
