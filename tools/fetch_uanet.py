"""Clone the official UANet code into baselines/uanet_pvt_b2/official (it has no licence, so it is not
redistributed with this repository)."""
import subprocess
from pathlib import Path

URL = "https://github.com/Henryjiepanli/Uncertainty-aware-Network"
COMMIT = "66dfef3ae0c3e11981c7fa11dd5b296bb7f9a458"
DEST = Path(__file__).resolve().parents[1] / "baselines" / "uanet_pvt_b2" / "official"


def git(*args):
    subprocess.run(["git", *args], check=True)


if __name__ == "__main__":
    if not (DEST / ".git").is_dir():
        git("clone", "--quiet", URL, str(DEST))
    git("-C", str(DEST), "-c", "advice.detachedHead=false", "checkout", "--quiet", COMMIT)
    print(f"UANet {COMMIT[:7]} is ready in {DEST}")
