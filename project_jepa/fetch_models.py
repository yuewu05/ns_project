"""Fetch the official inference source and model checkpoints without importing PyTorch."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import zipfile

REV = "204698b45b3712590f06245fbfba32d3be539812"
R3M_SHA = "92a0fdebacc8c5a4af817376f9bb94eb2cacc26c57efb612e3aa905c3f487952"


def download(url, dest, size=None, sha=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    target = dest if dest.exists() else dest.with_suffix(".part")
    if not target.exists() or (size and target.stat().st_size < size):
        subprocess.run(["curl", "-fL", "--retry", "3", "-C", "-", url, "-o", str(target)], check=True)
    if size and target.stat().st_size != size:
        raise ValueError(f"Incorrect length: {target}")
    if sha:
        digest = hashlib.sha256()
        with target.open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                digest.update(block)
        if digest.hexdigest() != sha:
            raise ValueError(f"Unexpected SHA256: {target}")
    if not zipfile.is_zipfile(target):
        raise ValueError(f"Invalid archive: {target}")
    if target != dest:
        target.rename(dest)


def source():
    dest = Path("vendor") / f"vjepa2-{REV}.zip"
    if (dest.with_suffix("") / "src/hub/backbones.py").is_file():
        return
    download("https://codeload.github.com/facebookresearch/vjepa2/zip/"+REV, dest)
    with zipfile.ZipFile(dest) as z:
        for key in z.namelist():
            if key.startswith(f"vjepa2-{REV}/src/") or key == f"vjepa2-{REV}/LICENSE":
                z.extract(key, dest.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["source", "jepa", "r3m"])
    parser.add_argument("--hf-mirror", action="store_true", help="R3M only. SHA256 checked.")
    args = parser.parse_args()
    if args.name in ("source", "jepa"):
        source()
    if args.name == "jepa":
        download("https://dl.fbaipublicfiles.com/vjepa2/vitl.pt", Path("weights/jepa.pt"), 5127726842)
    if args.name == "r3m":
        domain = "hf-mirror.com" if args.hf_mirror else "huggingface.co"
        download("https://"+domain+"/anayebi/mental-sim-models/resolve/main/R3M%2BLSTM_physion.pt",
                 Path("weights/r3m.pt"), 270658970, R3M_SHA)
