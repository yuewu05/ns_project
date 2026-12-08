"""Recover exact action normalization from the official TwoRoom HDF5 (no pixels loaded)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hdf5", type=Path)
    p.add_argument("--archive", type=Path, default=ROOT / "assets/training/tworoom.tar.zst")
    p.add_argument("--output", type=Path, default=ROOT / "assets/action_stats.json")
    args = p.parse_args()
    if args.hdf5 is None:
        import zstandard
        dest = ROOT / "assets/training/tworoom.h5"
        if not dest.exists():
            with args.archive.open("rb") as compressed, zstandard.ZstdDecompressor().stream_reader(compressed) as reader:
                with tarfile.open(fileobj=reader, mode="r|") as archive:
                    for member in archive:
                        if member.isfile() and member.name.endswith(".h5"):
                            # Extract bytes to a fixed project path; never trust archive member paths.
                            import shutil
                            if member.size > shutil.disk_usage(dest.parent).free - 2 * 1024**3:
                                raise OSError(f"HDF5 needs {member.size / 1024**3:.1f} GiB; preserve at least 2 GiB of free disk space")
                            partial = dest.with_suffix(".h5.part")
                            with archive.extractfile(member) as source, partial.open("wb") as output:
                                shutil.copyfileobj(source, output, length=1024**2)
                            partial.replace(dest)
                            print(f"Extracted {member.name} -> {dest}", flush=True)
                            break
                    else:
                        raise FileNotFoundError("No HDF5 found in archive")
        args.hdf5 = dest
    import h5py
    import hdf5plugin  # registers upstream dataset compression filters
    with h5py.File(args.hdf5, "r") as dataset:
        print("HDF5 columns:", list(dataset), flush=True)
        if "action" not in dataset:
            raise ValueError("Expected top-level action column in official HDF5")
        actions = np.asarray(dataset["action"], dtype=np.float64)
    actions = actions.reshape(-1, 2)
    actions = actions[np.isfinite(actions).all(axis=1)]
    # Official train.py normalizes raw 2D actions before reshaping into 10D blocks.
    # get_column_normalizer uses torch.std() (Bessel correction, ddof=1).
    stats = {"source_kind": "official_pretraining_dataset", "source": "quentinll/lewm-tworooms/tworoom.h5",
             "n": len(actions), "mean": actions.mean(0).tolist(), "std": actions.std(0, ddof=1).tolist(),
             "std_ddof": 1, "column": "action", "normalize_before_blocking": True}
    manifest = args.archive.parent / "download_manifest.json"
    if manifest.exists():
        stats["download_manifest"] = json.loads(manifest.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
