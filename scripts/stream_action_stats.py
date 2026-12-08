"""Read official HDF5 action column through a bounded, lazily spooled archive stream.

This can avoid downloading image data when HDF5 metadata/action chunks are near
the beginning. If they are beyond the bound, use fetch_assets --with-training-data.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

import h5py
import hdf5plugin
import numpy as np
import zstandard

ROOT = Path(__file__).resolve().parents[1]


class LazyArchiveFile(io.RawIOBase):
    """Seekable view of one tar member, progressively caching a bounded prefix."""
    def __init__(self, source, size, max_prefix, temp_dir=None):
        super().__init__()
        self.source, self.size, self.max_prefix = source, size, max_prefix
        self.cache = tempfile.TemporaryFile(dir=temp_dir)
        self.available = self.position = 0
        self.digest = hashlib.sha256()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        position = offset + (self.position if whence == io.SEEK_CUR else self.size if whence == io.SEEK_END else 0)
        if position < 0:
            raise ValueError("Negative seek")
        self.position = position
        return position

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.position
        end = min(self.position + n, self.size)
        if end > self.max_prefix:
            raise OSError(f"HDF5 requested offset {end / 1024**2:.1f} MiB; bounded stream limit is {self.max_prefix / 1024**2:.1f} MiB. Use full archive download.")
        while self.available < end:
            block = self.source.read(min(1024**2, end - self.available))
            if not block:
                raise EOFError("Archive member ended early")
            self.cache.seek(self.available)
            self.cache.write(block)
            self.digest.update(block)
            old = self.available
            self.available += len(block)
            if self.available // (256 * 1024**2) > old // (256 * 1024**2):
                print(f"HDF5 prefix cached: {self.available / 1024**2:.1f} MiB", flush=True)
        self.cache.seek(self.position)
        result = self.cache.read(max(0, end - self.position))
        self.position += len(result)
        return result

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

    def close(self):
        self.cache.close()
        super().close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument("--no-proxy", action="store_true")
    p.add_argument("--max-prefix-mib", type=int, default=1024)
    p.add_argument("--output", type=Path, default=ROOT / "assets/action_stats.json")
    args = p.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if args.no_proxy else urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]
    # Pin the same official dataset revision used by the proposal's current Hub archive.
    revision = "6903a2de048b13819d812da0b4dd661290bc01e4"
    base = f"{args.endpoint}/datasets/quentinll/lewm-tworooms"
    url = f"{base}/resolve/{revision}/tworoom.tar.zst?download=true"
    with opener.open(url, timeout=60) as compressed:
        with zstandard.ZstdDecompressor().stream_reader(compressed) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as archive:
                for member in archive:
                    print(f"Archive member: {member.name} ({member.size / 1024**2:.1f} MiB)", flush=True)
                    if not member.isfile() or not member.name.endswith(".h5"):
                        continue
                    temp_dir = ROOT / "assets/training"
                    temp_dir.mkdir(parents=True, exist_ok=True)
                    required = min(member.size, args.max_prefix_mib * 1024**2)
                    if required > shutil.disk_usage(temp_dir).free - 2 * 1024**3:
                        raise OSError("Insufficient project disk space for bounded HDF5 spool")
                    with archive.extractfile(member) as source:
                        with LazyArchiveFile(source, member.size, args.max_prefix_mib * 1024**2, temp_dir=temp_dir) as virtual:
                            with h5py.File(virtual, "r") as dataset:
                                print("HDF5 columns:", list(dataset), flush=True)
                                actions = np.asarray(dataset["action"], dtype=np.float64).reshape(-1, 2)
                                actions = actions[np.isfinite(actions).all(axis=1)]
                            stats = {"source_kind": "official_pretraining_dataset", "source": "quentinll/lewm-tworooms/tworoom.h5",
                                     "revision": revision, "archive_member": member.name,
                                     "n": len(actions), "mean": actions.mean(0).tolist(), "std": actions.std(0, ddof=1).tolist(),
                                     "std_ddof": 1, "column": "action", "normalize_before_blocking": True,
                                     "retrieval": "bounded HDF5 prefix from pinned HTTPS archive; full archive hash not verified",
                                     "hdf5_prefix_bytes": virtual.available, "hdf5_prefix_sha256": virtual.digest.hexdigest()}
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf-8")
                    print(json.dumps(stats, indent=2), flush=True)
                    return
    raise FileNotFoundError("No .h5 member in official archive")


if __name__ == "__main__":
    main()
