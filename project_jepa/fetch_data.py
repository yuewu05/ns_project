"""Selective, resumable download of the two official Mental-Pong pickle members."""
import argparse
from pathlib import Path
import subprocess
import struct
import zipfile
import zlib

URL = "https://zenodo.org/records/13952210/files/MentalPong.zip"
SIZE = 6145726435
TAIL = 262144
ROOT = Path("data/raw")


def segment(start, stop, path):
    if path.exists() and path.stat().st_size == stop - start:
        return
    tmp = path.with_suffix(".part")
    for attempt in range(6):
        offset = start + (tmp.stat().st_size if tmp.exists() else 0)
        if offset == stop:
            break
        if offset > stop:
            raise IOError(f"Invalid partial chunk: {tmp}")
        with tmp.open("ab") as stream:
            result = subprocess.run(["curl", "-fsSL", "--max-time", "300",
                                     "--max-filesize", str(stop - offset), "-r",
                                     f"{offset}-{stop-1}", URL], stdout=stream)
        if result.returncode and attempt == 5:
            result.check_returncode()
    if tmp.stat().st_size != stop - start:
        raise IOError("Invalid HTTP Range response")
    tmp.replace(path)


def fetch(info):
    name = Path(info.filename).name
    dest = ROOT / name
    if dest.exists() and dest.stat().st_size == info.file_size:
        if checksum(dest) == info.CRC:
            return
        raise IOError(f"CRC mismatch for existing file {dest}")
    start = SIZE - TAIL + info.header_offset
    end = start + info.compress_size + 1024
    parts = []
    step = 16 * 1024**2
    for offset in range(start, end, step):
        part = ROOT / f"{name}.{offset}.chunk"
        segment(offset, min(offset + step, end), part)
        parts.append(part)
    if info.compress_type != zipfile.ZIP_DEFLATED:
        raise ValueError("Unexpected ZIP compression method")
    decoder = zlib.decompressobj(-15)
    remaining = info.compress_size
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as out:
        for i, part in enumerate(parts):
            block = part.read_bytes()
            if i == 0:
                n, extra = struct.unpack_from("<HH", block, 26)
                if block[:4] != b"PK\x03\x04" or block[30:30+n].decode() != info.filename:
                    raise IOError("Wrong member in HTTP response")
                block = block[30+n+extra:]
            out.write(decoder.decompress(block[:remaining]))
            remaining -= min(remaining, len(block))
        out.write(decoder.flush())
    if not decoder.eof or tmp.stat().st_size != info.file_size or checksum(tmp) != info.CRC:
        raise IOError(f"Integrity check failed for {name}")
    tmp.replace(dest)
    print(dest, info.file_size, "CRC32 OK", flush=True)


def checksum(path):
    crc = 0
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            crc = zlib.crc32(block, crc)
    return crc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--animals", nargs="+", choices=["mahler", "perle"], default=["mahler", "perle"])
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    tail = ROOT / "tail.bin"
    segment(SIZE - TAIL, SIZE, tail)
    with zipfile.ZipFile(tail) as archive:
        for animal in args.animals:
            fetch(archive.getinfo(f"MentalPong/data/{animal}_hand_dmfc_dataset_50ms.pkl"))
