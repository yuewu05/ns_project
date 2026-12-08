"""Fetch pinned official sources and checkpoints; never execute remote pickle objects."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "leworldmodel": ("https://github.com/hongqin/leworldmodel.git", "bf04d3e8c3752ac24f3692fbc5f4cf50209fa765"),
    "stable-worldmodel": ("https://github.com/galilai-group/stable-worldmodel.git", "21446f1ede6d5284e981bd7b47f432b994e6d812"),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(opener, url, dest, expected=None):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected is None or sha256(dest) == expected):
        return
    part = dest.with_suffix(dest.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    with opener.open(req, timeout=120) as response:
        append = offset > 0 and response.status == 206
        total = int(response.headers.get("Content-Length", 0)) + (offset if append else 0)
        written = offset if append else 0
        with part.open("ab" if append else "wb") as f:
            while block := response.read(64 * 1024):
                f.write(block)
                written += len(block)
                if written // (8 * 1024**2) != (written - len(block)) // (8 * 1024**2):
                    print(f"{dest.name}: {written / 1024**2:.0f}/{total / 1024**2:.0f} MiB", flush=True)
    if expected and sha256(part) != expected:
        raise RuntimeError(f"SHA256 mismatch: {part}. Remove this partial file before retrying.")
    part.replace(dest)
    print(f"Downloaded {dest}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--no-proxy", action="store_true", help="Ignore proxy settings for this process only")
    p.add_argument("--endpoint", default="https://huggingface.co", help="Hub endpoint (e.g. https://hf-mirror.com)")
    p.add_argument("--with-training-data", action="store_true", help="Also download official ~3.43 GB archive for exact action normalization")
    p.add_argument("--sources-only", action="store_true", help="Fetch pinned source code only; skip model weights and training data (for development/CI)")
    args = p.parse_args()
    if args.sources_only and args.with_training_data:
        p.error("--sources-only and --with-training-data cannot be used together")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if args.no_proxy else urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]
    env = os.environ.copy()
    if args.no_proxy:
        env = {k: v for k, v in env.items() if k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
    for name, (url, revision) in SOURCES.items():
        dest = ROOT / "vendor" / name
        git = ["git", "-c", f"safe.directory={dest.as_posix()}"]
        if args.no_proxy:
            git += ["-c", "http.proxy=", "-c", "https.proxy="]
        if not dest.exists():
            subprocess.run(git + ["clone", url, str(dest)], check=True, env=env)
        subprocess.run(git + ["-C", str(dest), "checkout", "--detach", revision], check=True, env=env)
    if args.sources_only:
        print("Pinned source dependencies are ready; no model/data downloads requested.", flush=True)
        return
    repos = [("models", "quentinll/lewm-tworooms", ROOT / "assets" / "lewm-tworooms", ["config.json", "weights.pt"])]
    if args.with_training_data:
        repos.append(("datasets", "quentinll/lewm-tworooms", ROOT / "assets" / "training", ["tworoom.tar.zst"]))
    for kind, repo, dest, names in repos:
        dest.mkdir(parents=True, exist_ok=True)
        manifest_path = dest / "download_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
        else:
            with opener.open(f"{args.endpoint}/api/{kind}/{repo}", timeout=60) as response:
                info = json.load(response)
            manifest = {"repo": repo, "revision": info["sha"], "files": {}}
            for entry in info["siblings"]:
                if entry["rfilename"] in names:
                    filename = entry["rfilename"]
                    prefix = "datasets/" if kind == "datasets" else ""
                    raw_url = f"{args.endpoint}/{prefix}{repo}/raw/{info['sha']}/{filename}"
                    with opener.open(raw_url, timeout=60) as response:
                        body = response.read(1024**2)
                    oid = re.search(rb"oid sha256:([0-9a-f]{64})", body)
                    expected = oid.group(1).decode() if oid else hashlib.sha256(body).hexdigest()
                    manifest["files"][filename] = {"sha256": expected}
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for name in names:
            prefix = "datasets/" if kind == "datasets" else ""
            url = f"{args.endpoint}/{prefix}{repo}/resolve/{manifest['revision']}/{name}?download=true"
            download(opener, url, dest / name, manifest["files"][name]["sha256"])
            manifest["files"][name]["sha256"] = sha256(dest / name)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
