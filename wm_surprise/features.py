from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import Protocol, file_hash, read_json, write_json


def extract_features(dataset, output, device="cpu", batch_size=8):
    from .model import FrozenLeWM
    from .runtime import RuntimeConfig, inference_metadata, resolve_device
    RuntimeConfig(device=str(device), batch_size=batch_size)
    device = resolve_device(device)
    dataset, output = Path(dataset), Path(output)
    manifest = read_json(dataset / "manifest.json")
    protocol = Protocol(**manifest["protocol"])
    if output.exists():
        raise FileExistsError(f"Feature cache already exists: {output}")
    model = FrozenLeWM(device=device)
    parts, meta = {}, {k: [] for k in ("trajectory_id", "split", "magnitude", "color")}
    sample_hashes = {}
    for i, record in enumerate(manifest["records"]):
        path = dataset / record["file"]
        sample_hashes[record["file"]] = file_hash(path)
        with np.load(path, allow_pickle=False) as clip:
            result = model.extract(clip["pixels"], clip["actions"], protocol.event_frame, batch_size)
            magnitude, color = clip["magnitude"], clip["color"]
        for key, values in result.items():
            parts.setdefault(key, []).append(values)
        meta["trajectory_id"] += [record["trajectory_id"]] * len(magnitude)
        meta["split"] += [record["split"]] * len(magnitude)
        meta["magnitude"] += magnitude.tolist()
        meta["color"] += color.tolist()
        if (i + 1) % 5 == 0 or i == 0:
            print(f"Encoded {i + 1}/{len(manifest['records'])} base trajectories", flush=True)
    arrays = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    arrays.update(trajectory_id=np.array(meta["trajectory_id"]), split=np.array(meta["split"]),
                  magnitude=np.array(meta["magnitude"], dtype=np.float32), color=np.array(meta["color"], dtype=np.int8))
    arrays["label"] = (arrays["magnitude"] > 0).astype(np.int8)
    if any(not np.all(np.isfinite(v)) for v in arrays.values() if v.dtype.kind in "fi"):
        raise ValueError("Nonfinite latent features")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    write_json(output.with_suffix(".json"), {"phase": manifest["phase"], "protocol": protocol.to_dict(),
               "dataset_manifest_sha256": file_hash(dataset / "manifest.json"), "sample_sha256": sample_hashes,
               "model": model.metadata, "inference": inference_metadata(device, batch_size),
               "feature_sha256": file_hash(output)})
    return arrays


def load_features(path):
    path = Path(path)
    metadata = read_json(path.with_suffix(".json"))
    if metadata["feature_sha256"] != file_hash(path):
        raise ValueError("Feature cache checksum mismatch")
    with np.load(path, allow_pickle=False) as cache:
        arrays = {k: cache[k] for k in cache.files}
    return arrays, metadata
