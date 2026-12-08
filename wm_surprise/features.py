from __future__ import annotations

from pathlib import Path
import numpy as np

from .common import CONDITIONS, Protocol, file_hash, read_json, write_json
from .model import FrozenLeWM


def extract_features(dataset, output, device="cpu", batch_size=8):
    dataset, output = Path(dataset), Path(output)
    manifest = read_json(dataset / "manifest.json")
    protocol = Protocol(**manifest["protocol"])
    if output.exists():
        raise FileExistsError(f"Feature cache already exists: {output}")
    model = FrozenLeWM(device=device)
    parts = {}
    ids, conditions, splits, labels, colors = [], [], [], [], []
    sample_hashes = {}
    for i, record in enumerate(manifest["records"]):
        path = dataset / record["file"]
        sample_hashes[record["file"]] = file_hash(path)
        with np.load(path, allow_pickle=False) as clip:
            result = model.extract(clip["pixels"], clip["actions"], protocol.event_frame, batch_size)
        for key, values in result.items():
            parts.setdefault(key, []).append(values)
        ids.extend([record["trajectory_id"]] * 4)
        conditions.extend(CONDITIONS)
        splits.extend([record["split"]] * 4)
        labels.extend([0, 1, 0, 1])
        colors.extend([0, 0, 1, 1])
        if (i + 1) % 5 == 0 or i == 0:
            print(f"Encoded {i + 1}/{len(manifest['records'])} trajectories", flush=True)
    arrays = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    arrays.update(trajectory_id=np.array(ids), condition=np.array(conditions), split=np.array(splits),
                  label=np.array(labels), color=np.array(colors))
    if any(not np.all(np.isfinite(v)) for v in arrays.values() if v.dtype.kind in "fi"):
        raise ValueError("Nonfinite latent features")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    write_json(output.with_suffix(".json"), {"phase": manifest["phase"], "protocol": protocol.to_dict(),
               "dataset_manifest_sha256": file_hash(dataset / "manifest.json"), "sample_sha256": sample_hashes,
               "model": model.metadata, "feature_sha256": file_hash(output)})
    return arrays


def load_features(path):
    path = Path(path)
    metadata = read_json(path.with_suffix(".json"))
    if metadata["feature_sha256"] != file_hash(path):
        raise ValueError("Feature cache checksum mismatch")
    with np.load(path, allow_pickle=False) as cache:
        arrays = {k: cache[k] for k in cache.files}
    return arrays, metadata
