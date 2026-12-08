from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from .common import ROOT, Protocol, file_hash, read_json, write_json
from .runtime import RuntimeConfig, configure_runtime, inference_metadata, resolve_device


def doctor(output=None, device="cpu"):
    info = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "torch": str(torch.__version__), "cuda_available": torch.cuda.is_available(),
            "cuda_runtime": torch.version.cuda, "requested_device": device, "gpus": [], "checks": {}, "packages": {}}
    device_ready = False
    try:
        if info["cuda_available"]:
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                info["gpus"].append({"index": index, "name": props.name, "memory_gib": props.total_memory / 1024**3,
                                     "compute_capability": list(torch.cuda.get_device_capability(index))})
        selected = resolve_device(device)
        probe = torch.ones((4, 4), device=selected)
        assert torch.isfinite(probe @ probe).all().item()
        if selected.type == "cuda":
            torch.cuda.synchronize(selected)
        info["device"] = str(selected)
        info["checks"]["device_compute"] = "passed"
        device_ready = True
    except Exception as exc:
        info["checks"]["device_compute"] = str(exc)
    for package in ["torch", "transformers", "numpy", "scipy", "scikit-learn", "matplotlib", "gymnasium", "einops", "Pillow", "joblib", "h5py", "hdf5plugin", "zstandard"]:
        try:
            info["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            info["packages"][package] = "MISSING"
    try:
        from .stimuli import make_env
        env = make_env()
        env.reset(seed=1)
        frame = env.render()
        assert frame.shape == (224, 224, 3) and frame.dtype == np.uint8
        env.close()
        info["checks"]["official_environment"] = "passed"
    except Exception as exc:
        info["checks"]["official_environment"] = str(exc)
    try:
        from .model import FrozenLeWM
        if not device_ready:
            raise RuntimeError("Skipped model check: requested device is unavailable or failed its compute check")
        model = FrozenLeWM(device=selected)
        assert all(not p.requires_grad for p in model.model.parameters()) and not model.model.training
        info["checks"]["official_checkpoint"] = "passed"
        info["model"] = model.metadata
    except Exception as exc:
        info["checks"]["official_checkpoint"] = str(exc)
    info["ready"] = all(value == "passed" for value in info["checks"].values())
    if output:
        write_json(output, info)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return info["ready"]


def freeze_protocol(protocol_path, pilot_path, output):
    protocol = Protocol.load(protocol_path)
    pilot = read_json(pilot_path)
    if pilot["phase"] != "pilot" or pilot["n_trajectories"] < 30:
        raise ValueError("Freeze requires at least 30 independent pilot trajectories")
    pilot_protocol = pilot["features"]["protocol"]
    for field in ["frames", "frame_skip", "history", "event_frame", "jump_magnitudes", "color_permutation"]:
        if json.dumps(protocol.to_dict()[field]) != json.dumps(pilot_protocol[field]):
            raise ValueError(f"Formal {field} differs from the pilot; rerun the pilot before freezing")
    if Path(output).exists():
        raise FileExistsError("Frozen protocol already exists; choose a new version filename")
    write_json(output, {"protocol": protocol.to_dict(), "frozen": True,
                        "pilot_summary_sha256": file_hash(pilot_path), "pilot": pilot,
                        "policy": "Do not tune with formal test data. New stimulus settings require a new pilot."})


def run(protocol_path, output, phase, device, batch_size):
    # Fail before stimulus generation if an explicitly requested GPU is unavailable.
    RuntimeConfig(device=str(device), batch_size=batch_size)
    device = resolve_device(device)
    from .stimuli import generate_dataset
    from .features import extract_features, load_features
    from .analysis import analyze, pilot_summary
    from .plots import condition_figure
    protocol_doc = read_json(protocol_path)
    if phase == "formal":
        if protocol_doc.get("frozen") is not True:
            raise ValueError("Formal runs require a frozen protocol. First run pilot, then freeze-protocol.")
        protocol = Protocol(**protocol_doc["protocol"])
        pilot_model = protocol_doc["pilot"]["features"]["model"]
        from .model import FrozenLeWM
        if FrozenLeWM(device=device).metadata != pilot_model:
            raise ValueError("Checkpoint/action statistics changed since pilot; rerun pilot")
    else:
        protocol = Protocol.load(protocol_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / "stimuli"
    if (dataset / "manifest.json").exists():
        manifest = read_json(dataset / "manifest.json")
        if manifest["phase"] != phase or json.dumps(manifest["protocol"], sort_keys=True) != json.dumps(protocol.to_dict(), sort_keys=True):
            raise ValueError("Existing output has a different phase/protocol; choose a new directory")
    else:
        manifest = generate_dataset(protocol, dataset, phase)
    features = output / "features.npz"
    features_reused = features.exists()
    if features_reused:
        _, metadata = load_features(features)
        if metadata["dataset_manifest_sha256"] != file_hash(dataset / "manifest.json"):
            raise ValueError("Existing features belong to another dataset manifest")
        for name, expected in metadata["sample_sha256"].items():
            if file_hash(dataset / name) != expected:
                raise ValueError(f"Stimulus changed after feature extraction: {name}")
    else:
        extract_features(dataset, features, device, batch_size)
    feature_metadata = read_json(features.with_suffix(".json"))
    analysis = output / "analysis"
    if phase == "pilot":
        result = pilot_summary(features, dataset, analysis)
    elif (analysis / "metrics.json").exists():
        result = read_json(analysis / "metrics.json")
        if result["features"]["feature_sha256"] != file_hash(features):
            raise ValueError("Existing analysis is stale")
    else:
        result = analyze(features, analysis)
        condition_figure(dataset, analysis / "conditions.png")
    write_json(output / "run_status.json", {"phase": phase, "status": "completed", "protocol": protocol.to_dict(),
               "n_trajectories": len(manifest["records"]), "n_clips": protocol.n_versions * len(manifest["records"]),
               "execution": inference_metadata(device, batch_size), "features_reused": features_reused,
               "feature_inference": feature_metadata.get("inference"),
               "metrics": str(analysis / ("pilot_summary.json" if phase == "pilot" else "metrics.json"))})
    print(f"Completed {phase}: {output.resolve()}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="Frozen LeWM motion anomaly: encoding, information and decoding analyses")
    parser.add_argument("--threads", type=int, help="CPU threads (overrides runtime JSON; default 2)")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("doctor", help="Check official environment, strict checkpoint loading, normalization and packages")
    p.add_argument("--output", type=Path)
    p.add_argument("--runtime-config", type=Path)
    p.add_argument("--device", help="cpu, cuda, cuda:N or auto (overrides runtime JSON)")
    p = sub.add_parser("generate")
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--phase", choices=["smoke", "pilot", "formal"], required=True)
    p = sub.add_parser("extract")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runtime-config", type=Path)
    p.add_argument("--device", help="cpu, cuda, cuda:N or auto (overrides runtime JSON)")
    p.add_argument("--batch-size", type=int, help="Images per encoder batch (overrides runtime JSON; default 8)")
    p = sub.add_parser("analyze")
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("pilot-summary")
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("freeze-protocol")
    p.add_argument("--protocol", type=Path, default=ROOT / "configs/formal.json")
    p.add_argument("--pilot-summary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("run", help="Resumable complete stimulus -> feature -> analysis pipeline")
    p.add_argument("--phase", choices=["smoke", "pilot", "formal"], required=True)
    p.add_argument("--protocol", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runtime-config", type=Path)
    p.add_argument("--device", help="cpu, cuda, cuda:N or auto (overrides runtime JSON)")
    p.add_argument("--batch-size", type=int, help="Images per encoder batch (overrides runtime JSON; default 8)")
    args = parser.parse_args()
    try:
        runtime = RuntimeConfig.load(getattr(args, "runtime_config", None), device=getattr(args, "device", None),
                                     batch_size=getattr(args, "batch_size", None), threads=args.threads)
        configure_runtime(runtime)
        if args.command in ("run", "extract"):
            resolve_device(runtime.device)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.command == "doctor":
        return 0 if doctor(args.output, runtime.device) else 1
    if args.command == "generate":
        from .stimuli import generate_dataset
        if args.phase == "formal":
            raise ValueError("Use run --phase formal with a frozen protocol so pilot provenance is validated")
        generate_dataset(Protocol.load(args.protocol), args.output, args.phase)
    elif args.command == "extract":
        from .features import extract_features
        extract_features(args.dataset, args.output, runtime.device, runtime.batch_size)
    elif args.command == "analyze":
        from .analysis import analyze
        analyze(args.features, args.output)
    elif args.command == "pilot-summary":
        from .analysis import pilot_summary
        pilot_summary(args.features, args.dataset, args.output)
    elif args.command == "freeze-protocol":
        freeze_protocol(args.protocol, args.pilot_summary, args.output)
    elif args.command == "run":
        run(args.protocol or ROOT / f"configs/{args.phase}.json", args.output, args.phase, runtime.device, runtime.batch_size)
    return 0
