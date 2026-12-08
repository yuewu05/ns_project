"""Execution settings kept separate from the scientific stimulus/analysis protocol."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os

import torch

from .common import read_json


@dataclass(frozen=True)
class RuntimeConfig:
    device: str = "cpu"
    batch_size: int = 8
    threads: int = 2

    def __post_init__(self):
        for name in ("batch_size", "threads"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.device, str):
            raise ValueError("device must be cpu, cuda, cuda:N or auto")
        if self.device != "auto":
            try:
                device = torch.device(self.device)
            except (ValueError, RuntimeError) as exc:
                raise ValueError(f"Invalid device: {self.device}") from exc
            if device.type not in ("cpu", "cuda") or (device.type == "cpu" and device.index is not None):
                raise ValueError("Supported devices: cpu, cuda, cuda:N, auto")

    @classmethod
    def load(cls, path=None, **overrides):
        values = read_json(path) if path is not None else {}
        if not isinstance(values, dict):
            raise ValueError("Runtime configuration must be a JSON object")
        unknown = values.keys() - {"device", "batch_size", "threads"}
        if unknown:
            raise ValueError(f"Unknown runtime settings: {sorted(unknown)}")
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    def to_dict(self):
        return asdict(self)


def resolve_device(requested):
    if isinstance(requested, torch.device):
        requested = str(requested)
    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    RuntimeConfig(device=requested)
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable. Install requirements-cuda121.txt in a compatible NVIDIA environment, or select --device cpu.")
        index = device.index if device.index is not None else 0
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} is unavailable; {torch.cuda.device_count()} visible device(s)")
        device = torch.device("cuda", index)
    return device


def configure_runtime(config):
    # Set before the first CUDA operation. Use FP32 throughout model inference.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(config.threads)
    torch.manual_seed(20261207)
    torch.use_deterministic_algorithms(True)


def inference_metadata(device, batch_size):
    device = torch.device(device)
    return {"device": str(device), "batch_size": batch_size, "cpu_threads": torch.get_num_threads(),
            "torch_version": str(torch.__version__), "cuda_runtime": torch.version.cuda,
            "precision": "float32", "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"}
