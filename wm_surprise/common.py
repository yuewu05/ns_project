from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("A", "B", "C", "D")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def official_imports():
    """Use the pinned source checkout without installing unrelated simulation suites."""
    source = ROOT / "vendor" / "stable-worldmodel"
    if not (source / "stable_worldmodel").is_dir():
        raise FileNotFoundError("Run scripts/fetch_assets.py first to fetch official sources")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Protocol:
    seed: int = 20261207
    trajectories: int = 300
    frames: int = 6
    frame_skip: int = 5
    history: int = 3
    event_frame: int = 3
    jump_pixels: float = 64.0
    color_permutation: tuple = (1, 2, 0)
    train_fraction: float = 0.6
    validation_fraction: float = 0.2
    target_fpr: float = 0.1
    logistic_c: tuple = (0.01, 0.1, 1.0, 10.0)
    pca_components: tuple = (None, 16, 32)
    bootstrap_samples: int = 2000
    example_units: int = 8

    def __post_init__(self):
        if self.trajectories < 10 or self.frames <= self.event_frame:
            raise ValueError("Need >=10 base trajectories and frames > event_frame")
        if self.history != 3 or self.frame_skip != 5 or self.event_frame < self.history:
            raise ValueError("Official TwoRoom checkpoint requires history=3, frame_skip=5, event_frame>=3")
        if not (0 < self.train_fraction < 1 and 0 < self.validation_fraction < 1 and self.train_fraction + self.validation_fraction < 1):
            raise ValueError("Invalid split fractions")
        if not 0 < self.target_fpr < 1 or self.bootstrap_samples < 1:
            raise ValueError("Invalid target FPR/bootstrap count")
        if sorted(self.color_permutation) != [0, 1, 2] or tuple(self.color_permutation) == (0, 1, 2):
            raise ValueError("Specify a nonidentity RGB permutation")
        if self.jump_pixels <= 5 * (2**0.5) * self.frame_skip:
            raise ValueError("Jump must exceed the maximum normal block displacement")
        if not self.logistic_c or any(c <= 0 for c in self.logistic_c):
            raise ValueError("logistic_c must contain positive regularization strengths")
        if not self.pca_components or any(k is not None and (not isinstance(k, int) or k < 1) for k in self.pca_components):
            raise ValueError("Invalid PCA candidates")
        if not isinstance(self.example_units, int) or self.example_units < 1:
            raise ValueError("example_units must be a positive integer")

    @classmethod
    def load(cls, path):
        values = read_json(path)
        unknown = values.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown protocol fields: {unknown}")
        return cls(**values)

    def to_dict(self):
        return asdict(self)


def grouped_split(ids, protocol):
    import numpy as np
    ids = np.asarray(ids)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Split expects unique base trajectory IDs")
    order = np.random.default_rng(protocol.seed).permutation(len(ids))
    n_train = int(len(ids) * protocol.train_fraction)
    n_val = int(len(ids) * protocol.validation_fraction)
    if min(n_train, n_val, len(ids) - n_train - n_val) < 1:
        raise ValueError("Split would have an empty group")
    split = np.full(len(ids), "test", dtype="U10")
    split[order[:n_train]] = "train"
    split[order[n_train:n_train + n_val]] = "validation"
    return split
