from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
COLORS = ("original", "recolored")


def _json_safe(obj):
    """NaN/inf become null so that small or degenerate runs can still be written as strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "tolist"):
        return _json_safe(obj.tolist())
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        return _json_safe(obj.item())
    return obj


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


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
    frames: int = 9
    frame_skip: int = 5
    history: int = 3
    event_frame: int = 5
    # Distance (pixels) between the action-determined position and the jumped position; 0 = normal.
    jump_magnitudes: tuple = (0.0, 8.0, 16.0, 32.0, 64.0)
    color_permutation: tuple = (1, 2, 0)
    train_fraction: float = 0.6
    validation_fraction: float = 0.2
    target_fpr: float = 0.1
    logistic_c: tuple = (0.01, 0.1, 1.0, 10.0)
    pca_components: tuple = (None, 16, 32)
    fisher_pca_components: tuple = (8, 16, 32)
    mi_bins: int = 8
    mi_shuffles: int = 200
    unit_permutations: int = 1000
    fdr_q: float = 0.05
    bootstrap_samples: int = 2000
    example_units: int = 8

    def __post_init__(self):
        if self.trajectories < 10 or self.frames <= self.event_frame:
            raise ValueError("Need >=10 base trajectories and frames > event_frame")
        if self.history != 3 or self.frame_skip != 5 or self.event_frame < self.history:
            raise ValueError("Official TwoRoom checkpoint requires history=3, frame_skip=5, event_frame>=3")
        magnitudes = [float(m) for m in self.jump_magnitudes]
        if (len(magnitudes) < 3 or magnitudes[0] != 0 or any(b <= a for a, b in zip(magnitudes, magnitudes[1:]))
                or not all(math.isfinite(m) for m in magnitudes)):
            raise ValueError("jump_magnitudes must start at 0, increase strictly and contain >=2 nonzero levels")
        if not (0 < self.train_fraction < 1 and 0 < self.validation_fraction < 1 and self.train_fraction + self.validation_fraction < 1):
            raise ValueError("Invalid split fractions")
        if not 0 < self.target_fpr < 1 or self.bootstrap_samples < 1:
            raise ValueError("Invalid target FPR/bootstrap count")
        if sorted(self.color_permutation) != [0, 1, 2] or tuple(self.color_permutation) == (0, 1, 2):
            raise ValueError("Specify a nonidentity RGB permutation")
        if not self.logistic_c or any(c <= 0 for c in self.logistic_c):
            raise ValueError("logistic_c must contain positive regularization strengths")
        if not self.pca_components or any(k is not None and (not isinstance(k, int) or k < 1) for k in self.pca_components):
            raise ValueError("Invalid decoder PCA candidates")
        if not self.fisher_pca_components or any(not isinstance(k, int) or k < 1 for k in self.fisher_pca_components):
            raise ValueError("Invalid Fisher-information PCA candidates")
        if self.mi_bins < 2 or self.mi_shuffles < 1 or self.unit_permutations < 1 or not 0 < self.fdr_q < 1:
            raise ValueError("Invalid information/permutation settings")
        if not isinstance(self.example_units, int) or self.example_units < 1:
            raise ValueError("example_units must be a positive integer")

    @property
    def magnitudes(self):
        return tuple(float(m) for m in self.jump_magnitudes)

    @property
    def n_versions(self):
        return 2 * len(self.jump_magnitudes)

    def versions(self):
        """Version order inside every trajectory file: color-major, then increasing magnitude."""
        return [(color, magnitude) for color in range(2) for magnitude in self.magnitudes]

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
