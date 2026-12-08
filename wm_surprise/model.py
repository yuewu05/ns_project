from __future__ import annotations

import numpy as np
import torch
from torch import nn
from transformers import ViTConfig, ViTModel

from .common import ROOT, file_hash, load_module, read_json
from .runtime import resolve_device


class FrozenLeWM:
    def __init__(self, checkpoint_dir=None, action_stats=None, device="cpu"):
        self.device = resolve_device(device)
        checkpoint_dir = checkpoint_dir or ROOT / "assets" / "lewm-tworooms"
        from pathlib import Path
        checkpoint_dir = Path(checkpoint_dir)
        cfg = read_json(checkpoint_dir / "config.json")
        upstream = ROOT / "vendor" / "leworldmodel"
        jepa = load_module("_official_lewm_jepa", upstream / "jepa.py")
        module = load_module("_official_lewm_module", upstream / "module.py")
        enc = cfg["encoder"]
        if enc["size"] != "tiny":
            raise ValueError("Only the official TwoRoom ViT-tiny checkpoint is supported")
        vit_cfg = ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3,
                            intermediate_size=768, patch_size=enc["patch_size"], image_size=enc["image_size"])
        encoder = ViTModel(vit_cfg, add_pooling_layer=False, use_mask_token=False)
        clean = lambda value: {k: v for k, v in value.items() if not k.startswith("_")}
        make_mlp = lambda key: module.MLP(**{k: v for k, v in clean(cfg[key]).items() if k != "norm_fn"}, norm_fn=nn.BatchNorm1d)
        self.model = jepa.JEPA(encoder=encoder, predictor=module.ARPredictor(**clean(cfg["predictor"])),
                               action_encoder=module.Embedder(**clean(cfg["action_encoder"])),
                               projector=make_mlp("projector"), pred_proj=make_mlp("pred_proj"))
        # The Hub mirror is a state_dict. Never deserialize an object checkpoint.
        self.model.load_state_dict(torch.load(checkpoint_dir / "weights.pt", map_location="cpu", weights_only=True), strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        stats_path = Path(action_stats or ROOT / "assets" / "action_stats.json")
        if not stats_path.exists():
            raise FileNotFoundError("Exact action statistics missing. Run scripts/prepare_action_stats.py with the official training archive/HDF5.")
        stats = read_json(stats_path)
        if stats.get("source_kind") != "official_pretraining_dataset":
            raise ValueError("Action normalization must use official pretraining data, not experimental test data")
        self.mean = np.asarray(stats["mean"], dtype=np.float32)
        self.std = np.asarray(stats["std"], dtype=np.float32)
        if self.mean.shape != (2,) or self.std.shape != (2,) or not np.all(self.std > 0) or not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.std)):
            raise ValueError("Expected finite 2D source action mean/std with positive std")
        self.metadata = {"checkpoint_sha256": file_hash(checkpoint_dir / "weights.pt"),
                         "config_sha256": file_hash(checkpoint_dir / "config.json"),
                         "action_stats_sha256": file_hash(stats_path),
                         "frozen": True, "latent_layer": "projector output (192D)", "error": "actual - predicted",
                         "history": 3, "frame_skip": 5, "action_stats": stats}
        self.metadata["implementation_sha256"] = {
            "jepa.py": file_hash(upstream / "jepa.py"), "module.py": file_hash(upstream / "module.py"),
            "two_room_env.py": file_hash(ROOT / "vendor/stable-worldmodel/stable_worldmodel/envs/two_room/env.py"),
        }

    def normalize_actions(self, actions):
        shape = actions.shape
        return ((actions.reshape(*shape[:-1], 5, 2) - self.mean) / self.std).reshape(shape).astype(np.float32)

    @torch.inference_mode()
    def extract(self, pixels, actions, event_frame, encode_batch_size=8):
        """pixels: V,T,H,W,C (all versions of one base trajectory); actions: T-1,10, block k leaves observation k."""
        n, t = pixels.shape[:2]
        pixels = np.ascontiguousarray(pixels)
        flat = torch.from_numpy(pixels).permute(0, 1, 4, 2, 3).reshape(n * t, 3, 224, 224)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        embeddings = []
        for start in range(0, len(flat), encode_batch_size):
            images = (flat[start:start + encode_batch_size].to(self.device, dtype=torch.float32) / 255.0 - mean) / std
            embeddings.append(self.model.encode({"pixels": images[:, None]})["emb"][:, 0])
        actual = torch.cat(embeddings).reshape(n, t, -1)
        act = torch.from_numpy(self.normalize_actions(actions)).to(self.device)[None].expand(n, -1, -1)
        act = self.model.action_encoder(act)
        predicted = []
        # Teacher-forced independent one-block predictions; no target frame in its own context.
        for target in range(3, t):
            predicted.append(self.model.predict(actual[:, target - 3:target], act[:, target - 3:target])[:, -1])
        predicted = torch.stack(predicted, dim=1)
        error = actual[:, 3:] - predicted
        event_error = error[:, event_frame - 3]
        a = pixels[:, event_frame].astype(np.float32) / 255
        b = pixels[:, event_frame - 1].astype(np.float32) / 255
        return {"actual": actual.cpu().numpy(), "predicted": predicted.cpu().numpy(),
                "error_timecourse": error.cpu().numpy(), "error": event_error.cpu().numpy(),
                "raw_mse_timecourse": error.square().mean(-1).cpu().numpy(),
                "raw_mse": event_error.square().mean(-1).cpu().numpy(),
                "pixel_difference": np.mean((a - b)**2, axis=(1, 2, 3))}
