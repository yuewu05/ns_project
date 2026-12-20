"""Frozen feature extraction. Only the visible coordinates enter the rendering path."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from prepare import render, TIME

REV = "204698b45b3712590f06245fbfba32d3be539812"
sys.path.insert(0, str(Path("vendor/extra").resolve()))


def fingerprint(visible):
    return hashlib.sha256(np.ascontiguousarray(visible).tobytes()).hexdigest()


def load_weights(path):
    # Only tensor dictionaries from official PyTorch ZIP checkpoints.
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def load_jepa(path):
    root = Path("vendor") / ("vjepa2-" + REV)
    if not (root / "src/hub/backbones.py").exists():
        raise FileNotFoundError("Run python fetch_models.py jepa")
    sys.path.insert(0, str(root.resolve()))
    from src.hub.backbones import vjepa2_vit_large, _clean_backbone_key
    enc, pred = vjepa2_vit_large(pretrained=False, num_frames=20)
    if path:
        state = load_weights(path)
        for module, key in ((enc, "target_encoder"), (pred, "predictor")):
            weights = _clean_backbone_key(state[key])
            # RoPE does not use the checkpoint's legacy fixed position table.
            for name in ("pos_embed", "predictor_pos_embed"):
                if name not in module.state_dict():
                    weights.pop(name, None)
            module.load_state_dict(weights, strict=True)
    return Jepa(enc, pred)


def pool(x):
    if x.ndim != 3 or x.shape[1] != 1280:
        raise ValueError(f"Expected five 16x16 token grids, got {x.shape}")
    return x.reshape(len(x), 5, 4, 4, 4, 4, -1).mean((3, 5)).flatten(2)


class Jepa(nn.Module):
    def __init__(self, encoder, predictor):
        super().__init__()
        self.encoder, self.predictor = encoder, predictor

    def forward(self, frames, noise=False):
        hidden = torch.randn_like(frames) if noise else torch.zeros_like(frames)
        video = torch.cat([frames, hidden], dim=1).transpose(1, 2)
        idx = torch.arange(2560, device=frames.device).expand(len(frames), -1)
        ctx, target = idx.chunk(2, dim=1)
        features = self.encoder(video, masks=ctx)
        predicted = self.predictor(features, ctx, target, mask_index=1)
        return pool(features), pool(predicted)


class R3M(nn.Module):
    """Reconstruct the ResNet-50 + sliding LSTM used by anayebi/mental-sim."""
    def __init__(self, path):
        super().__init__()
        from torchvision.models import resnet50
        self.convnet = resnet50(weights=None)
        self.convnet.fc = nn.Identity()
        self.lstm = nn.LSTM(2048, 1024)
        self.regressor = nn.Linear(1024, 2048)
        if path:
            weights = load_weights(path)["state_dict"]
            def part(module, prefix):
                module.load_state_dict({k[len(prefix):]: v for k, v in weights.items()
                                        if k.startswith(prefix)}, strict=True)
            part(self.convnet, "module.encoder.r3m.module.convnet.")
            part(self.lstm, "module.dynamics.lstm.")
            part(self.regressor, "module.dynamics.regressor.")

    def forward(self, frames):
        b = len(frames)
        enc = self.convnet(frames.flatten(0, 1)[:, :, 16:240, 16:240]).view(b, 10, -1)
        history = enc.transpose(0, 1)
        future = []
        for _ in range(10):
            _, (h, _) = self.lstm(history)
            future.append(self.regressor(h[-1]))
            history = torch.cat([history[1:], future[-1].unsqueeze(0)])
        def bins(x):
            return x.reshape(b, 5, 2, -1).mean(2)
        return bins(enc), bins(torch.stack(future, 1))


def preprocess(visible, device):
    f = torch.from_numpy(np.stack([render(x) for x in visible])).to(device).float() / 255
    f = (f - f.new_tensor([.485, .456, .406])) / f.new_tensor([.229, .224, .225])
    return f.permute(0, 1, 4, 2, 3).contiguous()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["jepa", "r3m"])
    parser.add_argument("--data", type=Path, default=Path("cache/mahler.npz"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Random weights; never export scientific features")
    args = parser.parse_args()
    if args.batch < 1 or (args.limit is not None and args.limit < 2):
        parser.error("Require batch >=1 and at least two trajectories")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(17)
    data = np.load(args.data)
    n = 2 if args.smoke else args.limit
    visible = data["visible"][:n]
    path = args.weights or Path("weights") / (args.model + ".pt")
    if not args.smoke and not path.is_file():
        parser.error(f"Missing checkpoint {path}. Run fetch_models.py {args.model}")
    cuda = args.device == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    factory = load_jepa if args.model == "jepa" else R3M
    model = factory(None if args.smoke else path).eval().to(args.device)
    bf16 = cuda and torch.cuda.is_bf16_supported()
    print("model", args.model, "parameters", sum(x.numel() for x in model.parameters()), flush=True)
    enc, pred = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext():
        if args.model == "jepa":
            sample = preprocess(visible[:1], args.device)
            a, b = model(sample), model(sample, noise=True)
            for u, v in zip(a, b):
                torch.testing.assert_close(u, v, atol=1e-5, rtol=1e-5)
            print("Hidden pixels substitution passed", flush=True)
        start = time.perf_counter()
        for i in range(0, len(visible), args.batch):
            x, p = model(preprocess(visible[i:i+args.batch], args.device))
            enc.append(x.float().cpu().numpy())
            pred.append(p.float().cpu().numpy())
        seconds = time.perf_counter() - start
    e, p = np.concatenate(enc), np.concatenate(pred)
    for arr in (e, p):
        if not np.isfinite(arr).all() or np.allclose(arr[0], arr[1]):
            raise ValueError("Nonfinite or collapsed features")
    info = dict(model=args.model, device=torch.cuda.get_device_name() if cuda else "cpu",
                dtype="bf16" if bf16 else "fp32", torch=str(torch.__version__),
                n=len(e), inference_seconds=seconds, estimate_79_s=79*seconds/len(e),
                peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30 if cuda else None,
                peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30 if cuda else None,
                smoke=args.smoke, shape=list(e.shape), checkpoint=str(path), revision=REV if args.model=="jepa" else None)
    print(json.dumps(info, indent=2))
    if not args.smoke:
        out = args.out or Path("cache") / (args.model + ("_pilot" if args.limit else "") + ".npz")
        out.parent.mkdir(exist_ok=True, parents=True)
        np.savez(out, ids=data["ids"][:len(e)], time=TIME, encoder=e, prediction=p,
                 visible_hash=fingerprint(visible), model=args.model, info=json.dumps(info))
        out.with_suffix(".json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
