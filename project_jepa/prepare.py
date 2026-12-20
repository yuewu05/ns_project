"""Create one analysis file per animal from the official 50-ms Mental-Pong records."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BINS = np.arange(-10, 10)
TIME = np.arange(50, 501, 100)


def pack(d):
    # 'occ' denotes the occluded trial type and includes BOTH epochs.
    b = d["behavioral_responses"]["occ"]
    ids = d["meta"]["meta_index"].to_numpy(dtype=int)
    t = np.asarray(b["t_from_occ"])
    if len(ids) != len(set(ids)) or not np.all((t == 0).sum(1) == 1):
        raise ValueError("Nonunique conditions or occlusion boundaries")
    start = (t == 0).argmax(1)
    rows, cols = np.arange(len(ids))[:, None], start[:, None] + BINS
    if cols.min() < 0 or cols.max() >= t.shape[1] or not np.all(t[rows, cols] == BINS):
        raise ValueError("Non-contiguous or incomplete 50-ms window")
    if (b["t_from_start"][rows, cols] < 0).any() or (b["t_from_end"][rows, cols] >= 0).any():
        raise ValueError("Window extends outside motion epoch")
    xy = np.stack([b["ball_pos_"+k+"_TRUE"][rows, cols] for k in ("x", "y")], axis=-1)
    if not np.isfinite(xy).all() or (np.diff(xy[:, :, 0]) <= 0).any():
        raise ValueError("Check coordinates / order")
    # Cross-check row identity against start positions in the condition table.
    first = np.argmax(b["t_from_start"] == 0, axis=1)
    observed = np.stack([b["ball_pos_"+k+"_TRUE"][rows[:, 0], first] for k in ("x","y")], -1)
    expected = d["meta"][["x0_mworks","y0_mworks"]].to_numpy()
    if not np.allclose(observed, expected, atol=0.85):
        raise ValueError("Position mismatch with meta_index")
    neural = d["neural_responses"]["occ"].transpose(1, 2, 0)
    y = neural[rows, cols[:, 10:]].reshape(len(ids), 5, 2, -1).mean(2)
    order = np.argsort(ids)
    return dict(ids=ids[order], time=TIME, zero=start[order], visible=xy[order, :10].astype("f"),
                future=xy[order, 10:].astype("f"), neural=y[order].astype("f"))


def render(visible):
    """Reconstructed 20 degree board. Fixed border, right-side occluder, no moving paddle."""
    if visible.shape != (10, 2):
        raise ValueError("Only ten visible positions are accepted")
    frames = []
    for x, y in visible:
        im = Image.new("RGB", (256, 256), "#191919")
        draw = ImageDraw.Draw(im)
        draw.rectangle((16, 16, 239, 239), fill="black", outline="#aaaaaa")
        draw.rectangle((184, 17, 238, 238), fill="#333333")
        u, v = 128 + 11.2*x, 128 - 11.2*y
        draw.ellipse((u-3, v-3, u+3, v+3), fill="white")
        frames.append(np.asarray(im))
    return np.stack(frames)


def main():
    import pandas as pd
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--animals", nargs="+", default=["mahler", "perle"])
    args = parser.parse_args()
    root = Path("cache")
    root.mkdir(exist_ok=True)
    for name in args.animals:
        # Only use the official archive; pickle is a trusted-input format.
        data = pack(pd.read_pickle(Path("data/raw") / f"{name}_hand_dmfc_dataset_50ms.pkl"))
        np.savez(root / f"{name}.npz", **data)
        diagnostics = dict(animal=name, shape=list(data["neural"].shape),
                           missing=int(np.isnan(data["neural"]).sum()),
                           ids=data["ids"].tolist(), zero_bin=data["zero"].tolist())
        (root / f"{name}.json").write_text(json.dumps(diagnostics, indent=2))
        strip = np.concatenate([np.hstack(render(x)[::3]) for x in data["visible"][:2]])
        Image.fromarray(strip).save(root / f"{name}_visible.png")
        print(name, diagnostics["shape"], "missing", diagnostics["missing"])


if __name__ == "__main__":
    main()
