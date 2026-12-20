"""Turn the results of one evaluate.py run into a figure and a compact table."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def report(root):
    meta = json.loads((root/"run.json").read_text())
    rows = pd.read_csv(root/"scores.csv")
    gains = pd.read_csv(root/"contrasts.csv")
    scores = rows.groupby(["target","system"])[["median_r","r2_clock","rmse"]].mean()
    scores.to_csv(root/"mean_scores.csv")
    brain, height = scores.loc["neural"], scores.loc["y"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
    for ax, series, label in [(axes[0], brain.r2_clock, "Neural prediction · R² vs. time"),
                              (axes[1], height.rmse*100, "Height RMSE · % of court")]:
        ax.barh(series.index, series, color=["#2c6575" if "jepa" in x else "#647795" for x in series.index])
        ax.axvline(0, color="#243943", lw=.7)
        ax.set_title(label)
    for i, r in gains.iterrows():
        axes[2].hlines(i, r.low, r.high, color="#247467", lw=2)
        axes[2].scatter(r.delta_r2, i, c="#204659")
    axes[2].set_yticks(np.arange(len(gains)), gains.system+" − "+gains.reference)
    axes[2].set_title("Paired ΔR² · 95% interval")
    axes[2].axvline(0, color="#243943", lw=.7)
    axes[2].set_ylim(-.5, len(gains)-.5)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x", alpha=.18)
    title = "Model evaluation" if meta["features"] else "Data checks only"
    fig.suptitle(f"{title}  /  {Path(meta['source']).stem}  /  {meta['n']} trajectories, {meta['units']} units")
    fig.savefig(root/"summary.png", dpi=160)
    plt.close(fig)
    print(scores.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    report(parser.parse_args().run)
