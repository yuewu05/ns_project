from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from .common import CONDITIONS, read_json

plt.rcParams.update({"font.size": 10, "figure.dpi": 130, "savefig.dpi": 200})
COLORS = {"A": "#2471a3", "B": "#c0392b", "C": "#16a085", "D": "#d68910"}


def save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(Path(path).with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def condition_figure(dataset, output):
    dataset = Path(dataset)
    manifest = read_json(dataset / "manifest.json")
    event = manifest["protocol"]["event_frame"]
    with np.load(dataset / manifest["records"][0]["file"], allow_pickle=False) as clip:
        pixels = clip["pixels"]
    fig, axes = plt.subplots(4, 3, figsize=(8, 10))
    descriptions = ["Normal / original", "Jump / original", "Normal / recolored", "Jump / recolored"]
    for i, (c, description) in enumerate(zip(CONDITIONS, descriptions)):
        for j, time in enumerate([event - 1, event, min(event + 1, pixels.shape[1] - 1)]):
            axes[i, j].imshow(pixels[i, time])
            axes[i, j].set_title(f"{c}: {description}\nframe {time}")
            axes[i, j].axis("off")
    fig.tight_layout()
    save(fig, output)


def pilot_figures(data, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, metric in zip(axes, ["raw_mse", "pixel_difference"]):
        ax.boxplot([data[metric][data["condition"] == c] for c in CONDITIONS], tick_labels=CONDITIONS)
        ax.set_ylabel(metric)
        ax.set_title("Pilot only")
    fig.tight_layout()
    save(fig, Path(output) / "pilot_distributions.png")


def analysis_figures(data, scores, results, units, protocol, output):
    test = data["split"] == "test"
    n_rows = (len(units) + 3) // 4
    fig, axes = plt.subplots(n_rows, 4, figsize=(13, 3 * n_rows), squeeze=False)
    for ax, unit in zip(axes.ravel(), units):
        for c in CONDITIONS:
            values = data["actual"][test & (data["condition"] == c), :, unit]
            mean = values.mean(0)
            sem = values.std(0) / np.sqrt(len(values))
            ax.plot(mean, color=COLORS[c], label=c)
            ax.fill_between(np.arange(len(mean)), mean - sem, mean + sem, color=COLORS[c], alpha=0.12)
        ax.axvline(protocol.event_frame, color="gray", ls="--", lw=0.8)
        ax.set_title(f"Latent unit {unit}")
        ax.set_xlabel("Observation frame")
    for ax in axes.ravel()[len(units):]:
        ax.set_visible(False)
    axes[0, 0].legend(ncol=4)
    fig.suptitle("Projected latent activity: test means +/- SEM; units selected on training set")
    fig.tight_layout()
    save(fig, output / "unit_responses.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (name, score) in zip(axes, scores.items()):
        ax.boxplot([score[test & (data["condition"] == c)] for c in CONDITIONS], tick_labels=CONDITIONS)
        ax.set_title(name)
        ax.set_ylabel("Event score")
    fig.tight_layout()
    save(fig, output / "score_distributions.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (group, mask) in zip(axes, [("overall", test), ("original", test & (data["color"] == 0)), ("recolored", test & (data["color"] == 1))]):
        for name, score in scores.items():
            fpr, tpr, _ = roc_curve(data["label"][mask], score[mask])
            auc = results[name]["groups"][group]["auc"]
            ax.plot(fpr, tpr, label=f"{name} ({auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.7)
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title=group)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, output / "roc_curves.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    methods = list(scores)
    for ax, metric in zip(axes, ["tpr", "fpr"]):
        for offset, group in enumerate(["original", "recolored"]):
            vals = [results[name]["groups"][group][metric] for name in methods]
            ci = np.array([results[name]["groups"][group][f"{metric}_ci95"] for name in methods])
            # Percentile intervals need not bracket the observed point estimate.
            x = np.arange(len(methods)) + (offset - 0.5) * 0.35
            ax.bar(x, vals, width=0.32, label=group, alpha=0.8)
            ax.vlines(x, ci[:, 0], ci[:, 1], color="black", lw=1)
        ax.set_xticks(np.arange(len(methods)), methods, rotation=15)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(metric.upper())
        ax.legend()
        if metric == "fpr":
            ax.axhline(protocol.target_fpr, color="gray", ls="--", label="Calibration target")
    fig.suptitle("Test operating points; thresholds fixed using normal validation clips")
    fig.tight_layout()
    save(fig, output / "color_detection_rates.png")
