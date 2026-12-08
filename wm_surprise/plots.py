from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from .common import COLORS, read_json
from .detection import weibull

plt.rcParams.update({"font.size": 9, "figure.dpi": 130, "savefig.dpi": 200})
READOUT_STYLE = {"total": ("#c0392b", "error total score"), "population": ("#2471a3", "population readout"),
                 "pixel": ("#7f8c8d", "pixel difference"), "best_unit": ("#16a085", "best single unit")}


def save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(Path(path).with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def magnitude_colors(n):
    return plt.cm.viridis(np.linspace(0, 0.9, n))


def condition_figure(dataset, output):
    """Figure 1: the frame before the event and the event frame of every version of one base trajectory."""
    dataset = Path(dataset)
    manifest = read_json(dataset / "manifest.json")
    event = manifest["protocol"]["event_frame"]
    with np.load(dataset / manifest["records"][0]["file"], allow_pickle=False) as clip:
        pixels, magnitude, color = clip["pixels"], clip["magnitude"], clip["color"]
    levels = np.unique(magnitude)
    fig, axes = plt.subplots(2, len(levels) + 1, figsize=(2.1 * (len(levels) + 1), 4.6))
    for c in range(2):
        first = np.flatnonzero((color == c) & (magnitude == 0))[0]
        axes[c, 0].imshow(pixels[first, event - 1])
        axes[c, 0].set_title(f"{COLORS[c]}\nframe {event - 1}")
        for j, m in enumerate(levels, start=1):
            v = np.flatnonzero((color == c) & (magnitude == m))[0]
            axes[c, j].imshow(pixels[v, event])
            axes[c, j].set_title(f"m = {m:g} px\nframe {event}")
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    save(fig, output)


def pilot_figure(table, protocol, output):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    mags = protocol.magnitudes[1:]
    for name, per_color in table.items():
        for color, ls in zip(COLORS, ("-", "--")):
            ax.plot(mags, [per_color[color][f"m={m:g}"] for m in mags], ls, marker="o",
                    color=READOUT_STYLE[name][0], label=f"{READOUT_STYLE[name][1]} ({color})")
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.set(xlabel="Jump magnitude (px)", ylabel="AUC vs normal", ylim=(0.4, 1.02), title="Pilot only (descriptive)")
    ax.legend(fontsize=7)
    save(fig, Path(output) / "pilot_auc.png")


def _estimate(results, key):
    row = results.get(key)
    return (np.nan, (np.nan, np.nan)) if row is None else (row["value"], tuple(np.nan if v is None else v for v in row["ci95"]))


def analysis_figures(output, protocol, readouts, results, thresholds, timecourse, unit_timecourse, examples,
                     tuning, selectivity, unit_information, unit_fisher):
    output = Path(output)
    mags = np.array(protocol.magnitudes)
    shades = magnitude_colors(len(mags))
    frames = np.arange(protocol.history, protocol.frames)

    # Figure 2: response time courses (trajectory x time heat maps and mean +/- SEM).
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.4]})
    vmax = np.nanpercentile(timecourse, 99)
    for ax, (k, title) in zip(axes[:2], [(0, "normal"), (len(mags) - 1, f"m = {mags[-1]:g} px")]):
        image = ax.imshow(timecourse[:, 0, k], aspect="auto", cmap="magma", vmin=0, vmax=vmax,
                          extent=[frames[0] - 0.5, frames[-1] + 0.5, len(timecourse), 0])
        ax.axvline(protocol.event_frame, color="w", ls="--", lw=0.8)
        ax.set(title=f"Total score, {title} (original color)", xlabel="Observation frame", ylabel="Test trajectory")
    fig.colorbar(image, ax=axes[1], fraction=0.05)
    for c, ls in zip(range(2), ("-", "--")):
        for k, m in enumerate(mags):
            values = timecourse[:, c, k]
            mean, sem = values.mean(0), values.std(0, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0 * values[0]
            axes[2].plot(frames, mean, ls, color=shades[k], label=f"{COLORS[c]}, m={m:g}" if c == 0 or k == 0 else None)
            axes[2].fill_between(frames, mean - sem, mean + sem, color=shades[k], alpha=0.12)
    axes[2].axvline(protocol.event_frame, color="gray", ls="--", lw=0.8)
    axes[2].set(title="Total score, test mean ± SEM (dashed: recolored)", xlabel="Observation frame", ylabel="mean(e²)")
    axes[2].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    save(fig, output / "response_timecourse.png")

    # Figure 3: tuning curves of example units and the anomaly/color selectivity map.
    n_examples = len(examples)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for j, unit in enumerate(examples):
        axes[0].plot(mags, tuning[:, unit], marker="o", color=plt.cm.tab10(j % 10), label=f"unit {unit}")
        mean = unit_timecourse[:, 0, -1, :, j].mean(0) - unit_timecourse[:, 0, 0, :, j].mean(0)
        axes[1].plot(frames, mean, color=plt.cm.tab10(j % 10))
    axes[0].set(title="Tuning to jump magnitude (test, paired difference)", xlabel="Jump magnitude (px)", ylabel="Δz")
    axes[0].legend(fontsize=6, ncol=2)
    axes[1].axvline(protocol.event_frame, color="gray", ls="--", lw=0.8)
    axes[1].set(title=f"Example units: m={mags[-1]:g} minus normal", xlabel="Observation frame", ylabel="Δz")
    palette = {"anomaly_selective": "#c0392b", "color_selective": "#2471a3", "mixed": "#8e44ad",
               "unresponsive": "#bdc3c7", "inactive": "#ecf0f1"}
    for category, color in palette.items():
        mask = selectivity["category"] == category
        if mask.any():
            axes[2].scatter(selectivity["dprime_color"][mask], selectivity["dprime_anomaly"][mask], s=12, color=color,
                            label=f"{category} ({mask.sum()})")
    axes[2].axhline(0, color="k", lw=0.5)
    axes[2].axvline(0, color="k", lw=0.5)
    axes[2].set(title=f"Unit selectivity (FDR q < {protocol.fdr_q})", xlabel="d′ color", ylabel=f"d′ anomaly (m={mags[-1]:g})")
    axes[2].legend(fontsize=6)
    fig.suptitle(f"{n_examples} example units selected on the training set; shown on test", fontsize=9)
    fig.tight_layout()
    save(fig, output / "tuning_selectivity.png")

    # Figure 4: entropy and mutual information.
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for name in readouts:
        colour, label = READOUT_STYLE[name]
        for c, ls in zip(range(2), ("-", "--")):
            for ax, kind in zip(axes[:2], ("binary_I", "binned_I")):
                values = [_estimate(results, f"information/{kind}/{name}/{COLORS[c]}/m={m:g}") for m in mags[1:]]
                y = np.array([v for v, _ in values])
                lo, hi = np.array([ci[0] for _, ci in values]), np.array([ci[1] for _, ci in values])
                ax.plot(mags[1:], y, ls, marker="o", color=colour, label=label if c == 0 else None)
                ax.fill_between(mags[1:], lo, hi, color=colour, alpha=0.08)
    axes[0].set(title="I(S;R), binary detector output", xlabel="Jump magnitude (px)", ylabel="bits")
    axes[1].set(title="I(S;R), 8 equal-frequency bins, shuffle-corrected", xlabel="Jump magnitude (px)", ylabel="bits")
    axes[0].legend(fontsize=7)
    names = list(readouts)
    color_info = [_estimate(results, f"information/color_binned_I/{n}") for n in names]
    axes[2].bar(range(len(names)), [v for v, _ in color_info], color=[READOUT_STYLE[n][0] for n in names], alpha=0.8)
    axes[2].vlines(range(len(names)), [ci[0] for _, ci in color_info], [ci[1] for _, ci in color_info], color="k")
    axes[2].set_xticks(range(len(names)), names, rotation=15)
    axes[2].set(title="Color information I(C;R) on normal clips", ylabel="bits")
    fig.tight_layout()
    save(fig, output / "information.png")

    fig, ax = plt.subplots(figsize=(5, 3.4))
    finite = unit_information[np.isfinite(unit_information)]
    if finite.size:
        ax.hist(unit_information[-1][np.isfinite(unit_information[-1])], bins=30, color="#7f8c8d")
        for name in ("total", "population"):
            value, _ = _estimate(results, f"information/binned_I/{name}/original/m={mags[-1]:g}")
            if np.isfinite(value):
                ax.axvline(value, color=READOUT_STYLE[name][0], label=READOUT_STYLE[name][1])
    ax.set(title=f"Unit information at m={mags[-1]:g} (test)", xlabel="bits", ylabel="units")
    ax.legend(fontsize=7)
    save(fig, output / "unit_information.png")

    # Figure 5: Fisher information along jump magnitude.
    mid = (mags[:-1] + mags[1:]) / 2
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    styles = {"population": ("#2471a3", "population J"), "independent": ("#5dade2", "independent J"),
              "total": ("#c0392b", "total score J_S"), "pixel": ("#7f8c8d", "pixel J_P")}
    for c, ax in enumerate(axes[:2]):
        for name, (colour, label) in styles.items():
            values = [_estimate(results, f"fisher/{name}/{COLORS[c]}/{a:g}-{b:g}") for a, b in zip(mags[:-1], mags[1:])]
            y = np.array([v for v, _ in values], dtype=float)
            ax.plot(mid, y, marker="o", color=colour, label=label)
            ax.fill_between(mid, [ci[0] for _, ci in values], [ci[1] for _, ci in values], color=colour, alpha=0.08)
        ax.set(title=f"Linear Fisher information ({COLORS[c]})", xlabel="Magnitude interval midpoint (px)", ylabel="J (px⁻²)")
        ax.set_yscale("symlog", linthresh=1e-4)
        ax.legend(fontsize=7)
    for c, ls in zip(range(2), ("-", "--")):
        values = [_estimate(results, f"fisher/efficiency/{COLORS[c]}/{a:g}-{b:g}") for a, b in zip(mags[:-1], mags[1:])]
        axes[2].plot(mid, [v for v, _ in values], ls, marker="o", color="#c0392b", label=COLORS[c])
    axes[2].axhline(1, color="k", lw=0.5, ls=":")
    axes[2].set(title="Readout efficiency η = J_S / J_population", xlabel="Magnitude interval midpoint (px)", ylabel="η")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    save(fig, output / "fisher_information.png")

    fig, ax = plt.subplots(figsize=(5, 3.4))
    for j, unit in enumerate(examples):
        ax.plot(mid, unit_fisher[0, :, unit], marker="o", color=plt.cm.tab10(j % 10), label=f"unit {unit}")
    ax.set(title="Example-unit Fisher information (original)", xlabel="Magnitude interval midpoint (px)", ylabel="J_i")
    ax.legend(fontsize=6, ncol=2)
    save(fig, output / "unit_fisher_information.png")

    # Figure 6: ROC curves, neurometric functions and operating points under color change.
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for name, r in readouts.items():
        colour, label = READOUT_STYLE[name]
        k = 1
        y = np.r_[np.zeros(len(r)), np.ones(len(r))]
        fpr, tpr, _ = roc_curve(y, np.r_[r[:, 0, 0], r[:, 0, k]])
        axes[0].plot(fpr, tpr, color=colour, label=f"{label}, m={mags[k]:g}")
        for c, ls in zip(range(2), ("-", "--")):
            values = [_estimate(results, f"detection/auc/{name}/{COLORS[c]}/m={m:g}")[0] for m in mags[1:]]
            axes[1].plot(mags[1:], values, "o", color=colour, mfc="white" if c else colour)
            alpha, _ = _estimate(results, f"neurometric/alpha/{name}/{COLORS[c]}")
            beta, _ = _estimate(results, f"neurometric/beta/{name}/{COLORS[c]}")
            if np.isfinite(alpha) and np.isfinite(beta):
                grid = np.linspace(0, mags[-1], 200)
                axes[1].plot(grid, weibull(grid, alpha, beta), ls, color=colour,
                             label=f"{label} α={alpha:.1f}" if c == 0 else None)
    axes[0].plot([0, 1], [0, 1], "k:", lw=0.7)
    axes[0].set(title="ROC (original color, smallest jump)", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend(fontsize=6)
    axes[1].axhline(0.5, color="k", lw=0.5, ls=":")
    axes[1].set(title="Neurometric functions (open/dashed: recolored)", xlabel="Jump magnitude (px)", ylabel="AUC",
                ylim=(0.4, 1.02))
    axes[1].legend(fontsize=6)
    names = list(readouts)
    width = 0.8 / (len(names))
    for j, name in enumerate(names):
        colour = READOUT_STYLE[name][0]
        x = np.arange(len(mags) - 1) + (j - len(names) / 2 + 0.5) * width
        for c, alpha in zip(range(2), (0.85, 0.4)):
            values = [_estimate(results, f"detection/tpr/{name}/{COLORS[c]}/m={m:g}")[0] for m in mags[1:]]
            axes[2].bar(x, values, width=width, color=colour, alpha=alpha, label=f"{name} ({COLORS[c]})")
    axes[2].set_xticks(np.arange(len(mags) - 1), [f"{m:g}" for m in mags[1:]])
    fpr_text = ", ".join(f"{n}: {_estimate(results, f'detection/fpr/{n}/recolored')[0]:.2f}" for n in names)
    axes[2].set(title="Hit rate at the 10% FPR threshold", xlabel="Jump magnitude (px)", ylabel="TPR", ylim=(0, 1.05))
    axes[2].text(0.01, 0.98, f"recolored-normal FPR — {fpr_text}", transform=axes[2].transAxes, fontsize=6, va="top")
    axes[2].legend(fontsize=5, ncol=2, loc="lower right")
    fig.tight_layout()
    save(fig, output / "detection.png")
