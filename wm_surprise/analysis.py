from __future__ import annotations

import csv
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import CONDITIONS, Protocol, write_json
from .features import load_features


def validate_groups(data):
    for tid in np.unique(data["trajectory_id"]):
        idx = data["trajectory_id"] == tid
        if idx.sum() != 4 or set(data["condition"][idx]) != set(CONDITIONS):
            raise ValueError(f"Trajectory {tid} must have exactly one A/B/C/D quartet")
        if len(np.unique(data["split"][idx])) != 1:
            raise ValueError(f"Trajectory leakage across splits: {tid}")
        for c, y, color in zip(data["condition"][idx], data["label"][idx], data["color"][idx]):
            if int(y) != int(c in ("B", "D")) or int(color) != int(c in ("C", "D")):
                raise ValueError("Invalid condition/label mapping")


def threshold_for_fpr(normal_validation_scores, target_fpr):
    """Empirical calibration with strict >; ties cannot inflate validation FPR."""
    scores = np.sort(np.asarray(normal_validation_scores, dtype=float))
    if len(scores) == 0 or not np.all(np.isfinite(scores)):
        raise ValueError("Need finite normal validation scores")
    return float(scores[max(0, int(np.ceil((1 - target_fpr) * len(scores))) - 1)])


def grouped_bootstrap_indices(groups, n_bootstrap, seed):
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rows = [np.flatnonzero(groups == tid) for tid in unique]
    rng = np.random.default_rng(seed)
    for _ in range(n_bootstrap):
        yield np.concatenate([rows[k] for k in rng.integers(0, len(rows), size=len(rows))])


def readout_metrics(labels, scores, threshold):
    labels = np.asarray(labels)
    positive = np.asarray(scores) > threshold
    return {"auc": float(roc_auc_score(labels, scores)),
            "tpr": float(positive[labels == 1].mean()), "fpr": float(positive[labels == 0].mean()),
            "n_normal": int((labels == 0).sum()), "n_anomalous": int((labels == 1).sum())}


def fit_decoder(data, protocol):
    train = data["split"] == "train"
    validation = data["split"] == "validation"
    if not train.any() or not validation.any():
        raise ValueError("Need nonempty training/validation splits")
    x, y = data["error"], data["label"]
    candidates = []
    best_auc, best_model, best = -np.inf, None, None
    for pca, c in product(protocol.pca_components, protocol.logistic_c):
        if pca is not None and pca > min(train.sum(), x.shape[1]):
            continue
        steps = [("scale", StandardScaler())]
        if pca is not None:
            steps.append(("pca", PCA(n_components=pca, svd_solver="full")))
        steps.append(("logistic", LogisticRegression(C=c, penalty="l2", max_iter=5000,
                                                       solver="lbfgs", random_state=protocol.seed)))
        model = Pipeline(steps).fit(x[train], y[train])
        auc = float(roc_auc_score(y[validation], model.decision_function(x[validation])))
        candidate = {"C": float(c), "pca_components": pca, "validation_auc": auc}
        candidates.append(candidate)
        if auc > best_auc:
            best_auc, best_model, best = auc, model, candidate
    if best_model is None:
        raise ValueError("No feasible decoder candidate")
    # Keep the training-only fit. Validation remains independent for threshold calibration.
    return best_model, {"best": best, "candidates": candidates, "fit_split": "train", "selection_split": "validation"}


def evaluate(data, scores, thresholds, protocol):
    test = data["split"] == "test"
    labels = data["label"][test]
    colors = data["color"][test]
    groups = data["trajectory_id"][test]
    test_scores = {k: np.asarray(v)[test] for k, v in scores.items()}
    masks = {"overall": np.ones(len(labels), dtype=bool), "original": colors == 0, "recolored": colors == 1}
    result = {}
    for name, score in test_scores.items():
        result[name] = {"threshold": thresholds[name], "groups": {}}
        for group, mask in masks.items():
            result[name]["groups"][group] = readout_metrics(labels[mask], score[mask], thresholds[name])
    samples = {name: {group: {k: [] for k in ("auc", "tpr", "fpr", "auc_difference_vs_raw")}
                      for group in masks} for name in test_scores}
    # One resampling shared by all readouts and all conditions; quartets stay paired.
    for draw in grouped_bootstrap_indices(groups, protocol.bootstrap_samples, protocol.seed + 17):
        for group, mask in masks.items():
            selected = draw[mask[draw]]
            raw_auc = roc_auc_score(labels[selected], test_scores["raw_mse"][selected])
            for name, score in test_scores.items():
                metrics = readout_metrics(labels[selected], score[selected], thresholds[name])
                for metric in ("auc", "tpr", "fpr"):
                    samples[name][group][metric].append(metrics[metric])
                samples[name][group]["auc_difference_vs_raw"].append(metrics["auc"] - raw_auc)
    for name in test_scores:
        for group in masks:
            row = result[name]["groups"][group]
            row["auc_difference_vs_raw"] = row["auc"] - result["raw_mse"]["groups"][group]["auc"]
            for metric, values in samples[name][group].items():
                row[f"{metric}_ci95"] = np.quantile(values, [0.025, 0.975]).tolist()
    return result


def select_units(data, count):
    """Rank training-set projected latent units by paired event-response differences."""
    train = data["split"] == "train"
    # event index is supplied by caller through a dedicated temporary array.
    event = data["event_activity"]
    difference = event[train & (data["label"] == 1)].mean(0) - event[train & (data["label"] == 0)].mean(0)
    scale = event[train].std(0) + 1e-8
    effect = np.abs(difference) / scale
    return np.argsort(-effect, kind="stable")[:count]


def analyze(feature_path, output):
    output = Path(output)
    if (output / "metrics.json").exists():
        raise FileExistsError("Analysis exists; use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    data, metadata = load_features(feature_path)
    protocol = Protocol(**metadata["protocol"])
    validate_groups(data)
    if metadata["phase"] == "pilot":
        raise ValueError("Pilot data are for stimulus calibration. Use pilot-summary, not held-out evaluation.")
    model, selection = fit_decoder(data, protocol)
    scores = {"raw_mse": data["raw_mse"], "vector_logistic": model.decision_function(data["error"]),
              "pixel_difference": data["pixel_difference"]}
    calibration = (data["split"] == "validation") & (data["label"] == 0)
    thresholds = {name: threshold_for_fpr(score[calibration], protocol.target_fpr) for name, score in scores.items()}
    results = evaluate(data, scores, thresholds, protocol)
    data["event_activity"] = data["actual"][:, protocol.event_frame]
    units = select_units(data, min(protocol.example_units, data["error"].shape[1]))
    unit_info = {"indices": units.tolist(), "selected_on": "train", "layer": "projector output",
                 "criterion": "absolute normal/anomaly event mean difference divided by train SD"}
    write_json(output / "selected_units.json", unit_info)
    write_json(output / "decoder_selection.json", selection)
    joblib.dump(model, output / "decoder.joblib")
    metrics = {"phase": metadata["phase"], "interpretation": "integration check only" if metadata["phase"] == "smoke" else "held-out formal evaluation",
               "protocol": protocol.to_dict(), "features": metadata,
               "threshold_calibration": {"split": "normal validation (both colors pooled)", "target_fpr": protocol.target_fpr,
                    "decision_rule": "score > threshold", "validation_fpr": {k: float(np.mean(v[calibration] > thresholds[k])) for k, v in scores.items()}},
               "bootstrap": {"unit": "base trajectory; all four variants sampled together", "replicates": protocol.bootstrap_samples,
                             "interval": "percentile 95%; trained decoder and validation thresholds held fixed"}, "readouts": results}
    write_json(output / "metrics.json", metrics)
    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        keys = ["trajectory_id", "condition", "split", "label", "color"]
        writer.writerow(keys + list(scores))
        writer.writerows(zip(*(data[k] for k in keys), *scores.values()))
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "condition", "auc", "auc_ci_low", "auc_ci_high", "tpr", "fpr", "delta_auc_vs_raw", "delta_ci_low", "delta_ci_high"])
        for name, result in results.items():
            for condition, row in result["groups"].items():
                writer.writerow([name, condition, row["auc"], *row["auc_ci95"], row["tpr"], row["fpr"],
                                 row["auc_difference_vs_raw"], *row["auc_difference_vs_raw_ci95"]])
    from .plots import analysis_figures
    analysis_figures(data, scores, results, units, protocol, output)
    return metrics


def pilot_summary(feature_path, dataset, output):
    from .plots import condition_figure, pilot_figures
    data, metadata = load_features(feature_path)
    if metadata["phase"] != "pilot":
        raise ValueError("Expected pilot features")
    validate_groups(data)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = {"phase": "pilot", "purpose": "descriptive calibration only; excluded from formal data",
              "n_trajectories": len(np.unique(data["trajectory_id"])), "features": metadata,
              "conditions": {c: {"raw_mse_mean": float(data["raw_mse"][data["condition"] == c].mean()),
                                   "pixel_difference_mean": float(data["pixel_difference"][data["condition"] == c].mean())} for c in CONDITIONS}}
    write_json(output / "pilot_summary.json", result)
    pilot_figures(data, output)
    condition_figure(dataset, output / "conditions.png")
    return result
