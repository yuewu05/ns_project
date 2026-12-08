"""Five-step analysis of the frozen world model's prediction errors.

1 event-aligned response time courses, 2 tuning curves and unit selectivity,
3 entropy and mutual information, 4 linear Fisher information, 5 signal detection
and neurometric functions. Everything is fitted on train, selected/calibrated on
validation and reported on test.
"""
from __future__ import annotations

import csv
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import COLORS, Protocol, write_json
from .detection import (auc, auc_columns, dprime, dprime_columns, fit_weibull, grouped_bootstrap, operating_point,
                        percentile_interval, threshold_for_fpr)
from .features import load_features
from .information import binary_information, binned_information, fisher_independent, fisher_population, fisher_scalar

READOUTS = ("total", "population", "pixel", "best_unit")


# ---------------------------------------------------------------- data layout
def build_index(data, protocol):
    """Row index tensor (trajectory, color, magnitude); checks completeness, labels and split integrity."""
    ids = np.unique(data["trajectory_id"])
    position = {t: i for i, t in enumerate(ids)}
    magnitudes = np.array(protocol.magnitudes)
    index = np.full((len(ids), 2, len(magnitudes)), -1)
    for row, (tid, color, magnitude) in enumerate(zip(data["trajectory_id"], data["color"], data["magnitude"])):
        k = np.flatnonzero(np.isclose(magnitudes, magnitude))
        if len(k) != 1 or int(color) not in (0, 1):
            raise ValueError(f"Unexpected version: color={color}, magnitude={magnitude}")
        if index[position[tid], int(color), k[0]] != -1:
            raise ValueError(f"Duplicate version in trajectory {tid}")
        index[position[tid], int(color), k[0]] = row
    if (index < 0).any():
        raise ValueError("Every trajectory needs all magnitude x color versions")
    for i, tid in enumerate(ids):
        if len(np.unique(data["split"][index[i]])) != 1:
            raise ValueError(f"Trajectory leakage across splits: {tid}")
    if not np.array_equal(data["label"][index], np.broadcast_to(magnitudes > 0, index.shape).astype(data["label"].dtype)):
        raise ValueError("Invalid magnitude/label mapping")
    return ids, index, data["split"][index[:, 0, 0]]


def fit_decoder(data, index, splits, protocol):
    """Class-balanced L2 logistic regression on the event error vector; C and PCA chosen by validation AUC."""
    train_rows = index[splits == "train"].ravel()
    val_index = index[splits == "validation"]
    if not len(train_rows) or not len(val_index):
        raise ValueError("Need nonempty training/validation splits")
    x, y = data["error"], data["label"]
    candidates, best_auc, best_model, best = [], -np.inf, None, None
    for pca, c in product(protocol.pca_components, protocol.logistic_c):
        if pca is not None and pca > min(len(train_rows), x.shape[1]):
            continue
        steps = [("scale", StandardScaler())]
        if pca is not None:
            steps.append(("pca", PCA(n_components=pca, svd_solver="full")))
        steps.append(("logistic", LogisticRegression(C=c, max_iter=5000, class_weight="balanced", random_state=protocol.seed)))
        model = Pipeline(steps).fit(x[train_rows], y[train_rows])
        score = model.decision_function(x)[val_index]
        value = float(np.nanmean([auc(score[:, color, 0], score[:, color, k])
                                  for color in range(2) for k in range(1, score.shape[2])]))
        candidates.append({"C": float(c), "pca_components": pca, "validation_mean_auc": value})
        if value > best_auc:
            best_auc, best_model, best = value, model, candidates[-1]
    if best_model is None:
        raise ValueError("No feasible decoder candidate")
    return best_model, {"best": best, "candidates": candidates, "fit_split": "train", "selection_split": "validation",
                        "selection": "mean AUC over magnitudes and colors"}


def standardize_units(data, index, splits):
    """z-score each error unit with train normal clips; constant units are flagged inactive."""
    errors = data["error"][index]                                    # (n, color, magnitude, unit)
    normal = errors[splits == "train"][:, :, 0].reshape(-1, errors.shape[-1])
    mean, sd = normal.mean(0), normal.std(0, ddof=1)
    active = sd > 1e-8
    sd = np.where(active, sd, 1.0)
    return (errors - mean) / sd, mean, sd, active


# ---------------------------------------------------------------- unit statistics
def signflip_pvalues(differences, n_permutations, rng):
    """Two-sided paired sign-flip test of mean difference = 0, column-wise; one value per base trajectory."""
    differences = np.asarray(differences, float)
    observed = differences.mean(0)
    flips = rng.choice([-1.0, 1.0], size=(n_permutations, len(differences)))
    null = flips @ differences / len(differences)
    return (1 + (np.abs(null) >= np.abs(observed) - 1e-12).sum(0)) / (1 + n_permutations)


def benjamini_hochberg(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty_like(p)
    q[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    return q


def unit_orientation(z_train):
    """Sign and mean AUC of each unit on train (anomaly vs normal, same color, all magnitudes)."""
    aucs = np.mean([auc_columns(z_train[:, c, 0], z_train[:, c, k])
                    for c in range(2) for k in range(1, z_train.shape[2])], axis=0)
    return np.where(aucs >= 0.5, 1.0, -1.0), np.maximum(aucs, 1 - aucs)


def unit_selectivity(z_test, active, protocol, rng):
    """Step 2: d'_anomaly (largest magnitude vs normal, same color) and d'_color (recolored vs original normal)."""
    d = z_test.shape[-1]
    anomaly_diff = (z_test[:, :, -1] - z_test[:, :, 0]).mean(1)
    color_diff = z_test[:, 1, 0] - z_test[:, 0, 0]
    result = {"dprime_anomaly": dprime_columns(z_test[:, :, 0].reshape(-1, d), z_test[:, :, -1].reshape(-1, d)),
              "dprime_color": dprime_columns(z_test[:, 0, 0], z_test[:, 1, 0]),
              "p_anomaly": signflip_pvalues(anomaly_diff, protocol.unit_permutations, rng),
              "p_color": signflip_pvalues(color_diff, protocol.unit_permutations, rng)}
    result["q_anomaly"] = np.full(d, np.nan)
    result["q_color"] = np.full(d, np.nan)
    result["q_anomaly"][active] = benjamini_hochberg(result["p_anomaly"][active])
    result["q_color"][active] = benjamini_hochberg(result["p_color"][active])
    anomaly = result["q_anomaly"] < protocol.fdr_q
    color = result["q_color"] < protocol.fdr_q
    result["category"] = np.where(~active, "inactive", np.where(anomaly & ~color, "anomaly_selective",
                         np.where(color & ~anomaly, "color_selective", np.where(anomaly & color, "mixed", "unresponsive"))))
    return result


def unit_fisher(z_test, delta_levels):
    """Per-unit bias-corrected Fisher information for each color and adjacent magnitude interval."""
    t = z_test.shape[0]
    out = np.full((2, len(delta_levels), z_test.shape[-1]), np.nan)
    if t < 3:
        return out
    for c in range(2):
        for j, delta in enumerate(delta_levels):
            x0, x1 = z_test[:, c, j], z_test[:, c, j + 1]
            var = (x0.var(0, ddof=1) + x1.var(0, ddof=1)) / 2
            with np.errstate(divide="ignore", invalid="ignore"):
                naive = np.where(var > 0, ((x1.mean(0) - x0.mean(0)) / delta) ** 2 / var, np.nan)
            out[c, j] = naive * (2 * t - 4) / (2 * t - 2) - 2 / (t * delta**2)
    return out


# ---------------------------------------------------------------- readout metrics
def information_bias(readouts, protocol, rng):
    """Shuffle-based bias of the binned information, estimated once on the full test set."""
    bias = {}
    for name, r in readouts.items():
        for c, k in product(range(2), range(1, r.shape[2])):
            x = np.concatenate([r[:, c, 0], r[:, c, k]])
            s = np.repeat([0, 1], len(r))
            bias[(name, c, k)] = binned_information(x, s, protocol.mi_bins, protocol.mi_shuffles, rng)["shuffle_bias"]
        x = np.concatenate([r[:, 0, 0], r[:, 1, 0]])
        bias[(name, "color")] = binned_information(x, np.repeat([0, 1], len(r)), protocol.mi_bins,
                                                   protocol.mi_shuffles, rng)["shuffle_bias"]
    return bias


def readout_metrics(readouts, projected, thresholds, protocol, bias, rng):
    """All scalar estimates for one (possibly resampled) set of test trajectories, as a flat dict."""
    magnitudes = protocol.magnitudes
    out = {}
    for name, r in readouts.items():
        for c, color in enumerate(COLORS):
            negative = r[:, c, 0]
            out[f"detection/fpr/{name}/{color}"] = float(np.mean(negative > thresholds[name]))
            aucs = []
            for k in range(1, len(magnitudes)):
                positive, tag = r[:, c, k], f"{name}/{color}/m={magnitudes[k]:g}"
                aucs.append(auc(negative, positive))
                out[f"detection/auc/{tag}"] = aucs[-1]
                out[f"detection/dprime/{tag}"] = dprime(negative, positive)
                out[f"detection/tpr/{tag}"] = operating_point(negative, positive, thresholds[name])["tpr"]
                s = np.repeat([0, 1], len(r))
                x = np.concatenate([negative, positive])
                out[f"information/binary_I/{tag}"] = binary_information(s, x > thresholds[name])["I"]
                plug_in = binned_information(x, s, protocol.mi_bins, 0, rng)["plug_in"]
                out[f"information/binned_I/{tag}"] = plug_in - bias[(name, c, k)]
            fit = fit_weibull(magnitudes[1:], aucs)
            out[f"neurometric/alpha/{name}/{color}"] = fit["alpha"]
            out[f"neurometric/beta/{name}/{color}"] = fit["beta"]
        x, s = np.concatenate([r[:, 0, 0], r[:, 1, 0]]), np.repeat([0, 1], len(r))
        out[f"information/color_binary_I/{name}"] = binary_information(s, x > thresholds[name])["I"]
        out[f"information/color_binned_I/{name}"] = (binned_information(x, s, protocol.mi_bins, 0, rng)["plug_in"]
                                                      - bias[(name, "color")])
    for color in COLORS:
        for name in READOUTS[1:]:
            out[f"neurometric/alpha_difference/total-{name}/{color}"] = (out[f"neurometric/alpha/total/{color}"]
                                                                          - out[f"neurometric/alpha/{name}/{color}"])
        for k in range(1, len(magnitudes)):
            tag = f"{color}/m={magnitudes[k]:g}"
            out[f"detection/auc_difference/population-total/{tag}"] = (out[f"detection/auc/population/{tag}"]
                                                                        - out[f"detection/auc/total/{tag}"])
    for c, color in enumerate(COLORS):
        for j in range(len(magnitudes) - 1):
            delta = magnitudes[j + 1] - magnitudes[j]
            tag = f"{color}/{magnitudes[j]:g}-{magnitudes[j + 1]:g}"
            for name in ("total", "pixel"):
                out[f"fisher/{name}/{tag}"] = fisher_scalar(readouts[name][:, c, j], readouts[name][:, c, j + 1], delta)["corrected"]
            x0, x1 = projected[:, c, j], projected[:, c, j + 1]
            out[f"fisher/population/{tag}"] = fisher_population(x0, x1, delta)["corrected"]
            out[f"fisher/independent/{tag}"] = fisher_independent(x0, x1, delta)
            population = out[f"fisher/population/{tag}"]
            out[f"fisher/efficiency/{tag}"] = (out[f"fisher/total/{tag}"] / population
                                               if np.isfinite(population) and population > 0 else np.nan)
    return out


def select_fisher_dimension(projected_validation, protocol):
    """Number of PCA components for the population Fisher information, chosen on validation."""
    magnitudes = protocol.magnitudes
    scores = {}
    for k in protocol.fisher_pca_components:
        if k > projected_validation.shape[-1]:
            continue
        values = [fisher_population(projected_validation[:, c, j, :k], projected_validation[:, c, j + 1, :k],
                                    magnitudes[j + 1] - magnitudes[j])["corrected"]
                  for c in range(2) for j in range(len(magnitudes) - 1)]
        scores[k] = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
    finite = {k: v for k, v in scores.items() if np.isfinite(v)}
    chosen = max(finite, key=finite.get) if finite else min(scores)
    return chosen, {str(k): v for k, v in scores.items()}


# ---------------------------------------------------------------- main entry
def analyze(feature_path, output):
    output = Path(output)
    if (output / "metrics.json").exists():
        raise FileExistsError("Analysis exists; use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    data, metadata = load_features(feature_path)
    protocol = Protocol(**metadata["protocol"])
    if metadata["phase"] == "pilot":
        raise ValueError("Pilot data are for stimulus calibration. Use pilot-summary, not held-out evaluation.")
    ids, index, splits = build_index(data, protocol)
    test, train, validation = splits == "test", splits == "train", splits == "validation"
    rng = np.random.default_rng(protocol.seed + 101)
    magnitudes = protocol.magnitudes

    # Readouts: error total score, population decoder, pixel baseline, best single unit (chosen on train).
    decoder, selection = fit_decoder(data, index, splits, protocol)
    z, unit_mean, unit_sd, active = standardize_units(data, index, splits)
    sign, train_auc = unit_orientation(z[train])
    train_auc = np.where(active, train_auc, -np.inf)
    best_unit = int(np.argmax(train_auc))
    readouts = {"total": data["raw_mse"][index], "population": decoder.decision_function(data["error"])[index],
                "pixel": data["pixel_difference"][index], "best_unit": sign[best_unit] * z[..., best_unit]}
    thresholds = {name: threshold_for_fpr(r[validation][:, 0, 0], protocol.target_fpr) for name, r in readouts.items()}

    # Step 4 setup: PCA of standardized errors fitted on train, dimension chosen on validation.
    max_k = min(max(protocol.fisher_pca_components), int(active.sum()), int(train.sum() * 2 * len(magnitudes)))
    pca = PCA(n_components=max_k, svd_solver="full").fit(z[train][..., active].reshape(-1, int(active.sum())))
    projected = pca.transform(z[..., active].reshape(-1, int(active.sum()))).reshape(*z.shape[:3], max_k)
    k_fisher, fisher_selection = select_fisher_dimension(projected[validation], protocol)
    projected = projected[..., :k_fisher]

    # Point estimates and grouped bootstrap over test base trajectories (all versions resampled together).
    test_readouts = {name: r[test] for name, r in readouts.items()}
    bias = information_bias(test_readouts, protocol, rng)
    estimates = readout_metrics(test_readouts, projected[test], thresholds, protocol, bias, rng)
    draws = {key: [] for key in estimates}
    for draw in grouped_bootstrap(int(test.sum()), protocol.bootstrap_samples, protocol.seed + 17):
        values = readout_metrics({n: r[draw] for n, r in test_readouts.items()}, projected[test][draw],
                                 thresholds, protocol, bias, rng)
        for key, value in values.items():
            draws[key].append(value)
    results = {key: {"value": value, "ci95": percentile_interval(draws[key])} for key, value in estimates.items()}

    # Steps 1-2 and per-unit information (descriptive, FDR-controlled; not bootstrapped).
    z_test = z[test]
    selectivity = unit_selectivity(z_test, active, protocol, rng)
    tuning = (z_test - z_test[:, :, :1]).mean((0, 1))                 # (magnitude, unit)
    unit_information = np.full((len(magnitudes) - 1, z.shape[-1]), np.nan)
    for k in range(1, len(magnitudes)):
        x = np.concatenate([z_test[:, :, 0].reshape(-1, z.shape[-1]), z_test[:, :, k].reshape(-1, z.shape[-1])])
        s = np.repeat([0, 1], 2 * len(z_test))
        unit_information[k - 1] = binned_information(x, s, protocol.mi_bins, protocol.mi_shuffles, rng)["corrected"]
    unit_color_information = binned_information(np.concatenate([z_test[:, 0, 0], z_test[:, 1, 0]]),
                                                np.repeat([0, 1], len(z_test)), protocol.mi_bins,
                                                protocol.mi_shuffles, rng)["corrected"]
    deltas = np.diff(magnitudes)
    unit_fisher_info = unit_fisher(z_test, deltas)
    train_dprime = dprime_columns(z[train][:, :, 0].reshape(-1, z.shape[-1]), z[train][:, :, -1].reshape(-1, z.shape[-1]))
    examples = [int(u) for u in np.argsort(-np.where(active, np.abs(np.nan_to_num(train_dprime)), -np.inf), kind="stable")
                [:min(protocol.example_units, int(active.sum()))]]
    timecourse = data["raw_mse_timecourse"][index][test]               # (n, color, magnitude, predicted frame)
    unit_timecourse = ((data["error_timecourse"][index][test][..., examples] - unit_mean[examples]) / unit_sd[examples])

    categories, counts = selectivity["category"], {}
    for name in np.unique(categories):
        counts[str(name)] = int((categories == name).sum())
    primary = {f"alpha_difference_total_minus_population/{color}": results[f"neurometric/alpha_difference/total-population/{color}"]
               for color in COLORS}
    primary.update({f"readout_efficiency/{key.split('/', 2)[2]}": value
                    for key, value in results.items() if key.startswith("fisher/efficiency/")})
    primary["recolored_normal_fpr/total"] = results["detection/fpr/total/recolored"]
    metrics = {"phase": metadata["phase"],
               "interpretation": "integration check only" if metadata["phase"] == "smoke" else "held-out formal evaluation",
               "protocol": protocol.to_dict(), "features": metadata,
               "n_trajectories": {s: int((splits == s).sum()) for s in ("train", "validation", "test")},
               "readouts": {"total": "mean squared event error", "population": "class-balanced L2 logistic regression on event error",
                            "pixel": "mean squared pixel difference, event vs previous frame",
                            "best_unit": f"error unit {best_unit} (largest train AUC, sign fixed on train)"},
               "thresholds": {name: {"value": value, "rule": "score > threshold",
                                     "validation_fpr_original": float(np.mean(readouts[name][validation][:, 0, 0] > value))}
                              for name, value in thresholds.items()},
               "decoder_selection": selection,
               "fisher_information": {"pca_components": k_fisher, "validation_mean_corrected": fisher_selection,
                                      "estimator": "bias-corrected linear Fisher information (Kanitscheider et al., 2015)"},
               "bootstrap": {"unit": "base trajectory; all versions resampled together", "replicates": protocol.bootstrap_samples,
                             "interval": "percentile 95%; decoder, PCA, thresholds and information bias held fixed"},
               "primary_outcomes": primary, "estimates": results,
               "units": {"best_unit": best_unit, "example_units": examples, "category_counts": counts,
                         "selection_split": "train", "selectivity_split": "test", "fdr_q": protocol.fdr_q}}
    write_json(output / "metrics.json", metrics)
    write_json(output / "decoder_selection.json", selection)
    joblib.dump({"decoder": decoder, "unit_mean": unit_mean, "unit_sd": unit_sd, "pca": pca, "k_fisher": k_fisher},
                output / "fitted_models.joblib")
    np.savez_compressed(output / "unit_analysis.npz", tuning=tuning, unit_information=unit_information,
                        unit_color_information=unit_color_information, unit_fisher=unit_fisher_info,
                        examples=np.array(examples), timecourse=timecourse, unit_timecourse=unit_timecourse,
                        **{k: v for k, v in selectivity.items()})
    _write_tables(output, data, index, readouts, results, selectivity, unit_information, unit_color_information, protocol)
    from .plots import analysis_figures
    analysis_figures(output, protocol, {n: r[test] for n, r in readouts.items()}, results, thresholds,
                     timecourse, unit_timecourse, examples, tuning, selectivity, unit_information, unit_fisher_info)
    return metrics


def _write_tables(output, data, index, readouts, results, selectivity, unit_information, unit_color_information, protocol):
    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["trajectory_id", "split", "color", "magnitude", *readouts])
        for i, c, k in np.ndindex(index.shape):
            row = index[i, c, k]
            writer.writerow([data["trajectory_id"][row], data["split"][row], COLORS[c], protocol.magnitudes[k],
                             *(float(r[i, c, k]) for r in readouts.values())])
    with (output / "estimates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["estimate", "value", "ci_low", "ci_high"])
        for key, row in results.items():
            writer.writerow([key, row["value"], *row["ci95"]])
    with (output / "unit_selectivity.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        mags = [f"binned_I_m={m:g}" for m in protocol.magnitudes[1:]]
        writer.writerow(["unit", "category", "dprime_anomaly", "q_anomaly", "dprime_color", "q_color", *mags, "binned_I_color"])
        for u in range(len(selectivity["category"])):
            writer.writerow([u, selectivity["category"][u], selectivity["dprime_anomaly"][u], selectivity["q_anomaly"][u],
                             selectivity["dprime_color"][u], selectivity["q_color"][u], *unit_information[:, u],
                             unit_color_information[u]])


def pilot_summary(feature_path, dataset, output):
    """Descriptive pilot AUCs of the total score and pixel difference per magnitude; no fitting, no thresholds."""
    from .plots import condition_figure, pilot_figure
    data, metadata = load_features(feature_path)
    if metadata["phase"] != "pilot":
        raise ValueError("Expected pilot features")
    protocol = Protocol(**metadata["protocol"])
    ids, index, _ = build_index(data, protocol)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    readouts = {"total": data["raw_mse"][index], "pixel": data["pixel_difference"][index]}
    table = {name: {color: {f"m={m:g}": auc(r[:, c, 0], r[:, c, k]) for k, m in enumerate(protocol.magnitudes) if k}
                    for c, color in enumerate(COLORS)} for name, r in readouts.items()}
    result = {"phase": "pilot", "purpose": "descriptive calibration of magnitude levels only; excluded from formal data",
              "n_trajectories": len(ids), "features": metadata, "auc": table,
              "mean_total_score": {color: {f"m={m:g}": float(readouts["total"][:, c, k].mean())
                                           for k, m in enumerate(protocol.magnitudes)} for c, color in enumerate(COLORS)},
              "guidance": "choose levels so that the largest magnitude approaches ceiling and the smallest approaches chance"}
    write_json(output / "pilot_summary.json", result)
    pilot_figure(table, protocol, output)
    condition_figure(dataset, output / "conditions.png")
    return result
