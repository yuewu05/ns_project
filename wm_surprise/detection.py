"""Signal-detection measures: AUC, d', threshold calibration and the Weibull neurometric function."""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.stats import norm, rankdata


def auc(negative, positive):
    """Area under the ROC curve (Mann-Whitney), higher scores = positive class."""
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    if len(negative) == 0 or len(positive) == 0:
        return np.nan
    ranks = rankdata(np.concatenate([negative, positive]))
    return float((ranks[len(negative):].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative)))


def auc_columns(negative, positive):
    """Column-wise AUC for (n, d) arrays."""
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    ranks = rankdata(np.concatenate([negative, positive]), axis=0)
    n0, n1 = len(negative), len(positive)
    return (ranks[n0:].sum(0) - n1 * (n1 + 1) / 2) / (n0 * n1)


def dprime(negative, positive):
    """(mean+ - mean-) / sqrt of the mean of the two variances; NaN when both variances vanish."""
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    if min(len(negative), len(positive)) < 2:
        return np.nan
    pooled = np.sqrt((negative.var(ddof=1) + positive.var(ddof=1)) / 2)
    return float((positive.mean() - negative.mean()) / pooled) if pooled > 0 else np.nan


def dprime_columns(negative, positive):
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    pooled = np.sqrt((negative.var(0, ddof=1) + positive.var(0, ddof=1)) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pooled > 0, (positive.mean(0) - negative.mean(0)) / pooled, np.nan)


def threshold_for_fpr(normal_scores, target_fpr):
    """Empirical calibration with the strict rule score > threshold; ties cannot inflate the FPR."""
    scores = np.sort(np.asarray(normal_scores, dtype=float))
    if len(scores) == 0 or not np.all(np.isfinite(scores)):
        raise ValueError("Need finite normal validation scores")
    return float(scores[max(0, int(np.ceil((1 - target_fpr) * len(scores))) - 1)])


def operating_point(negative, positive, threshold):
    """Hit rate, false-alarm rate and the operating-point d' = z(H) - z(F) (rates clipped by 1/2n)."""
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    hit, false_alarm = float(np.mean(positive > threshold)), float(np.mean(negative > threshold))
    h = np.clip(hit, 0.5 / len(positive), 1 - 0.5 / len(positive))
    f = np.clip(false_alarm, 0.5 / len(negative), 1 - 0.5 / len(negative))
    return {"tpr": hit, "fpr": false_alarm, "dprime_operating": float(norm.ppf(h) - norm.ppf(f))}


def weibull(m, alpha, beta):
    """Two-alternative neurometric function: 0.5 at m = 0, about 0.82 at m = alpha."""
    return 1 - 0.5 * np.exp(-(np.asarray(m, float) / alpha) ** beta)


def fit_weibull(magnitudes, aucs):
    """Least-squares Weibull fit to AUC(m) over nonzero magnitudes; NaN when the fit is not identifiable."""
    m, y = np.asarray(magnitudes, float), np.asarray(aucs, float)
    keep = (m > 0) & np.isfinite(y)
    if keep.sum() < 2:
        return {"alpha": np.nan, "beta": np.nan}
    m, y = m[keep], y[keep]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            (alpha, beta), _ = curve_fit(weibull, m, y, p0=(float(np.median(m)), 2.0),
                                         bounds=([1e-3, 0.2], [20 * m.max(), 20.0]), maxfev=5000)
    except (RuntimeError, ValueError):
        return {"alpha": np.nan, "beta": np.nan}
    return {"alpha": float(alpha), "beta": float(beta)}


def grouped_bootstrap(n_groups, n_bootstrap, seed):
    """Indices of resampled base trajectories (all versions of a trajectory travel together)."""
    rng = np.random.default_rng(seed)
    for _ in range(n_bootstrap):
        yield rng.integers(0, n_groups, size=n_groups)


def percentile_interval(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return [float(v) for v in np.quantile(values, [0.025, 0.975])] if len(values) else [np.nan, np.nan]
