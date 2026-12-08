"""Entropy, mutual information and linear Fisher information for scalar and population readouts."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def binary_entropy(p):
    p = float(p)
    if not 0 <= p <= 1:
        raise ValueError("p must lie in [0, 1]")
    return 0.0 if p in (0.0, 1.0) else float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))


def mutual_information_from_counts(counts):
    """I(S;R) in bits from a stimulus-by-response count table; zero cells contribute zero."""
    joint = np.asarray(counts, dtype=float)
    joint = joint / joint.sum(axis=(-2, -1), keepdims=True)
    ps = joint.sum(axis=-1, keepdims=True)
    pr = joint.sum(axis=-2, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(joint > 0, joint * np.log2(joint / (ps * pr)), 0.0)
    return terms.sum(axis=(-2, -1))


def binary_information(stimulus, response):
    """H(R), H(R|S) and I(S;R) for binary stimulus and binary response (bits per clip)."""
    s, r = np.asarray(stimulus).astype(int), np.asarray(response).astype(int)
    counts = np.zeros((2, 2))
    np.add.at(counts, (s, r), 1)
    ps = counts.sum(1) / counts.sum()
    h_r = binary_entropy(r.mean())
    h_r_s = sum(ps[k] * binary_entropy(counts[k, 1] / counts[k].sum()) for k in range(2) if counts[k].sum() > 0)
    mi = float(mutual_information_from_counts(counts))
    return {"H_R": h_r, "H_R_given_S": float(h_r_s), "I": mi, "I_check": h_r - float(h_r_s),
            "counts": counts.astype(int).tolist()}


def equal_frequency_bins(values, n_bins):
    """Column-wise equal-frequency bin index (0..n_bins-1)."""
    values = np.asarray(values, dtype=float)
    ranks = rankdata(values, method="ordinal", axis=0) - 1
    return np.minimum((ranks * n_bins) // len(values), n_bins - 1).astype(int)


def binned_information(values, stimulus, n_bins, n_shuffles, rng):
    """Plug-in I(S;R) on equal-frequency bins, corrected by the mean information under label shuffles.

    values: (n,) or (n, d); returns arrays of shape (d,) (or scalars for 1-D input).
    """
    x = np.asarray(values, dtype=float)
    scalar = x.ndim == 1
    x = x[:, None] if scalar else x
    s = np.asarray(stimulus).astype(int)
    bins = equal_frequency_bins(x, n_bins)                                  # (n, d)
    onehot = (bins[:, None, :] == np.arange(n_bins)[None, :, None]).astype(float)  # (n, b, d)
    totals = onehot.sum(0)                                                  # (b, d)

    def info(labels):                                                       # labels: (k, n)
        ones = np.einsum("kn,nbd->kbd", labels.astype(float), onehot)
        counts = np.stack([totals[None] - ones, ones], axis=1)              # (k, s, b, d)
        return mutual_information_from_counts(np.moveaxis(counts, -1, 1))   # (k, d)

    plug_in = info(s[None])[0]
    if n_shuffles:
        bias = info(np.stack([rng.permutation(s) for _ in range(n_shuffles)])).mean(0)
    else:
        bias = np.zeros_like(plug_in)  # caller subtracts a bias estimated elsewhere
    result = {"plug_in": plug_in, "shuffle_bias": bias, "corrected": plug_in - bias}
    return {k: float(v[0]) for k, v in result.items()} if scalar else result


def fisher_scalar(x0, x1, delta):
    """Linear Fisher information of a scalar readout between two adjacent stimulus levels.

    J = f'^2 / sigma^2 with f' = (mean1 - mean0) / delta and sigma^2 the mean of the two variances.
    The bias-corrected value is the population estimator below with one dimension.
    """
    return fisher_population(np.asarray(x0, float)[:, None], np.asarray(x1, float)[:, None], delta)


def fisher_population(x0, x1, delta):
    """Linear Fisher information f'^T Sigma^-1 f' and its bias-corrected estimate.

    x0, x1: (T, N) responses at levels s and s + delta from T trials each.
    Correction (Kanitscheider et al., 2015): I_bc = I (2T - N - 3) / (2T - 2) - 2N / (T delta^2).
    """
    x0, x1 = np.asarray(x0, float), np.asarray(x1, float)
    t = min(len(x0), len(x1))
    n = x0.shape[1]
    derivative = (x1.mean(0) - x0.mean(0)) / delta
    if t < 2:
        return {"naive": np.nan, "corrected": np.nan, "trials": t, "dimensions": n}
    sigma = (np.cov(x0, rowvar=False, ddof=1).reshape(n, n) + np.cov(x1, rowvar=False, ddof=1).reshape(n, n)) / 2
    try:
        naive = float(derivative @ np.linalg.solve(sigma, derivative))
    except np.linalg.LinAlgError:
        naive = np.nan
    if not np.isfinite(naive) or naive < 0 or 2 * t - n - 3 <= 0:
        corrected = np.nan
    else:
        corrected = naive * (2 * t - n - 3) / (2 * t - 2) - 2 * n / (t * delta**2)
    return {"naive": naive, "corrected": float(corrected), "trials": t, "dimensions": n}


def fisher_independent(x0, x1, delta):
    """Sum over dimensions of the one-dimensional bias-corrected Fisher information (correlations ignored)."""
    x0, x1 = np.asarray(x0, float), np.asarray(x1, float)
    t = min(len(x0), len(x1))
    if t < 3:
        return np.nan
    var = (x0.var(0, ddof=1) + x1.var(0, ddof=1)) / 2
    if np.any(var <= 0):
        return np.nan
    naive = ((x1.mean(0) - x0.mean(0)) / delta) ** 2 / var
    return float(np.sum(naive * (2 * t - 4) / (2 * t - 2) - 2 / (t * delta**2)))
