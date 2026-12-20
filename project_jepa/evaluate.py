"""Paired out-of-condition neural encoding and physical decoding for Mental-Pong."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from prepare import TIME

ALPHAS = (.01, .1, 1., 10., 100., 1000.)
SEEDS = (17, 29, 43)


def grouped(n, seed, folds=5):
    groups = np.random.default_rng(seed).permutation(n)
    for test in np.array_split(groups, folds):
        yield np.setdiff1d(groups, test), test


def align(data, model):
    for key in ("ids", "time"):
        if not np.array_equal(data[key], model[key]):
            raise ValueError(f"{key} mismatch. Use the same animal and full feature cache.")
    expected = hashlib.sha256(np.ascontiguousarray(data["visible"]).tobytes()).hexdigest()
    if model["visible_hash"].item() != expected:
        raise ValueError("Visible trajectories differ. Re-extract with --data for this animal.")


def kinematics(xy):
    dt = np.diff(xy[:, -3:], axis=1)
    v = dt.mean(1)
    reverse = dt[:, 0, 1] * dt[:, 1, 1] < 0
    v[reverse, 1] = dt[reverse, 1, 1]
    pos = xy[:, -1:] + v[:, None] * np.arange(1, 11)[None, :, None]
    # Reflection at y = +/- 10. No future ball coordinates used.
    reflected = 10 - np.abs((pos[:, :, 1] + 10) % 40 - 20)
    features = np.concatenate([pos, reflected[..., None], np.broadcast_to(v[:, None], pos.shape)], 2)
    return features.reshape(len(xy), 5, 2, -1).mean(2)


class GramPCA:
    """Cache pairwise products only. Fit centering and eigenbasis on train rows."""
    def __init__(self, x):
        self.shape = x.shape[:2]
        a = x.reshape(-1, x.shape[-1]).astype(float)
        self.gram = a @ a.T

    def project(self, train, rank=16):
        n, t = self.shape
        idx = (train[:, None] * t + np.arange(t)).ravel()
        cross = self.gram[:, idx]
        cross = cross - cross.mean(1, keepdims=True)
        cross = cross - cross[idx].mean(0)
        w, u = np.linalg.eigh(cross[idx])
        keep = np.flatnonzero(w > max(w[-1]*1e-10, 1e-12))[-rank:]
        if not len(keep):
            raise ValueError("Zero-rank training features")
        return (cross @ (u[:, keep] / np.sqrt(w[keep]))).reshape(n, t, -1)


def model_grams(paths, data):
    models = {}
    for path in paths:
        with np.load(path) as f:
            align(data, f)
            name = f["model"].item()
            if name not in ("r3m", "jepa") or name in models:
                raise ValueError("Unexpected or duplicate system")
            e, p = f["encoder"], f["prediction"]
            if e.shape != p.shape or e.shape[:2] != (len(data["ids"]), 5):
                raise ValueError("Expected matched [trajectory,5,features]")
            models[name] = (GramPCA(e[:, -1:]), GramPCA(e.reshape(len(e), 1, -1)), GramPCA(p))
    return models


def design(models, train, kin):
    yield "K", kin
    for name, grams in models.items():
        last, history, p = [g.project(train) for g in grams]
        h = np.repeat(history, 5, 1)
        h = np.concatenate([h, h * np.linspace(-1, 1, 5)[None, :, None]], axis=2)
        yield name+"_last", np.repeat(last, 5, 1)
        yield name+"_history", h
        yield name+"_pred", p
        yield name+"_joint", np.concatenate([h, p], 2)


def normalize(x, train):
    return (x - x[train].mean((0, 1))) / np.maximum(x[train].std((0, 1)), 1e-8)


def ridge_path(x, y, train, test, alphas):
    """Unpenalized time intercepts, shared regularized slopes across the five bins."""
    x = normalize(x, train)
    x = x - x[train].mean(0)
    base = y[train].mean(0)
    a = x[train].reshape(-1, x.shape[2])
    b = (y[train]-base).reshape(-1, y.shape[2])
    # The neural decoder can have thousands of input channels but only
    # a few hundred training rows. Solve that case in sample space.
    xt = x[test].reshape(-1, x.shape[2])
    if a.shape[1] > a.shape[0]:
        w, u = np.linalg.eigh(a @ a.T)
        beta = u.T @ b
        z = (xt @ a.T) @ u
    else:
        w, u = np.linalg.eigh(a.T @ a)
        beta = u.T @ (a.T @ b)
        z = xt @ u
    for alpha in alphas:
        yield (z @ (beta / (np.maximum(w, 0)[:, None]+alpha))).reshape(len(test), 5, -1) + base


def metrics(y, pred, ref):
    a = y.reshape(-1, y.shape[-1])
    b = pred.reshape(a.shape)
    a, b = a - a.mean(0), b - b.mean(0)
    denom = np.sqrt((a*a).sum(0)*(b*b).sum(0))
    valid = denom > 1e-10
    r = (a*b).sum(0)[valid] / denom[valid]
    mse = ((y-pred)**2).mean((1, 2))
    null = ((y-ref)**2).mean((1, 2))
    return dict(median_r=float(np.median(r)) if len(r) else None, units_r=len(r),
                r2_clock=float(1-mse.sum()/null.sum()) if null.sum() else None,
                rmse=float(np.sqrt(mse.mean()))), mse, null


def run_seed(models, kin, brain, height, seed, out):
    n = len(height)
    selected, predictions, truth, refs, splits = [], {}, {}, {}, []
    for fold, (train, test) in enumerate(grouped(n, seed)):
        splits.append(dict(train=train.tolist(), test=test.tolist()))
        scores = {}
        for tr, va in grouped(len(train), seed + fold, 3):
            tr, va = train[tr], train[va]
            neural = normalize(brain, tr)
            systems = list(design(models, tr, kin)) + [("DMFC", brain)]
            for name, x in systems:
                for target, y in (("y", height), ("neural", neural)):
                    if name == "DMFC" and target == "neural":
                        continue
                    errors = [np.mean((p-y[va])**2) for p in ridge_path(x, y, tr, va, ALPHAS)]
                    scores.setdefault((name, target), np.zeros(len(ALPHAS)))[:] += errors
        neural = normalize(brain, train)
        for target, y in (("y", height), ("neural", neural)):
            if target not in truth:
                truth[target], refs[target] = np.empty_like(y), np.empty_like(y)
            truth[target][test] = y[test]
            refs[target][test] = y[train].mean(0)
        for name, x in list(design(models, train, kin)) + [("DMFC", brain)]:
            for target, y in (("y", height), ("neural", neural)):
                if (name, target) not in scores:
                    continue
                alpha = ALPHAS[len(ALPHAS)-1-scores[name, target][::-1].argmin()]
                pred = next(ridge_path(x, y, train, test, [alpha]))
                key = name+"_"+target
                if key not in predictions:
                    predictions[key] = np.empty_like(y)
                predictions[key][test] = pred
                selected.append([fold, key, alpha])
    np.savez(out / f"oof_{seed}.npz", **predictions, **{"true_"+k:v for k,v in truth.items()},
             **{"baseline_"+k:v for k,v in refs.items()})
    (out / f"splits_{seed}.json").write_text(json.dumps(dict(folds=splits, alphas=selected)))
    rows, errors = [], {}
    for key, pred in predictions.items():
        name, target = key.rsplit("_", 1)
        result, mse, base = metrics(truth[target], pred, refs[target])
        rows.append(dict(seed=seed, system=name, target=target, **result))
        errors[name, target] = mse
        errors["clock", target] = base
    return rows, errors


def contrasts(models, all_errors, out, ids):
    """Bootstrap trajectory IDs jointly across seeds, systems and both endpoints."""
    draws = np.random.default_rng(2026).integers(len(ids), size=(2000, len(ids)))
    arr = {k: np.stack([e[k] for e in all_errors]) for k in all_errors[0]}
    comparisons = [("K", "clock")]
    for name in models:
        comparisons.extend([(name+"_pred","clock"), (name+"_pred", name+"_last"),
                            (name+"_joint", name+"_history")])
    if len(models) == 2:
        comparisons.append(("jepa_pred", "r3m_pred"))
    rows, gains = [], {"ids": ids}
    for a, b in comparisons:
        g = arr[b,"neural"]-arr[a,"neural"]
        base = arr["clock","neural"]
        if not (base.sum(1) > 0).all():
            raise ValueError("Neural target has no between-condition variation")
        d = (g.sum(1)/base.sum(1)).mean()
        bs = (g[:, draws].sum(2)/np.maximum(base[:, draws].sum(2),1e-15)).mean(0)
        lo, hi = np.quantile(bs, [.025, .975])
        physical = (arr[b,"y"]-arr[a,"y"]).mean(0)
        neural = g.mean(0)
        gains[a+"_vs_"+b+"_y"] = physical
        gains[a+"_vs_"+b+"_neural"] = neural
        rho = spearmanr(physical, neural).statistic if np.ptp(physical) and np.ptp(neural) else None
        rows.append(dict(system=a, reference=b, delta_r2=d, low=lo, high=hi,
                         delta_position_mse=physical.mean(), gain_spearman=rho))
    np.savez(out / "paired_errors.npz", **gains)
    return rows


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(path, caches, out, seeds=SEEDS):
    started = time.perf_counter()
    with np.load(path) as archive:
        data = dict(archive)
    n = len(data["ids"])
    if n < 10 or len(set(data["ids"])) != n or not np.array_equal(data["time"], TIME):
        raise ValueError("Need unique complete trajectory groups on the five-bin grid")
    if not all(np.isfinite(data[k]).all() for k in ("visible", "future", "neural")):
        raise ValueError("Missing samples. Inspect and document exclusions before fitting.")
    models = model_grams(caches, data)
    kin = kinematics(data["visible"].astype(float))
    y = data["future"][:, :, 1].astype(float).reshape(n, 5, 2).mean(2, keepdims=True)/20
    brain = data["neural"].astype(float)
    out.mkdir(exist_ok=False, parents=True)
    rows, errors = [], []
    for seed in seeds:
        scores, err = run_seed(models, kin, brain, y, seed, out)
        rows.extend(scores)
        errors.append(err)
    table(out/"scores.csv", rows)
    table(out/"contrasts.csv", contrasts(models, errors, out, data["ids"]))
    info = dict(source=str(path), features=list(map(str, caches)), n=n, units=brain.shape[-1],
                seeds=seeds, ids=data["ids"].tolist(), seconds=time.perf_counter()-started,
                extrapolation_rmse=float(np.sqrt(np.mean((kin[:,:,2]/20-y[:,:,0])**2))))
    (out/"run.json").write_text(json.dumps(info, indent=2))
    print(out, "systems", list(models), "seconds", round(info["seconds"], 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", nargs="*", type=Path, default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        evaluate(args.data, args.features, args.out)
