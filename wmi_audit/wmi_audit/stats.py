"""Intervals and detector metrics. Every headline number in the guide carries one of these intervals."""
import numpy as np
from scipy import stats as _st
from sklearn.metrics import roc_auc_score, roc_curve


def seed_ci(values, level=0.95):
    """Mean and t-interval over independent training seeds (multiplier t_{0.975, n-1}; 4.30 for 3 seeds)."""
    v = np.asarray(values, float)
    n = len(v); m = v.mean(0)
    if n < 2:
        return m, np.full_like(m, np.nan), np.full_like(m, np.nan)
    half = _st.t.ppf(0.5 + level / 2, n - 1) * v.std(0, ddof=1) / np.sqrt(n)
    return m, m - half, m + half


def episode_bootstrap(stat_fn, n_episodes, rng, B=500, level=0.95):
    """Cluster bootstrap over episodes. stat_fn(weights) gets one non-negative weight per episode
    (the multiplicity of that episode in the resample) and returns a scalar or array."""
    vals = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, n_episodes, n_episodes), minlength=n_episodes).astype(float)
        vals.append(stat_fn(w))
    vals = np.asarray(vals)
    a = (1 - level) / 2 * 100
    return np.nanpercentile(vals, a, 0), np.nanpercentile(vals, 100 - a, 0)


def bootstrap_mean(x, rng, B=1000, level=0.95):
    """Mean of per-episode values with an episode bootstrap interval."""
    x = np.asarray(x, float)
    lo, hi = episode_bootstrap(lambda w: (w * x).sum() / w.sum(), len(x), rng, B, level)
    return float(x.mean()), float(lo), float(hi)


def weighted_r2(y, yhat, w=None):
    """Per-column R^2 with optional row weights (used inside bootstraps)."""
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    if y.ndim == 1: y, yhat = y[:, None], yhat[:, None]
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    w = w[:, None]; mu = (w * y).sum(0) / w.sum()
    return 1 - (w * (y - yhat) ** 2).sum(0) / (w * (y - mu) ** 2).sum(0)


def auroc(labels, scores):
    return float(roc_auc_score(np.asarray(labels).astype(int), np.asarray(scores)))


def tpr_at_fpr(labels, scores, fpr=0.05):
    """Detection rate at a fixed false-alarm rate (operating point), by interpolating the ROC curve."""
    f, t, _ = roc_curve(np.asarray(labels).astype(int), np.asarray(scores))
    return float(np.interp(fpr, f, t))
