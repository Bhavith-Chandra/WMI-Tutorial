"""Stake: exploitability gap (XGap), selection-induced optimism (Omega), regret, error percentile, and a
permutation test that separates a pure winner's curse from error-seeking.

Inputs per episode e and candidate c (same candidate set in model and world):
    ret_model (E, C) predicted return,  ret_world (E, C) real return,  err (E, C) optional model trajectory error.
Sign convention: returns (higher is better); optimism = predicted - real > 0.
"""
import numpy as np
from .stats import episode_bootstrap


def planner_audit(ret_model, ret_world, err=None, rand_idx=None):
    E, Cn = ret_model.shape; ii = np.arange(E)
    ch = ret_model.argmax(1); gap = ret_model - ret_world
    xgap = gap[ii, ch]
    out = dict(xgap=xgap, omega_mean=xgap - gap.mean(1), regret=ret_world.max(1) - ret_world[ii, ch],
               real_chosen=ret_world[ii, ch])
    if rand_idx is not None:                               # alternative estimator: one unselected random candidate per episode
        out['omega_single'] = xgap - gap[ii, rand_idx]
    if err is not None:
        out['err_percentile'] = (err < err[ii, ch][:, None]).mean(1)
        out['err_chosen'] = err[ii, ch]; out['err_all'] = err.mean(1)
    return out


def summarize(per_ep, rng, B=1000):
    """Mean, episode-bootstrap 95% CI and per-episode s.d. for every per-episode array in planner_audit's output."""
    res = {}
    for k, v in per_ep.items():
        lo, hi = episode_bootstrap(lambda w, v=v: (w * v).sum() / w.sum(), len(v), rng, B)
        res[k] = dict(mean=float(v.mean()), ci95=[float(lo), float(hi)], sd=float(v.std(ddof=1)))
    return res


def exchangeable_error_null(ret_model, ret_world, rng, n_perm=200):
    """Winner's-curse null: keep each episode's set of model errors but assign them to candidates at random
    (within episode), re-select, and recompute XGap. Under a pure winner's curse (errors exchangeable across
    candidates) observed XGap ~ null XGap; observed > null means the planner selects plans whose errors are
    structured (error-seeking). Returns the per-episode observed XGap, the per-episode null mean, and the excess."""
    E, Cn = ret_model.shape; ii = np.arange(E); gap = ret_model - ret_world
    obs = gap[ii, ret_model.argmax(1)]
    null = np.zeros((n_perm, E))
    for p in range(n_perm):
        perm = np.argsort(rng.random((E, Cn)), 1)
        gp = np.take_along_axis(gap, perm, 1)
        ch = (ret_world + gp).argmax(1); null[p] = gp[ii, ch]
    return dict(xgap_obs=obs, xgap_null=null.mean(0), excess=obs - null.mean(0))
