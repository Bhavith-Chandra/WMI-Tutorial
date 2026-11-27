"""Law: the belief diff. Fit a parametric law (here linear friction  v_{k+1} = c v_k + g a_{k+1} h,  mu = (1-c)/h)
to imagined trajectories, and validate the estimator on world trajectories.

pos: (N, K+1, 2) positions of states t0 .. t0+K (index 0 = start).  vel[:, j] = (pos[:, j+1] - pos[:, j]) / h is
the velocity of state t0+j+1.  acts: (N, >=K, 2) with acts[:, i] = a_{t0+i}.  Pair j relates vel[:, j] -> vel[:, j+1]
through a_{t0+j+1}, and uses positions j .. j+2, so the wall mask is built on *pairs* (length K-1), not positions.
"""
import numpy as np


def wall_distance(p):
    return np.minimum(np.minimum(p[..., 0], 1 - p[..., 0]), np.minimum(p[..., 1], 1 - p[..., 1]))


def pair_mask(pos, margin=0.08):
    """True for velocity pairs j whose three positions j, j+1, j+2 are all at least `margin` from every wall.
    The start position j is included, so that no pair whose first step touches a wall is used."""
    ok = wall_distance(pos) >= margin                       # (N, K+1)
    return ok[:, :-2] & ok[:, 1:-1] & ok[:, 2:]             # (N, K-1)


def fit_friction(pos, acts, h, margin=0.08, fit_gain=False, min_ss=0.5, gain=1.0):
    """Per-episode pooled 1-D least squares over both velocity components.
    fit_gain=False: c = sum x (y - gain a h) / sum x^2 with the action gain fixed (default 1, the true law).
    fit_gain=True : (c, g) jointly by 2-regressor least squares (needs non-zero actions).
    Returns mu_hat (N,) (nan where sum x^2 < min_ss) and g_hat (N,) (= gain when not fitted)."""
    vel = np.diff(pos, axis=1) / h                          # (N, K, 2)
    m = pair_mask(pos, margin)                              # (N, K-1)
    N, K = vel.shape[:2]
    a_next = acts[:, 1:K] * h                               # a_{t0+j+1} h for j = 0 .. K-2
    x, y = vel[:, :-1], vel[:, 1:]
    mu = np.full(N, np.nan); g = np.full(N, float(gain))
    for i in range(N):
        mi = m[i]
        xi, yi, ai = x[i, mi].ravel(), y[i, mi].ravel(), a_next[i, mi].ravel()
        if (xi ** 2).sum() < min_ss: continue
        if fit_gain:
            X = np.c_[xi, ai]
            if np.linalg.matrix_rank(X) < 2: continue
            c, g[i] = np.linalg.lstsq(X, yi, rcond=None)[0]
        else:
            c = (xi @ (yi - gain * ai)) / (xi @ xi)
        mu[i] = (1 - c) / h
    return mu, g


def summarize(mu_hat, mu_true):
    ok = np.isfinite(mu_hat)
    return dict(n=int(ok.sum()), mean=float(np.mean(mu_hat[ok])), median=float(np.median(mu_hat[ok])),
                corr=float(np.corrcoef(mu_hat[ok], mu_true[ok])[0, 1]),
                slope=float(np.polyfit(mu_true[ok], mu_hat[ok], 1)[0]), mae=float(np.abs(mu_hat[ok] - mu_true[ok]).mean()))
