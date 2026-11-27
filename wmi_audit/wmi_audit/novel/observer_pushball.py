"""PushBall adapters for the ideal-observer audits: run a GRU world model, build rows, run the three audits
against the SMC Bayes filter (novel.observer_smc), and the orthogonality-test protocols used to resolve the
track-1 / track-2 disagreement."""
import numpy as np
import torch

from wmi_audit import pushball as P
from . import observer_core as OC

VARS = ['x', 'y', 'u', 'w', 'mu']
T_MIN = 8


@torch.no_grad()
def run_model(m, d):
    """Filtered latents h_t, priors hp_t = F(h_{t-1}, a_{t-1}) (hp_0 = nan), own prediction D(hp_t) of o_t."""
    obs, mask, acts = P.to_t(d['obs']), P.to_t(d['mask']), P.to_t(d['actions'])
    h = m.filter(obs, mask, acts); N, T, H = h.shape
    hp = m.F(h[:, :-1].reshape(-1, H), acts[:, :-1].reshape(-1, 2)).reshape(N, T - 1, H)
    hp = torch.cat([torch.full_like(h[:, :1], float('nan')), hp], 1)
    pred = m.dec(hp.reshape(-1, H)).reshape(N, T, 2)
    return h.numpy().astype(np.float64), hp.numpy().astype(np.float64), pred.numpy().astype(np.float64)


def ep_grid(N, T):
    return np.repeat(np.arange(N)[:, None], T, 1), np.repeat(np.arange(T)[None], N, 0)


# ----------------------------------------------------------------------------- method 1
def sufficiency_rows(h, d, B, t_min=T_MIN, knn=False, seed=0):
    """Rows t >= t_min. Returns dict of row arrays + out-of-fold predictions for the bootstrap."""
    N, T = d['mask'].shape; ep, tt = ep_grid(N, T); sel = tt >= t_min
    Z, V, Mb, g = h[sel], d['states'][sel], B['post_m'][sel], ep[sel]
    vis = (d['mask'] < 0.5)[sel]
    out = dict(groups=g, v=V, m=Mb, vis=vis,
               v_hat=OC.crossfit_ridge(Z, V, g, seed=seed), m_hat=OC.crossfit_ridge(Z, Mb, g, seed=seed))
    if knn:
        out['m_hat_knn'] = OC.crossfit_knn(Z, Mb, g, seed=seed)
    return out


# ----------------------------------------------------------------------------- method 2
def gain_rows(h, hp, d, t_min=T_MIN, seed=0):
    """Readout probe g fitted (cross-fitted by episode) on encoded and imagined states together, target s_t.
    Rows: visible t >= t_min. Returns posterior/prior readouts, truth, innovation e = o_t - g_xy(hp_t)."""
    N, T = d['mask'].shape; ep, tt = ep_grid(N, T)
    rows = (tt >= t_min) & (d['mask'] < 0.5)
    g = ep[rows]
    Zs = np.concatenate([h[rows], hp[rows]]); Ys = np.concatenate([d['states'][rows]] * 2); gs = np.concatenate([g, g])
    pr = OC.crossfit_ridge(Zs, Ys, gs, seed=seed); n = rows.sum()
    post, prior = pr[:n], pr[n:]
    return dict(groups=g, post=post, prior=prior, truth=d['states'][rows], e=d['obs'][rows] - prior[:, :2])


def gain_table(post, prior, truth, e, w=None):
    """Gain audit for each variable; regressor = innovation (x,y,u,w) or innovation x prior velocity (mu)."""
    res = {}
    for j, v in enumerate(VARS):
        X = e if j < 4 else np.c_[e[:, 0] * prior[:, 2], e[:, 1] * prior[:, 3]]
        res[v] = OC.gain_audit(post[:, j], prior[:, j], truth[:, j], X, w)
    return res


def bayes_gain_rows(d, B, t_min=T_MIN):
    N, T = d['mask'].shape; ep, tt = ep_grid(N, T)
    rows = (tt >= t_min) & (d['mask'] < 0.5)
    return dict(groups=ep[rows], post=B['post_m'][rows], prior=B['pred_m'][rows], truth=d['states'][rows],
                e=d['obs'][rows] - B['pred_m'][rows][:, :2])


# ----------------------------------------------------------------------------- method 3
def strata(d, B, t_min=T_MIN, band_margin=0.08):
    """Row masks (N,T). 'clear': fixed by the history up to t-1 (o_{t-1} visible and the Bayes one-step
    prediction of x farther than band_margin from the occluder centre), intersected with o_t visible (which the
    clearance makes near-certain). 'visible': o_t visible (track-2 selection; depends on time-t data).
    'first_visible': o_{t-1} occluded, o_t visible (descriptive)."""
    N, T = d['mask'].shape; tt = ep_grid(N, T)[1]
    vis = d['mask'] < 0.5; pv = np.zeros_like(vis); pv[:, 1:] = vis[:, :-1]
    base = tt >= t_min
    clear_prev = base & pv & (np.abs(B['pred_m'][..., 0] - 0.5) > band_margin)
    return dict(clear=clear_prev & vis, clear_prev_only=clear_prev, visible=base & vis,
                first_visible=base & vis & ~pv)


def innovation_rows(hp, pred, d, B, mask_rows, seed=0):
    """Own residual r = o_t - D(hp_t), refit residual (ridge of o_t on [hp_t, D(hp_t)], cross-fitted by episode),
    Bayes innovation e = o_t - E[o_t | history_{t-1}], on rows mask_rows (N,T)."""
    N, T = d['mask'].shape; ep, _ = ep_grid(N, T)
    g = ep[mask_rows]; o = d['obs'][mask_rows]
    Xr = np.c_[hp[mask_rows], pred[mask_rows]]
    refit = OC.crossfit_ridge(Xr, o, g, seed=seed)
    return dict(groups=g, r_own=o - pred[mask_rows], r_refit=o - refit, e=o - B['pred_m'][mask_rows][:, :2])


# ----------------------------------------------------------------------------- orthogonality protocols
def lagged(A, L, valid=None):
    """(N,T,F) -> (N,T,F*L) with block j = A_{t-j} (j = 1..L), zero where t-j < 0 or not valid."""
    N, T, F = A.shape; out = np.zeros((N, T, F * L))
    Av = A if valid is None else A * valid[..., None]
    for j in range(1, L + 1):
        out[:, j:, (j - 1) * F:j * F] = Av[:, :T - j]
    return out


def features_track2(d, L=8):
    """Track-2 features of history_{t-1}: raw window [obs (zeroed when occluded), mask, action] at t-1..t-L."""
    W = np.concatenate([d['obs'], d['mask'][..., None], d['actions']], -1)
    return lagged(W, L)


def features_track1(d, resid, L=5, rho=0.9):
    """Track-1 features of history_{t-1}: own lagged residuals r_{t-1..t-L} (zero when invisible) with visibility
    indicators, finite-difference observed velocity o_{t-1} - o_{t-2}, prewhitened actions a_{t-j} - rho a_{t-j-1}
    (j = 1..L), distance of o_{t-1} to the four walls."""
    vis = (d['mask'] < 0.5).astype(float)
    r = np.nan_to_num(resid) * vis[..., None]
    lr = lagged(r, L); lv = lagged(vis[..., None], L)
    o = d['obs']; fd = np.zeros_like(o); fd[:, 2:] = (o[:, 1:-1] - o[:, :-2]) * (vis[:, 1:-1] * vis[:, :-2])[..., None]
    a = d['actions']; aw = a.copy(); aw[:, 1:] = a[:, 1:] - rho * a[:, :-1]
    law = lagged(aw, L)
    wall = np.zeros(o.shape[:2] + (4,)); wall[:, 1:] = np.concatenate([o[:, :-1], 1 - o[:, :-1]], -1) * vis[:, :-1, None]
    return np.concatenate([lr, lv, fd, law, wall], -1)
