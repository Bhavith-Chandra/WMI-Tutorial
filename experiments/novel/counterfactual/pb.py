"""Shared PushBall helpers for Group C scripts (reuse the Case A models, data, probe and planner setup)."""
import os, sys
import numpy as np, torch
sys.path.insert(0, 'experiments/code')
sys.path.insert(0, 'wmi_audit')
import common as C, analysis as A
from train import load_data
from wmi_audit.novel import counterfactual_core as CC

PARTS = 'experiments/out/novel_counterfactual_parts'
T0 = A.T0
DT = C.DT


def setup(seed, n_probe=1500):
    data = load_data(); te, tr = data['test'], data['train']
    ms = A.load_models(seed)
    m = ms['trained']
    Htr = A.filt(m, {k: v[:n_probe] for k, v in tr.items()}); Hte = A.filt(m, te)
    probe = A.Ridge().fit(A.flat(Htr), A.flat(tr['states'][:n_probe]), rng=np.random.default_rng(0))
    return dict(data=data, te=te, tr=tr, m=m, u=ms['untrained'], Hte=Hte, probe=probe, W=probe.W,
                Lift=np.linalg.pinv(probe.W.T))


def tstep(s, a, mu=None):
    """Torch PushBall step identical to common.step_np. s (...,5)."""
    x, y, u, w, mu_s = s.unbind(-1)
    mu = mu_s if mu is None else mu
    d = 1 - mu * DT
    u = d * u + a[..., 0] * DT; w = d * w + a[..., 1] * DT; x = x + u * DT; y = y + w * DT
    for _ in range(3):
        lo, hi = x < 0, x > 1; x = torch.where(lo, -x, x); x = torch.where(hi, 2 - x, x); u = torch.where(lo | hi, -u, u)
        lo, hi = y < 0, y > 1; y = torch.where(lo, -y, y); y = torch.where(hi, 2 - y, y); w = torch.where(lo | hi, -w, w)
    return torch.stack([x, y, u, w, mu_s], -1)


def sim_final(s, a):
    for k in range(a.shape[-2]): s = tstep(s, a[..., k, :])
    return s


def model_final_pos(m, h, a):
    for k in range(a.shape[-2]): h = m.F(h, a[..., k, :])
    return m.dec(h)


def wall_dist(p):
    return np.minimum(np.minimum(p[..., 0], 1 - p[..., 0]), np.minimum(p[..., 1], 1 - p[..., 1]))


def boot(stat, n, seed=0, B=1000):
    lo, hi = CC.boot_ci(stat, n, np.random.default_rng(seed), B=B)
    return lo, hi


def summarize_seeds(per_seed_vals, per_seed_stat, ns, B=1000, seed=0):
    """per_seed_vals: list of point estimates; per_seed_stat: list of callables idx->value; returns dict with
    mean over seeds, per-seed values and a hierarchical-bootstrap 95% interval (seeds then episodes)."""
    lo, hi = CC.hier_boot_ci(per_seed_stat, ns, np.random.default_rng(seed), B=B)
    return dict(mean=float(np.mean(per_seed_vals)), per_seed=[float(v) for v in per_seed_vals], ci95=[float(lo), float(hi)])
