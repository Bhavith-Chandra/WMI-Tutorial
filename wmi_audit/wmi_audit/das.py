"""Intervention: interchange interventions with a learned orthogonal rotation (DAS), consistent indexing.

Indexing convention (used by recipe, loss and code alike):
    acts[:, k]  = action applied at step k,              k = 0 .. K_train
    y_cf[:, k]  = world observation after k+1 steps,     k = 0 .. K_train   (i.e. y^cf_{t+1} .. y^cf_{t+K_train+1})
so both arrays have K_train + 1 entries along axis 1, and loss term k compares decode(step^{k+1}(z*)) with y_cf[:, k].
"""
import numpy as np
import torch
from torch.nn.utils.parametrizations import orthogonal


class Rotation(torch.nn.Module):
    def __init__(self, d, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        lin = torch.nn.Linear(d, d, bias=False)
        with torch.no_grad(): lin.weight.copy_(torch.randn(d, d, generator=g) / d ** 0.5)
        self.lin = orthogonal(lin)

    @property
    def U(self):
        return self.lin.weight                       # (d, d), U U^T = I


def interchange(U, zb, zs, d_sub):
    """Copy the first d_sub rotated coordinates of the source into the base: U^T [ (U zs)_{:d}, (U zb)_{d:} ]."""
    yb, ys = zb @ U.T, zs @ U.T
    return torch.cat([ys[:, :d_sub], yb[:, d_sub:]], -1) @ U


def rollout(step, decode, z, acts):
    """Decoded predictions after 1..K steps; acts (n, K, da) -> (n, K, D)."""
    out = []
    for k in range(acts.shape[1]):
        z = step(z, acts[:, k]); out.append(decode(z))
    return torch.stack(out, 1)


def train_das(step, decode, zb, zs, acts, y_cf, d_sub, iters=400, lr=5e-3, batch=256, seed=0):
    """Fit the rotation on training pairs (all tensors; acts and y_cf have K_train + 1 entries on axis 1)."""
    assert acts.shape[1] == y_cf.shape[1], 'acts and y_cf must both have K_train + 1 entries'
    rot = Rotation(zb.shape[-1], seed); opt = torch.optim.Adam(rot.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed); losses = []
    for it in range(iters):
        idx = torch.randint(0, len(zb), (min(batch, len(zb)),), generator=g)
        z = interchange(rot.U, zb[idx], zs[idx], d_sub); loss = 0.0
        for k in range(acts.shape[1]):
            z = step(z, acts[idx, k])
            loss = loss + ((decode(z) - y_cf[idx, k]) ** 2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    return rot, losses


@torch.no_grad()
def iia(step, decode, rot, zb, zs, acts, y_cf, y_fact, d_sub, tau):
    """Interchange-intervention accuracy per horizon, with the no-intervention (null) and factual references,
    overall and on informative pairs (|y_cf - y_fact| > tau). acts/y_cf/y_fact: (n, K, .), K = eval horizon."""
    zi = interchange(rot.U, zb, zs, d_sub) if rot is not None else zb
    pred = rollout(step, decode, zi, acts); pred0 = rollout(step, decode, zb, acts)
    err = (pred - y_cf).norm(dim=-1).numpy(); err0 = (pred0 - y_cf).norm(dim=-1).numpy()
    errf = (pred0 - y_fact).norm(dim=-1).numpy()
    inf = (y_cf - y_fact).norm(dim=-1).numpy() > tau

    def on(e):
        return np.array([(e[inf[:, k], k] < tau).mean() if inf[:, k].any() else np.nan for k in range(e.shape[1])])
    return dict(iia=(err < tau).mean(0), null=(err0 < tau).mean(0), factual=(errf < tau).mean(0),
                iia_inf=on(err), null_inf=on(err0), factual_inf=on(errf), informative_frac=inf.mean(0))


def train_das_restarts(step, decode, zb, zs, acts, y_cf, d_sub, n_restarts=4, **kw):
    """Fit from several random initialisations and keep the lowest final training loss. Restarts matter: a
    rotation can settle on a direction the decoder ignores (swapping it changes nothing), which is a local
    minimum of the interchange loss whenever the ignored directions have large variance. Report restart spread."""
    fits = [train_das(step, decode, zb, zs, acts, y_cf, d_sub, seed=s, **kw) for s in range(n_restarts)]
    final = [float(np.mean(l[-20:])) for _, l in fits]
    best = int(np.argmin(final))
    return fits[best][0], dict(final_losses=final, best=best)
