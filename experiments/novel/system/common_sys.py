"""Shared loaders for the Group-B scripts (read-only use of the existing models and data)."""
import sys, os
sys.path.insert(0, 'wmi_audit')
sys.path.insert(0, 'experiments/code')
import numpy as np, torch
import common as C
from wmi_audit.novel import system_realization as R, system_frequency as F, system_conservation as Cn

OUT = 'experiments/out'
NEW = f'{OUT}/novel_system_models'
DT = C.DT
torch.set_num_threads(int(os.environ.get('THREADS', 2)))

_z = np.load(f'{OUT}/data.npz'); DATA = {k: _z[k] for k in _z.files}
def split(s): return {k[len(s) + 1:]: DATA[k] for k in DATA if k.startswith(s + '_')}


def load(path):
    m = C.WorldModel(S=5.0); m.load_state_dict(torch.load(path)); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m


def model_paths():
    P = {}
    for s in [0, 1, 2]:
        P[f'trained_s{s}'] = f'{OUT}/model_trained_s{s}.pt'; P[f'untrained_s{s}'] = f'{OUT}/model_untrained_s{s}.pt'
    for tag in ['white', 'span40']:
        if os.path.exists(f'{NEW}/model_{tag}_s0.pt'): P[f'{tag}_s0'] = f'{NEW}/model_{tag}_s0.pt'
    return P


def wall_dist(p): return np.minimum(np.minimum(p[..., 0], 1 - p[..., 0]), np.minimum(p[..., 1], 1 - p[..., 1]))


@torch.no_grad()
def filtered(m, ep, idx, T0):
    return m.filter(C.to_t(ep['obs'][idx, :T0 + 1]), C.to_t(ep['mask'][idx, :T0 + 1]), C.to_t(ep['actions'][idx, :T0 + 1]))[:, -1]


def step_t(m): return lambda h, a: m.F(h, a)
def read_t(m): return lambda h: m.dec(h)


def boot_stat(x, fn=np.median, B=1000, seed=0):
    """Episode bootstrap of a statistic of per-start values x (N,) -> (value, lo, hi)."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0: return [np.nan] * 3
    rng = np.random.default_rng(seed)
    b = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return [float(fn(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def two_level(xs, fn=np.median, B=2000, seed=0):
    """Across-seed headline: mean over seeds of fn(per-seed values); interval from a two-level bootstrap
    (resample seeds, then episodes within each resampled seed)."""
    xs = [np.asarray(x, float)[np.isfinite(x)] for x in xs]
    rng = np.random.default_rng(seed); S = len(xs)
    val = float(np.mean([fn(x) for x in xs])); b = []
    for _ in range(B):
        ss = rng.integers(0, S, S)
        b.append(np.mean([fn(xs[s][rng.integers(0, len(xs[s]), len(xs[s]))]) for s in ss]))
    return [val, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def _wmedian(xs, w):
    """Weighted median of pre-sorted xs with weights w (vectorised over rows of w)."""
    c = np.cumsum(w, axis=-1); half = c[..., -1:] / 2.0
    return xs[np.argmax(c >= half, axis=-1)]


def boot_cluster(x, groups, fn=np.median, B=1000, seed=0):
    """Cluster (episode) bootstrap of fn over rows x with episode ids `groups`. Fast path for medians and means
    (resampling = integer multiplicity weights per episode)."""
    x = np.asarray(x, float); g = np.asarray(groups); good = np.isfinite(x); x, g = x[good], g[good]
    if len(x) == 0: return [np.nan] * 3
    ug, inv = np.unique(g, return_inverse=True); rng = np.random.default_rng(seed)
    Wc = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)) for _ in range(B)])   # (B, n_clusters)
    W = Wc[:, inv].astype(float)
    if fn in (np.median, np.nanmedian):
        o = np.argsort(x); b = _wmedian(x[o], W[:, o])
    elif fn in (np.mean, np.nanmean):
        b = (W * x).sum(1) / W.sum(1)
    else:
        rows = [np.where(inv == i)[0] for i in range(len(ug))]
        b = np.array([fn(np.repeat(x, W[i].astype(int))) for i in range(B)])
    return [float(fn(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def two_level_cluster(xs, gs, fn=np.median, B=1000, seed=0):
    rng = np.random.default_rng(seed); S = len(xs)
    prep = []
    for x, g in zip(xs, gs):
        x = np.asarray(x, float); g = np.asarray(g); ok = np.isfinite(x); x, g = x[ok], g[ok]
        ug, inv = np.unique(g, return_inverse=True); prep.append((x, [np.where(inv == i)[0] for i in range(len(ug))]))
    val = float(np.mean([fn(x) for x, _ in prep])); b = []
    for _ in range(B):
        vals = []
        for s in rng.integers(0, S, S):
            x, rows = prep[s]; pick = rng.integers(0, len(rows), len(rows)); vals.append(fn(x[np.concatenate([rows[i] for i in pick])]))
        b.append(np.mean(vals))
    return [val, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def data_for(name, splitname):
    """Evaluation data matching a model's training occluder (y-band model -> y-band copy of the same episodes)."""
    if name.startswith('yband'):
        z = np.load(f'{NEW}/data_yband.npz'); return {k[len(splitname) + 1:]: z[k] for k in z.files if k.startswith(splitname + '_')}
    return split(splitname)


def model_paths_all():
    P = model_paths()
    if os.path.exists(f'{NEW}/model_yband_s1.pt'): P['yband_s1'] = f'{NEW}/model_yband_s1.pt'
    return P
