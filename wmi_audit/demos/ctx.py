"""Shared context for the demos: data, saved models, cached encodings, probes, timers."""
import os, sys, time, json, contextlib
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from wmi_audit import pushball as PB, probes as PR, adapters  # noqa: E402

torch.set_num_threads(int(os.environ.get('THREADS', 2)))
OUT = os.environ.get('WMI_OUT', os.path.join(ROOT, 'out'))
os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2]
T0, KT, TAU, DT, NTR = 24, 16, 0.02, PB.DT, 1500
_DATA = None
TIMES = {}          # technique -> list of dicts (seconds, counts)


def data():
    global _DATA
    if _DATA is None:
        _DATA = PB.load_data()
    return _DATA


def train_sub():
    return {k: v[:NTR] for k, v in data()['train'].items()}


@contextlib.contextmanager
def timer(name, **counts):
    """Wall-clock and process CPU time (CPU time is robust to other jobs sharing the machine), plus 1-min load average."""
    t, c = time.time(), time.process_time(); yield
    TIMES.setdefault(name, []).append(dict(seconds=time.time() - t, cpu_seconds=time.process_time() - c, threads=torch.get_num_threads(),
                                           loadavg_1min=os.getloadavg()[0], **counts))


def obs_for(d, variant, split):
    return d['obs'] if variant is None else PB.planted_obs(d, variant, split)


def model(seed, kind='trained', variant=None):
    return PB.load_model(kind, seed, variant)


def encode(m, d, variant=None, split='test'):
    with torch.no_grad():
        return m.filter(PB.to_t(obs_for(d, variant, split)), PB.to_t(d['mask']), PB.to_t(d['actions'])).numpy()


def imag(m, h, acts):
    with torch.no_grad():
        return m.imagine(PB.to_t(h), PB.to_t(acts)).numpy()


def dec(m, H):
    with torch.no_grad():
        return m.dec(PB.to_t(H)).numpy()


def tmask(d, t_min=8):
    m = np.zeros(d['mask'].shape); m[:, t_min:] = 1; return m


class LegacyRidge:
    """The v4 probe (experiments/code/analysis.py Ridge): penalty chosen on a random 20% *row* split.
    Kept only to reproduce v4 numbers exactly; the package default is wmi_audit.probes.RidgeProbe (episode split)."""
    def fit(self, X, Y, alphas=PR.ALPHAS, rng=None):
        rng = rng or np.random.default_rng(0)
        n = len(X); perm = rng.permutation(n); va, tr = perm[: n // 5], perm[n // 5:]
        self.W = np.zeros((X.shape[1], Y.shape[1])); self.b = np.zeros(Y.shape[1]); self.alpha = []
        for j in range(Y.shape[1]):
            best = None
            for a in alphas:
                w, b = PR.ridge_solve(X[tr], Y[tr, j], a)
                s = 1 - ((Y[va, j] - X[va] @ w - b) ** 2).sum() / ((Y[va, j] - Y[va, j].mean()) ** 2).sum()
                if best is None or s > best[0]: best = (s, a)
            self.W[:, j], self.b[j] = PR.ridge_solve(X, Y[:, j], best[1]); self.alpha.append(best[1])
        return self

    def predict(self, X):
        return X @ self.W + self.b


def flat(A, t_min=8):
    return A[:, t_min:].reshape(-1, A.shape[-1])


def save_json(obj, name):
    def conv(o):
        if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [conv(v) for v in o]
        if isinstance(o, np.ndarray): return conv(o.tolist())
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.bool_,)): return bool(o)
        if isinstance(o, float) and not np.isfinite(o): return None
        return o
    json.dump(conv(obj), open(os.path.join(OUT, name), 'w'), indent=1)
    json.dump(conv(TIMES), open(os.path.join(OUT, 'timings_' + name), 'w'), indent=1)
