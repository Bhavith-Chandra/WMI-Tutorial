"""State: ridge probes with episode-split penalty selection, optional whitening, and controls.

Arrays are episode-major: features (N_ep, T, d), labels (N_ep, T, k), row mask (N_ep, T). Penalty selection uses
GroupKFold over episodes, so adjacent (nearly identical) time steps of one episode never sit on both sides of a split.
"""
import numpy as np
from sklearn.model_selection import GroupKFold
from .stats import weighted_r2, episode_bootstrap

ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


def _flatten(X, Y, mask):
    """(N,T,d),(N,T,k),(N,T) -> rows, labels, episode id per row."""
    N, T = mask.shape
    ep = np.repeat(np.arange(N)[:, None], T, 1)
    sel = mask.astype(bool)
    return X[sel], Y[sel], ep[sel]


class Whitener:
    """z -> (z - m) Sigma^{-1/2} (symmetric root, eigenvalue floor). Fit on a reference bank of latents."""
    def fit(self, Z, floor=1e-6):
        Z = np.asarray(Z, float).reshape(-1, np.shape(Z)[-1])
        self.m = Z.mean(0); self.Sigma = np.cov(Z.T)
        ev, V = np.linalg.eigh(self.Sigma); ev = np.maximum(ev, floor * ev.max())
        self.Wh = V @ np.diag(ev ** -0.5) @ V.T; self.Wh_inv = V @ np.diag(ev ** 0.5) @ V.T
        return self

    def __call__(self, Z):
        return (np.asarray(Z) - self.m) @ self.Wh


_CACHE = {}


def ridge_solve(X, y, alpha, cache=False):
    """Affine ridge on standardised columns; returns raw-coordinate weights and intercept. y may be (n,) or (n, k).
    cache=True reuses the Gram matrix of the previous call on the same X (used when sweeping alpha)."""
    if cache and _CACHE.get('id') == (id(X), X.shape):
        mx, sx, ZZ, n = _CACHE['v']
    else:
        mx, sx = X.mean(0), X.std(0) + 1e-8; Z = (X - mx) / sx; ZZ = Z.T @ Z; n = len(X)
        _CACHE['id'] = (id(X), X.shape); _CACHE['v'] = (mx, sx, ZZ, n)
    my = y.mean(0)
    Zy = ((X - mx) / sx).T @ (y - my)
    w = np.linalg.solve(ZZ + alpha * n * np.eye(ZZ.shape[0]), Zy)
    w_raw = w / sx[:, None] if w.ndim == 2 else w / sx
    return w_raw, my - mx @ w_raw


class RidgeProbe:
    """Ridge probe y = z W + b. alpha chosen per target by GroupKFold over episodes.
    whiten=True fits in whitened coordinates (Sigma^{-1/2}), which makes the probe invariant to any invertible
    linear reparametrisation of the latent; the returned W, b act on raw latents."""
    def __init__(self, alphas=ALPHAS, n_splits=5, whiten=False):
        self.alphas, self.n_splits, self.whiten = alphas, n_splits, whiten

    def fit_rows(self, X, Y, groups):
        Y = Y.reshape(len(Y), -1)
        if self.whiten:
            self.wh = Whitener().fit(X); Xf = self.wh(X)
        else:
            self.wh = None; Xf = X
        gkf = GroupKFold(n_splits=min(self.n_splits, len(np.unique(groups))))
        scores = np.zeros((len(self.alphas), Y.shape[1]))
        for tr, va in gkf.split(Xf, Y, groups):              # one Gram matrix per fold, all alphas and targets at once
            Xtr, Ytr = Xf[tr], Y[tr]                          # i = 0 always refreshes the cache, so it is never stale
            for i, a in enumerate(self.alphas):
                w_, b_ = ridge_solve(Xtr, Ytr, a, cache=(i > 0))
                scores[i] += weighted_r2(Y[va], Xf[va] @ w_ + b_)
        best = scores.argmax(0); self.alpha = [self.alphas[i] for i in best]
        W = np.zeros((Xf.shape[1], Y.shape[1])); b = np.zeros(Y.shape[1])
        for i in np.unique(best):
            cols = np.where(best == i)[0]
            W[:, cols], b[cols] = ridge_solve(Xf, Y[:, cols], self.alphas[i])
        if self.wh is not None:                        # map back to raw latent coordinates
            b = b - self.wh.m @ self.wh.Wh @ W; W = self.wh.Wh @ W
        self.W, self.b = W, b
        return self

    def fit(self, X, Y, mask):
        Xr, Yr, g = _flatten(X, Y, mask)
        return self.fit_rows(Xr, Yr, g)

    def predict(self, X):
        return X @ self.W + self.b


def episode_shuffle(Y, rng):
    """Shuffled-label control: every episode receives the whole label sequence of another episode."""
    return Y[rng.permutation(len(Y))]


def probe_with_controls(feats, Y_tr, Y_te, mask_tr, mask_te, trained='trained', n_shuffle=1, rng=None,
                        whiten=False, B=500):
    """Fit the same probe class on every feature set; report R^2 per target, the margin of `trained` over the
    strongest control (and which control binds), a shuffled-label control and episode-bootstrap intervals.

    feats: {name: (X_train (N,T,d), X_test (N,T,d))}; Y_*: (N,T,k) labels; mask_*: (N,T) rows to use.
    """
    rng = rng or np.random.default_rng(0)
    out = {'r2': {}, 'pred': {}}
    _, Yte_r, g_te = _flatten(Y_te[..., :1], Y_te, mask_te)
    for name, (Xtr, Xte) in feats.items():
        p = RidgeProbe(whiten=whiten).fit(Xtr, Y_tr, mask_tr)
        P = p.predict(Xte[mask_te.astype(bool)])
        out['r2'][name] = weighted_r2(Yte_r, P).tolist(); out['pred'][name] = P
        if name == trained: out['probe'] = p
    # shuffled-label control on the trained features (labels permuted across episodes in both splits)
    Xtr, Xte = feats[trained]; sh = []
    for _ in range(n_shuffle):
        p = RidgeProbe(whiten=whiten).fit(Xtr, episode_shuffle(Y_tr, rng), mask_tr)
        Ysh = episode_shuffle(Y_te, rng)[mask_te.astype(bool)]
        sh.append(weighted_r2(Ysh, p.predict(Xte[mask_te.astype(bool)])))
    out['r2']['shuffled_labels'] = np.mean(sh, 0).tolist()
    controls = [c for c in feats if c != trained]
    r2 = {c: np.array(out['r2'][c]) for c in out['r2']}
    if controls:
        best = np.max([r2[c] for c in controls], 0)
        out['binding_control'] = [controls[int(i)] for i in np.argmax([r2[c] for c in controls], 0)]
        out['margin'] = (r2[trained] - best).tolist()
        # episode bootstrap of the margin (test episodes resampled, probes fixed)
        uniq, inv = np.unique(g_te, return_inverse=True)
        preds = {c: out['pred'][c] for c in feats}

        def stat(w):
            ww = w[inv]
            sc = {c: weighted_r2(Yte_r, preds[c], ww) for c in feats}
            return sc[trained] - np.max([sc[c] for c in controls], 0)
        lo, hi = episode_bootstrap(stat, len(uniq), rng, B=B)
        out['margin_ci95'] = [lo.tolist(), hi.tolist()]
    del out['pred']
    return out
