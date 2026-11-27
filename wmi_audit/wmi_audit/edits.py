"""Intervention: joint (move-one, hold-the-others) edits, matched random controls, support filter, agreement.

All functions are per-sample: z is (N, d), delta is (k,) or (N, k).
"""
import numpy as np


def joint_edit_direction(W, delta, Sigma=None):
    """Minimal-norm latent change dz with dz @ W = delta (W: (d, k) readout weights of the k held/edited variables).
    Sigma=None: Euclidean minimal norm,     dz = delta (W^T W)^-1 W^T.
    Sigma given: Mahalanobis minimal norm,  dz = delta (W^T Sigma W)^-1 W^T Sigma  (= minimal norm in whitened
    coordinates, mapped back). Use the latent covariance of encoded states: edits then stay closer to support."""
    delta = np.atleast_2d(delta)
    M = W if Sigma is None else Sigma @ W
    return delta @ np.linalg.solve(W.T @ M, M.T)


def joint_edit(z, W, delta, Sigma=None):
    return z + joint_edit_direction(W, delta, Sigma)


def mahalanobis_norm(dz, Sigma):
    dz = np.atleast_2d(dz)
    return np.sqrt(np.einsum('nd,nd->n', dz, np.linalg.solve(Sigma, dz.T).T))


def random_control(dz, rng, Sigma=None):
    """One random direction per sample, with the *same per-sample norm* as dz (Euclidean, or Mahalanobis if Sigma).
    Directions are isotropic in the whitened space when Sigma is given."""
    dz = np.atleast_2d(dz); N, d = dz.shape
    g = rng.normal(size=(N, d))
    if Sigma is None:
        return g * (np.linalg.norm(dz, axis=1) / np.linalg.norm(g, axis=1))[:, None]
    L = np.linalg.cholesky(Sigma + 1e-9 * np.trace(Sigma) / d * np.eye(d))
    r = g @ L.T                                        # covariance Sigma
    return r * (mahalanobis_norm(dz, Sigma) / mahalanobis_norm(r, Sigma))[:, None]


class SupportFilter:
    """Per-sample support test: whitened-PCA Mahalanobis distance and k-NN distance against a bank of encoded
    latents. Thresholds are the `q` quantile of the same statistics on a held-out part of the bank, so about
    (1 - q) of real latents are flagged by construction."""
    def fit(self, bank, rng, var_keep=0.999, k=10, q=0.99, n_ref=20000):
        bank = np.asarray(bank, float)
        idx = rng.permutation(len(bank)); ref, cal = bank[idx[:min(n_ref, len(bank) // 2)]], bank[idx[len(bank) // 2:][:2000]]
        self.m = ref.mean(0); U, s, Vt = np.linalg.svd(ref - self.m, full_matrices=False)
        ev = s ** 2 / (len(ref) - 1); keep = np.searchsorted(np.cumsum(ev) / ev.sum(), var_keep) + 1
        self.P = Vt[:keep].T / np.sqrt(ev[:keep]); self.n_comp = int(keep); self.k = k
        self.ref_w = (ref - self.m) @ self.P
        d_m, d_k = self._stats(cal)
        self.th_m, self.th_k = np.quantile(d_m, q), np.quantile(d_k, q)
        return self

    def _stats(self, Z):
        Zw = (np.asarray(Z) - self.m) @ self.P
        d_m = np.linalg.norm(Zw, axis=1)
        d_k = np.empty(len(Zw)); rn = (self.ref_w ** 2).sum(1)
        for i in range(0, len(Zw), 256):                    # |a-b|^2 = |a|^2 + |b|^2 - 2ab, in blocks (memory-safe)
            B = Zw[i:i + 256]; D = (B ** 2).sum(1)[:, None] + rn[None] - 2 * B @ self.ref_w.T
            d_k[i:i + 256] = np.sqrt(np.maximum(np.partition(D, self.k - 1, 1)[:, self.k - 1], 0))
        return d_m, d_k

    def __call__(self, Z):
        """Boolean per row: inside support by both statistics."""
        d_m, d_k = self._stats(Z)
        return (d_m <= self.th_m) & (d_k <= self.th_k)


def agreement_by_k(dp_model, dp_world, tau):
    """Per-horizon agreement on informative pairs. dp_*: (N, K, D) effects of an edit on predictions / world.
    agreement_k = 1 - sum_inf |dp_model - dp_world|^2 / sum_inf |dp_world|^2, inf = |dp_world_k| > tau;
    slope_k = <dp_model, dp_world> / |dp_world|^2 on the same pairs."""
    inf = np.linalg.norm(dp_world, axis=-1) > tau          # (N, K)
    K = dp_world.shape[1]; ag, sl, fr = np.full(K, np.nan), np.full(K, np.nan), inf.mean(0)
    for k in range(K):
        m = inf[:, k]
        if m.sum() == 0: continue
        dw, dm = dp_world[m, k], dp_model[m, k]
        ag[k] = 1 - ((dm - dw) ** 2).sum() / (dw ** 2).sum(); sl[k] = (dm * dw).sum() / (dw ** 2).sum()
    return dict(agreement=ag, slope=sl, informative_frac=fr)
