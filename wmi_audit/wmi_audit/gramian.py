"""Lever: readout controllability Gramian over a K-step imagined window, batched over starts.

G = sum_j J_j J_j^T with J_j = d readout(z_K) / d a_j. The Gramian of a *fixed* readout with respect to actions is
invariant to any invertible reparametrisation of the latent (when the readout is transported with it), so no
whitening is needed here. For stochastic / categorical latents differentiate through the prior mean, or use
finite differences with common random numbers (fd_gramian).
"""
import numpy as np
import torch
from torch.func import jacrev, vmap


def readout_gramian(step, readout, z0, acts, scale=None):
    """step(z (d,), a (da,)) -> z, readout(z (d,)) -> (dy,); z0 (n, d), acts (n, K, da) torch tensors.
    Returns per-start Jacobians J (n, dy, K, da) and the mean Gramian (dy, dy), optionally divided by
    scale_i scale_j (e.g. each variable's standard deviation)."""
    def f(z, a):
        for k in range(a.shape[0]):
            z = step(z, a[k])
        return readout(z)
    J = vmap(jacrev(f, argnums=1))(z0, acts)                 # (n, dy, K, da)
    G = torch.einsum('nikd,njkd->nij', J, J).mean(0).detach().numpy()
    if scale is not None:
        s = np.asarray(scale, float); G = G / np.outer(s, s)
    return J.detach().numpy(), G


def fd_gramian(sim_final, s0, acts, eps=1e-3, scale=None):
    """Finite-difference Gramian of a (numpy) world: sim_final(s0 (n,ds), acts (n,K,da)) -> readout (n, dy)."""
    n, K, da = acts.shape; ref = sim_final(s0, acts); dy = ref.shape[1]
    J = np.zeros((n, dy, K, da))
    for k in range(K):
        for c in range(da):
            a1 = acts.copy(); a1[:, k, c] += eps
            J[:, :, k, c] = (sim_final(s0, a1) - ref) / eps
    G = np.einsum('nikd,njkd->nij', J, J).mean(0)
    if scale is not None:
        s = np.asarray(scale, float); G = G / np.outer(s, s)
    return J, G


def per_start_diag(J, scale=None):
    """Per-start Gramian diagonals (n, dy): used for bootstrap intervals over starts/episodes."""
    d = np.einsum('nikd,nikd->ni', J, J)
    if scale is not None: d = d / np.asarray(scale, float) ** 2
    return d
