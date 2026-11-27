"""Spring-ball linear-Gaussian world: the test oracle with exact answers (paper_v3/tools/lgcore.py conventions).

World: s = (q, p), s' = A s + B a + w, w ~ N(0, Q); observe o = q + v, v ~ N(0, sv^2).
A = [[1 - kappa h^2, h (1 - mu h)], [-kappa h, 1 - mu h]], B = [h^2, h]^T, Q = sw^2 [[h^2, h], [h, 1]].
"Model": the exact Kalman filter, with its state written in arbitrary latent coordinates z = M s_hat (+ optional
nuisance coordinates that the model carries but that do not affect predictions). Every audit quantity then has a
closed form (Gramian, innovation covariance, probe R^2 from the steady-state covariances).
"""
import numpy as np
import torch
from scipy.linalg import solve_discrete_lyapunov as dlyap, solve_discrete_are as dare

H_STEP = 0.1


def A_of(mu=1.0, kappa=1.0, h=H_STEP):
    return np.array([[1 - kappa * h * h, h * (1 - mu * h)], [-kappa * h, 1 - mu * h]])


def B_of(h=H_STEP):
    return np.array([[h * h], [h]])


def Q_of(sw=0.1, h=H_STEP):
    return sw ** 2 * np.array([[h * h, h], [h, 1.0]])


C_OBS = np.array([[1.0, 0.0]])


def steady_state(A, Q, R):
    """Stationary state covariance Ss, steady-state prior P, posterior S, gain K."""
    Ss = dlyap(A, Q); P = dare(A.T, C_OBS.T, Q, R)
    K = P @ C_OBS.T @ np.linalg.inv(C_OBS @ P @ C_OBS.T + R); S = (np.eye(2) - K @ C_OBS) @ P
    return Ss, P, S, K


def exact_gramian(A, B, K):
    return sum(np.linalg.matrix_power(A, j) @ B @ B.T @ np.linalg.matrix_power(A, j).T for j in range(K))


class SpringBall:
    def __init__(self, mu=1.0, kappa=1.0, sw=0.1, sv=0.02, h=H_STEP, n_nuisance=0, M=None, seed=0):
        self.A, self.B, self.Q, self.R = A_of(mu, kappa, h), B_of(h), Q_of(sw, h), np.array([[sv ** 2]])
        self.h, self.sv = h, sv
        self.Ss, self.P, self.S, self.K = steady_state(self.A, self.Q, self.R)
        rng = np.random.default_rng(seed); d = 2 + n_nuisance; self.d = d
        self.M = np.eye(d) if M is None else M                      # latent z = M [s_hat; nuisance]
        self.Minv = np.linalg.inv(self.M)
        self.Anuis = np.diag(rng.uniform(0.3, 0.8, n_nuisance)) if n_nuisance else np.zeros((0, 0))
        Ae = np.zeros((d, d)); Ae[:2, :2] = self.A; Ae[2:, 2:] = self.Anuis
        Be = np.zeros((d, 1)); Be[:2] = self.B
        self.Az = self.M @ Ae @ self.Minv; self.Bz = self.M @ Be   # latent transition (prior mean)
        self.Cz = np.c_[C_OBS, np.zeros((1, n_nuisance))] @ self.Minv
        self.n_nuis = n_nuisance

    # ---- world ----
    def simulate(self, n, T, rng, act_std=0.0):
        s = rng.multivariate_normal(np.zeros(2), self.Ss, n); S, O, Aa = [], [], []
        acts = rng.normal(0, act_std, (n, T, 1)) if act_std > 0 else np.zeros((n, T, 1))
        for t in range(T):
            S.append(s); O.append(s[:, :1] + rng.normal(0, self.sv, (n, 1)))
            s = s @ self.A.T + acts[:, t] @ self.B.T + rng.multivariate_normal(np.zeros(2), self.Q, n)
        return np.stack(S, 1), np.stack(O, 1), acts

    # ---- model (exact steady-state Kalman filter in latent coordinates) ----
    def encode(self, obs, acts, rng=None):
        """Posterior means in latent coordinates, (N, T, d). Nuisance coordinates are i.i.d. AR(1) noise."""
        n, T, _ = obs.shape; s = np.zeros((n, 2)); nu = np.zeros((n, self.n_nuis)); out = []
        rng = rng or np.random.default_rng(1)
        for t in range(T):
            prior = s if t == 0 else s @ self.A.T + acts[:, t - 1] @ self.B.T
            s = prior + (obs[:, t] - prior @ C_OBS.T) @ self.K.T
            if self.n_nuis: nu = nu @ self.Anuis.T + rng.normal(0, 1, nu.shape)
            out.append(np.c_[s, nu] @ self.M.T)
        return np.stack(out, 1)

    def prior_step(self, z, a):
        """Torch, works batched (n,d),(n,1) or unbatched (d,),(1,)."""
        Az = torch.as_tensor(self.Az, dtype=z.dtype); Bz = torch.as_tensor(self.Bz, dtype=z.dtype)
        return z @ Az.T + a @ Bz.T

    def decode(self, z):
        return z @ torch.as_tensor(self.Cz, dtype=z.dtype).T

    def readout_state(self):
        """Exact linear readout of (q, p) from latent z: s = z @ W."""
        return self.Minv[:2].T                                         # (d, 2)
