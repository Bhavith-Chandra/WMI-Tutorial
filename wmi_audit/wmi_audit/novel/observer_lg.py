"""Closed-form spring-ball (linear-Gaussian) oracle for the ideal-observer audits.

World (wmi_audit.oracle conventions, no actions): s_t = A s_{t-1} + w_t, w ~ N(0, Q); o_t = C s_t + v_t, v ~ N(0, R).
Bayes observer: steady-state Kalman filter, mean m_t, prior covariance P, posterior covariance S_f, gain K.
"Models": linear filters z_t = M z_{t-1} + N o_t. A model that is a Kalman-form filter with its own transition A'
and gain K' has M = (I - K'C) A', N = K', prior zhat_t = A' z_{t-1}, own prediction ohat_t = C A' z_{t-1}.

Every audit quantity is computed exactly from the stationary covariance of the stacked linear system
Y_t = [s_t, m_t, z_t, o_t, o_{t-1}, ..., o_{t-L+1}] (discrete Lyapunov equation); nothing is simulated.
"""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as dlyap

from wmi_audit.oracle import A_of, Q_of, C_OBS as C, steady_state


class LGWorld:
    def __init__(self, mu=1.0, sw=0.1, sv=0.02):
        self.A, self.Q, self.R = A_of(mu), Q_of(sw), np.array([[sv ** 2]])
        self.Ss, self.P, self.Sf, self.K = steady_state(self.A, self.Q, self.R)
        self.mu, self.sw, self.sv = mu, sw, sv

    # ------------------------------------------------------------------ model zoo
    def kalman_form(self, A_own, K_own):
        """(M, N, A_own) for the filter z = (I - K'C) A' z + K' o."""
        return (np.eye(2) - K_own @ C) @ A_own, K_own, A_own

    def zoo(self, seed=0):
        """Named models. Filters carry their own transition (third entry); other networks carry None."""
        A, Q, R, K = self.A, self.Q, self.R, self.K
        out = {'exact Kalman': self.kalman_form(A, K),
               'gain x0.3': self.kalman_form(A, 0.3 * K)}
        K3 = 3 * K; K3[0, 0] = min(K3[0, 0], 0.999); out['gain x3'] = self.kalman_form(A, K3)
        Aw = A_of(2.0); Kw = steady_state(Aw, Q, R)[3]; out['wrong friction (mu=2)'] = self.kalman_form(Aw, Kw)
        Kn = steady_state(A, Q, 100 * R)[3]; out['assumes 100x obs noise'] = self.kalman_form(A, Kn)
        rng = np.random.default_rng(seed)
        for d in (2, 8):
            Rm = np.linalg.qr(rng.normal(size=(d, d)))[0]; u = rng.normal(size=(d, 1))
            out[f'random RNN d={d}'] = (0.5 * Rm, u, None)
        M = np.zeros((2, 2)); M[1, 0] = 1; N = np.zeros((2, 1)); N[0, 0] = 1
        out['window L=2'] = (M, N, None)
        return out

    # ------------------------------------------------------------------ stationary covariance
    def joint(self, M, N, L=0):
        """Stationary covariance of Y = [s(2), m(2), z(d), o_t, ..., o_{t-L+1}] (L lagged observations)."""
        A, K = self.A, self.K; d = M.shape[0]; n = 4 + d + L
        Mk = (np.eye(2) - K @ C) @ A
        F = np.zeros((n, n)); G = np.zeros((n, 3))   # noise (w(2), v(1))
        F[0:2, 0:2] = A; G[0:2, 0:2] = np.eye(2)
        F[2:4, 0:2] = K @ C @ A; F[2:4, 2:4] = Mk; G[2:4, 0:2] = K @ C; G[2:4, 2:3] = K
        F[4:4 + d, 0:2] = N @ C @ A; F[4:4 + d, 4:4 + d] = M; G[4:4 + d, 0:2] = N @ C; G[4:4 + d, 2:3] = N
        if L:
            o0 = 4 + d
            F[o0, 0:2] = C @ A; G[o0, 0:2] = C; G[o0, 2] = 1.0
            for j in range(1, L):
                F[o0 + j, o0 + j - 1] = 1.0
        W = np.zeros((3, 3)); W[0:2, 0:2] = self.Q; W[2, 2] = self.R[0, 0]
        return dlyap(F, G @ W @ G.T)

    @staticmethod
    def r2_lin(X, ti, fi):
        Cff = X[np.ix_(fi, fi)]; Ctf = X[np.ix_(ti, fi)]
        return np.diag(Ctf @ np.linalg.pinv(Cff, rcond=1e-13) @ Ctf.T) / np.diag(X[np.ix_(ti, ti)])

    # ------------------------------------------------------------------ method 1
    def sufficiency(self, M, N):
        d = M.shape[0]; X = self.joint(M, N)
        si, mi, zi = [0, 1], [2, 3], list(range(4, 4 + d))
        R2B = 1 - np.diag(self.Sf) / np.diag(self.Ss)
        R2B_joint = 1 - np.diag(X[np.ix_(si, si)] - X[np.ix_(si, mi)] - X[np.ix_(mi, si)] + X[np.ix_(mi, mi)]) / np.diag(X[np.ix_(si, si)])
        r2v = self.r2_lin(X, si, zi); S = self.r2_lin(X, mi, zi)
        varm = np.diag(X[np.ix_(mi, mi)]); varv = np.diag(X[np.ix_(si, si)])
        ident = R2B - (1 - S) * varm / varv
        I = lambda r: -0.5 * np.log(np.clip(1 - r, 1e-300, None))
        return dict(bayes_r2=R2B, bayes_r2_from_joint=R2B_joint, r2_true=r2v, sufficiency=S, identity_pred=ident,
                    info_nats=I(r2v), bayes_nats=I(R2B), info_fraction=I(r2v) / I(R2B))

    # ------------------------------------------------------------------ method 2
    def gain(self, M, N, A_own):
        """Model gain K' versus K* = best linear correction of the model's OWN prior error given its innovation."""
        d = M.shape[0]; X = self.joint(M, N)
        Lm = np.zeros((2, 4 + d)); Lm[:, 0:2] = self.A; Lm[:, 4:6] = -A_own
        Peps = Lm @ X @ Lm.T + self.Q                         # Cov(s_t - A' z_{t-1})
        Kstar = Peps @ C.T @ np.linalg.inv(C @ Peps @ C.T + self.R)
        # posterior MSE of the model and of the best linear update of its own prior
        mse_model = np.diag((np.eye(2) - N @ C) @ Peps @ (np.eye(2) - N @ C).T + N @ self.R @ N.T)
        mse_best = np.diag((np.eye(2) - Kstar @ C) @ Peps)
        return dict(K_model=N[:, 0], K_oracle=Kstar[:, 0], ratio=N[:, 0] / Kstar[:, 0],
                    K_bayes=self.K[:, 0], post_mse_model=mse_model, post_mse_best_linear=mse_best)

    # ------------------------------------------------------------------ method 3
    def innovation(self, M, N, A_own=None, L=8):
        """Excess ratio X_own (own prediction C A' z_{t-1}) and X_refit (best linear prediction of o_t from z_{t-1}),
        the identity E r^2 = E e^2 + E(ohat_B - ohat)^2, and orthogonality R^2 of r_t on the L-window o_{t-1..t-L}
        versus on the whole past (= 1 - 1/X)."""
        d = M.shape[0]; X = self.joint(M, N, L=L); n = X.shape[0]
        A, Q, R = self.A, self.Q, self.R
        Ee2 = (C @ self.P @ C.T + R)[0, 0]
        zi = list(range(4, 4 + d)); wi = list(range(4 + d, 4 + d + L))
        noise = (C @ Q @ C.T + R)[0, 0]
        out = dict(bayes_innov_var=Ee2)
        # refit: best linear predictor of o_t from z_{t-1}; o_t = C A s_{t-1} + noise
        Csz = X[np.ix_([0, 1], zi)]; Czz = X[np.ix_(zi, zi)]
        Bz = Csz @ np.linalg.pinv(Czz, rcond=1e-13)          # E[s | z] = Bz z
        Lr = np.zeros((1, n)); Lr[0, 0:2] = (C @ A)[0]; Lr[0, 4:4 + d] = -(C @ A @ Bz)[0]
        out['refit'] = self._resid_stats(X, Lr, noise, Ee2, wi)
        if A_own is not None:
            Lo = np.zeros((1, n)); Lo[0, 0:2] = (C @ A)[0]; Lo[0, 4:6] = -(C @ A_own)[0]
            st = self._resid_stats(X, Lo, noise, Ee2, wi)
            Ld = np.zeros((1, n)); Ld[0, 2:4] = (C @ A)[0]; Ld[0, 4:6] = -(C @ A_own)[0]   # ohat_B - ohat_M
            st['pred_gap_ms'] = float((Ld @ X @ Ld.T)[0, 0])
            st['identity_rhs'] = float(Ee2 + st['pred_gap_ms'])
            out['own'] = st
        return out

    @staticmethod
    def _resid_stats(X, Lr, noise, Ee2, wi):
        Er2 = float((Lr @ X @ Lr.T)[0, 0]) + noise
        crw = (Lr @ X[:, wi])[0]; Cww = X[np.ix_(wi, wi)]
        r2w = float(crw @ np.linalg.solve(Cww, crw) / Er2)
        return dict(ms=Er2, excess_ratio=Er2 / Ee2, r2_full_past=1 - Ee2 / Er2, r2_window=r2w)

    # ------------------------------------------------------------------ "cannot certify" construction
    def blind_spot_predictor(self, L=8, c=1.0):
        """Predictor ohat' = ohat_B + c * xi_t with xi_t = o_{t-L-1} - Proj(o_{t-L-1} | o_{t-1..t-L}).
        Its residual r' = e - c xi is exactly orthogonal to the L-window, yet its excess ratio is
        1 + c^2 Var(xi) / E e^2 > 1. Returns window R^2 of r', the full-past R^2, and X."""
        M, N, _ = self.kalman_form(self.A, self.K)
        X = self.joint(M, N, L=L + 1); d = 2
        wi = list(range(4 + d, 4 + d + L + 1))              # o_t-lag register at time t-1: o_{t-1},...,o_{t-L-1}
        W, last = wi[:L], wi[L]
        Cww = X[np.ix_(W, W)]; b = np.linalg.solve(Cww, X[W, last])
        n = X.shape[0]; Lxi = np.zeros(n); Lxi[last] = 1.0; Lxi[W] -= b
        var_xi = float(Lxi @ X @ Lxi)
        Ee2 = (C @ self.P @ C.T + self.R)[0, 0]
        # r' = e - c xi, e independent of time-(t-1) variables
        Er2 = Ee2 + c ** 2 * var_xi
        cov_rw = -c * (Lxi @ X[:, W])
        r2w = float(cov_rw @ np.linalg.solve(Cww, cov_rw) / Er2)
        return dict(r2_window=r2w, r2_full_past=1 - Ee2 / Er2, excess_ratio=Er2 / Ee2, var_xi=var_xi)


def lg_report(world=None, L=8):
    """All spring-ball oracle numbers used in the chapter (plain python types)."""
    W = world or LGWorld(); out = {}
    for name, (M, N, Aown) in W.zoo().items():
        row = {k: np.asarray(v).tolist() for k, v in W.sufficiency(M, N).items()}
        if Aown is not None:
            row['gain'] = {k: np.asarray(v).tolist() for k, v in W.gain(M, N, Aown).items()}
        inn = W.innovation(M, N, Aown, L=L)
        row['innovation'] = {k: ({kk: float(vv) for kk, vv in v.items()} if isinstance(v, dict) else float(v)) for k, v in inn.items()}
        out[name] = row
    out['_blind_spot'] = {f'c={c}': W.blind_spot_predictor(L=L, c=c) for c in (0.5, 1.0, 2.0)}
    out['_world'] = dict(mu=W.mu, sw=W.sw, sv=W.sv, K=W.K[:, 0].tolist(), window_L=L)
    return out
