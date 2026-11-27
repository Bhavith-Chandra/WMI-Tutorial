"""Closed-form checks of the belief/filtering methods in the spring-ball linear-Gaussian world.
World: s_t = A s_{t-1} + w_t, o_t = C s_t + v_t (lgcore: mu=1, sw=0.1, sv=0.02).
'Models' are linear filters z_t = M z_{t-1} + N o_t (exact Kalman, misspecified-gain Kalman, wrong-friction
Kalman, random leaky RNN, last-L-observation window). Everything is computed from the stationary covariance of
the joint linear system X=[s, m (exact Kalman mean), z] (and, for the screening-off test, a long simulation)."""
import sys, json, numpy as np
sys.path.insert(0, 'paper/tools')
from lgcore import A_of, Q_of, C, kalman, stat
from scipy.linalg import solve_discrete_lyapunov as dlyap
from scipy.stats import norm

mu, sw, sv = 1.0, 0.1, 0.02
A = A_of(mu); Q = Q_of(sw); R = np.array([[sv ** 2]])
P, S, K = kalman(A, Q, R)            # predictive cov, filtered cov, gain
Ss = stat(A, Q)


def kf_model(Ap, Kp):
    """filter with transition Ap and gain Kp: z = (I-Kp C) Ap z + Kp o"""
    return (np.eye(2) - Kp @ C) @ Ap, Kp


def joint(M, N):
    """stationary covariance of X=[s; m; z] and the model's one-step prediction map (o_hat = C Ap z for filters)."""
    d = M.shape[0]
    Mk = (np.eye(2) - K @ C) @ A
    # s_t = A s + w ; o_t = C A s + C w + v
    F = np.zeros((4 + d, 4 + d)); G = np.zeros((4 + d, 3))
    F[0:2, 0:2] = A; G[0:2, 0:2] = np.eye(2)
    F[2:4, 0:2] = K @ C @ A; F[2:4, 2:4] = Mk; G[2:4, 0:2] = K @ C; G[2:4, 2:3] = K
    F[4:, 0:2] = N @ C @ A; F[4:, 4:] = M; G[4:, 0:2] = N @ C; G[4:, 2:3] = N
    W = np.zeros((3, 3)); W[0:2, 0:2] = Q; W[2, 2] = R[0, 0]
    X = dlyap(F, G @ W @ G.T)
    return X


def r2_lin(X, ti, fi):
    """R^2 of best linear prediction of target indices ti from feature indices fi (stationary cov X)."""
    Cff = X[np.ix_(fi, fi)]; Ctf = X[np.ix_(ti, fi)]
    expl = np.diag(Ctf @ np.linalg.pinv(Cff, rcond=1e-12) @ Ctf.T)
    return expl / np.diag(X[np.ix_(ti, ti)])


def nats(r2): return -0.5 * np.log(np.clip(1 - r2, 1e-300, None))


OWN = {}


def models():
    rng = np.random.default_rng(0)
    out = {}
    out['exact Kalman'] = kf_model(A, K); OWN['exact Kalman'] = A; OWN['gain x0.3'] = A; OWN['gain x3'] = A
    OWN['wrong friction (mu=2)'] = A_of(2.0); OWN['assumes 100x obs noise'] = A
    out['gain x0.3'] = kf_model(A, 0.3 * K)
    K3 = 3 * K; K3[0, 0] = min(K3[0, 0], 0.999); out['gain x3'] = kf_model(A, K3)
    Pw, Sw, Kw = kalman(A_of(2.0), Q, R); out['wrong friction (mu=2)'] = kf_model(A_of(2.0), Kw)
    Pn, Sn, Kn = kalman(A, Q, 100 * R); out['assumes 100x obs noise'] = kf_model(A, Kn)
    # random leaky linear RNN of width d (as in the paper's Prop. probe-ceiling demo)
    for d in (2, 8):
        Rm = np.linalg.qr(rng.normal(size=(d, d)))[0]; u = rng.normal(size=(d, 1))
        out[f'random RNN d={d}'] = (0.5 * Rm, u)
    # last-L-observation window as a state (shift register)
    for L in (2, 8):
        M = np.zeros((L, L)); M[1:, :-1] = np.eye(L - 1); N = np.zeros((L, 1)); N[0, 0] = 1
        out[f'window L={L}'] = (M, N)
    return out


def main():
    res = {}
    names = ['position', 'velocity']
    R2B = 1 - np.diag(S) / np.diag(Ss)
    print('Bayes (Kalman) R2 position, velocity:', np.round(R2B, 4), 'information in nats:', np.round(nats(R2B), 3))
    for name, (M, N) in models().items():
        d = M.shape[0]; X = joint(M, N)
        si, mi, zi = [0, 1], [2, 3], list(range(4, 4 + d))
        r2_true = r2_lin(X, si, zi)                    # probe of the true state from z
        S_suff = r2_lin(X, mi, zi)                     # belief sufficiency: probe of Bayes mean from z
        varm = np.diag(X[np.ix_(mi, mi)]); vars_ = np.diag(X[np.ix_(si, si)])
        decomp = R2B - (1 - S_suff) * varm / vars_      # predicted r2_true from the decomposition
        # innovation audit: model one-step prediction of o_{t+1} = best linear map of z (refit), residual
        # predictability from the whole history = (excess error) / (residual variance)
        # o_{t+1} = C A s_t + C w + v ; best predictor from history = C A m_t ; from z: C A E[s|z]
        Css = X[np.ix_(si, si)]; Czs = X[np.ix_(zi, si)]; Czz = X[np.ix_(zi, zi)]
        Bz = Czs.T @ np.linalg.pinv(Czz)               # E[s|z] = Bz z
        e_s = np.vstack([np.eye(2), np.zeros((2, 2)), -Bz.T]).T   # s - Bz z as a linear map of X... built below
        Lmap = np.zeros((2, 4 + d)); Lmap[:, 0:2] = np.eye(2); Lmap[:, 4:] = -Bz
        Esz = Lmap @ X @ Lmap.T                         # cov of s_t - E[s_t|z_t]
        var_resid = (C @ A @ Esz @ A.T @ C.T + C @ Q @ C.T + R)[0, 0]
        var_innov = (C @ P @ C.T + R)[0, 0]             # Kalman innovation variance (Bayes floor)
        excess = 1 - var_innov / var_resid             # fraction of the model's residual predictable from history
        own = None
        if name in OWN:                                 # filter models also have their OWN prediction C A' z
            Lo = np.zeros((2, 4 + d)); Lo[:, 0:2] = A; Lo[:, 4:6] = -OWN[name]
            var_own = (C @ Lo @ X @ Lo.T @ C.T + C @ Q @ C.T + R)[0, 0]; own = float(1 - var_innov / var_own)
        # effective gain: regress update of the readout on the innovation is exact for filters; report ||N|| proxy
        res[name] = dict(r2_true=r2_true.tolist(), sufficiency=S_suff.tolist(), decomposition_check=decomp.tolist(),
                         info_nats=nats(r2_true).tolist(), info_fraction=(nats(r2_true) / nats(R2B)).tolist(),
                         resid_predictable_fraction=float(excess), own_resid_predictable_fraction=own, resid_var_over_innov=float(var_resid / var_innov))
        print(f'{name:24s} R2(s|z)={np.round(r2_true,4)} S=R2(m|z)={np.round(S_suff,4)} '
              f'decomp={np.round(decomp,4)} info frac={np.round(nats(r2_true)/nats(R2B),3)} '
              f'resid-predictable(refit)={excess:.4f} (own)={own if own is None else round(own,4)}')
    return res


def calib_curve(Kmax=30):
    """Imagination calibration: model with process-noise scale c (and/or wrong friction) imagines from its own
    filtered belief; nominal 90% interval coverage of the true position k steps ahead, closed form."""
    out = {}
    for label, mu_m, c in [('exact', 1.0, 1.0), ('Q x0.25 (overconfident)', 1.0, 0.25), ('Q x4 (underconfident)', 1.0, 4.0),
                           ('friction mu=2', 2.0, 1.0)]:
        Am = A_of(mu_m); Qm = c * Q
        Pm, Sm, Km = kalman(Am, Qm, R)
        M, N = kf_model(Am, Km)
        X = joint(M, N)
        cov, ratio, prov = [], [], []
        for k in range(Kmax + 1):
            Ak = np.linalg.matrix_power(A, k); Amk = np.linalg.matrix_power(Am, k)
            # error e = s_{t+k} - Am^k z_t = A^k s_t + sum A^j w - Am^k z_t
            Lm = np.zeros((2, 6)); Lm[:, 0:2] = Ak; Lm[:, 4:6] = -Amk
            Etrue = Lm @ X @ Lm.T + sum(np.linalg.matrix_power(A, j) @ Q @ np.linalg.matrix_power(A, j).T for j in range(k))
            Sig_init = Amk @ Sm @ Amk.T
            Sig_proc = sum(np.linalg.matrix_power(Am, j) @ Qm @ np.linalg.matrix_power(Am, j).T for j in range(k)) if k else np.zeros((2, 2))
            Sig_m = Sig_init + Sig_proc
            q = np.sqrt(Sig_m[0, 0] / Etrue[0, 0])
            cov.append(float(2 * norm.cdf(1.645 * q) - 1)); ratio.append(float(Sig_m[0, 0] / Etrue[0, 0]))
            prov.append(float(Sig_init[0, 0] / Sig_m[0, 0]))
        out[label] = dict(coverage90=cov, var_ratio=ratio, share_from_current_state_uncertainty=prov)
        print(f'{label:26s} coverage90 k=1,5,10,30: {[round(cov[k],3) for k in (1,5,10,30)]}  '
              f'share of imagined var from belief-now k=1,5,10,30: {[round(prov[k],3) for k in (1,5,10,30)]}')
    return out


def screening_off(T=200000, Lw=8, ks=(1, 4, 8)):
    """Latent sufficiency: does z_t screen off the past window from the future? Delta R^2 of predicting s_{t+k}
    from [z_t] vs [z_t, o_{t-Lw+1..t}] (OLS on a long simulation, half/half cross-fit)."""
    rng = np.random.default_rng(1)
    s = np.zeros(2); ss, oo = [], []
    Lq = np.linalg.cholesky(Q + 1e-15 * np.eye(2))
    for t in range(T):
        s = A @ s + Lq @ rng.normal(size=2); ss.append(s); oo.append(C @ s + sv * rng.normal(size=1))
    ss = np.array(ss); oo = np.array(oo)[:, 0]
    out = {}
    for name, (M, N) in models().items():
        d = M.shape[0]; z = np.zeros(d); zs = []
        for t in range(T):
            z = M @ z + N[:, 0] * oo[t]; zs.append(z.copy())
        zs = np.array(zs)
        t0 = 100; idx = np.arange(t0, T - max(ks))
        W = np.stack([oo[idx - j] for j in range(Lw)], 1)
        row = {}
        for k in ks:
            y = ss[idx + k]
            def fit_r2(F):
                F = np.c_[F, np.ones(len(F))]; h = len(F) // 2
                b = np.linalg.lstsq(F[:h], y[:h], rcond=None)[0]; e = y[h:] - F[h:] @ b
                return 1 - e.var(0) / y[h:].var(0)
            r_z = fit_r2(zs[idx]); r_zw = fit_r2(np.c_[zs[idx], W])
            row[k] = dict(r2_z=r_z.tolist(), r2_z_plus_window=r_zw.tolist(), delta=(r_zw - r_z).tolist())
        out[name] = row
        print(f'{name:24s} dR2 (pos,vel) k=1: {np.round(row[1]["delta"],4)}  k=8: {np.round(row[8]["delta"],4)}')
    return out


if __name__ == '__main__':
    out = dict(sufficiency=main())
    print(); out['calibration'] = calib_curve()
    print(); out['screening_off'] = screening_off()
    json.dump(out, open('experiments/out/belief_lg.json', 'w'), indent=1)


def gain_audit():
    """Gain calibration: for a filter z_t = A' z_{t-1} + K'(o_t - C A' z_{t-1}), the best linear correction of
    ITS OWN prior error eps = s_t - A' z_{t-1} given its innovation e = C eps + v is K* = P_eps C^T (C P_eps C^T + R)^-1.
    Gain ratio K'/K* = 1 iff the update is optimally weighted for that prior (exact Kalman: K' = K* = K)."""
    out = {}
    for name, (M, N) in models().items():
        if name not in OWN: continue
        Ap = OWN[name]; X = joint(M, N)
        # eps = s_t - A' z_{t-1} = A s_{t-1} + w - A' z_{t-1}
        Lm = np.zeros((2, 6)); Lm[:, 0:2] = A; Lm[:, 4:6] = -Ap
        Peps = Lm @ X @ Lm.T + Q
        Kstar = Peps @ C.T @ np.linalg.inv(C @ Peps @ C.T + R)
        out[name] = dict(K_model=N[:, 0].tolist(), K_oracle=Kstar[:, 0].tolist(), ratio=(N[:, 0] / Kstar[:, 0]).tolist())
        print(f'{name:24s} K_model={np.round(N[:,0],4)} K_oracle(own prior)={np.round(Kstar[:,0],4)} ratio={np.round(N[:,0]/Kstar[:,0],3)}')
    return out


if __name__ == '__main__':
    out = json.load(open('experiments/out/belief_lg.json'))
    print(); out['gain_audit'] = gain_audit()
    json.dump(out, open('experiments/out/belief_lg.json', 'w'), indent=1)
