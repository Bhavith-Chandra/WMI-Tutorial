"""Exact (closed-form) T3 controllability and T4 surprise decomposition for the linear-Gaussian spring-ball
(paper_v3/tools/lgcore.py conventions: h=0.1, mu=1, kappa=1, sw=0.1, sv=0.02, observe position).
State s=(q,p); actions enter like a force: p' += a h, q' += a h^2 (B=[h^2, h]); friction mu is a fixed parameter,
added as a third (constant) state for the controllability question."""
import sys, json, numpy as np
sys.path.insert(0, 'paper/tools')
from lgcore import A_of, Q_of, C, stat, kalman, h

mu, sw, sv = 1.0, 0.1, 0.02
A = A_of(mu); Q = Q_of(sw); R = np.array([[sv ** 2]]); Ss = stat(A, Q); P, S, K = kalman(A, Q, R)
B = np.array([[h * h], [h]])
out = {'params': dict(h=h, mu=mu, kappa=1.0, sw=sw, sv=sv)}
# ---- T3: controllability Gramian over K steps, in units of stationary std; extended state (q,p,mu) with mu constant
Ae = np.zeros((3, 3)); Ae[:2, :2] = A; Ae[2, 2] = 1.0; Be = np.vstack([B, [[0.0]]])
sd = np.sqrt(np.r_[np.diag(Ss), 0.25 ** 2])          # mu "std" taken as 0.25 for normalisation (any value: its row is exactly 0)
for Kh in [1, 4, 8, 16]:
    G = sum(np.linalg.matrix_power(Ae, j) @ Be @ Be.T @ np.linalg.matrix_power(Ae, j).T for j in range(Kh))
    Gn = G / np.outer(sd, sd)
    out[f'T3_K{Kh}'] = dict(gramian_norm=Gn.round(8).tolist(), eig=np.sort(np.linalg.eigvalsh(Gn))[::-1].tolist(),
                           rank=int(np.linalg.matrix_rank(G, tol=1e-12)), mu_diag=float(Gn[2, 2]))
# ---- T4: steady-state surprise (posterior - prior) per variable, in stationary-std units; and after m missed observations
def surprise_after(m):
    Pm = P.copy()
    for _ in range(m): Pm = A @ Pm @ A.T + Q                       # prior after m occluded steps (no update)
    Sinn = C @ Pm @ C.T + R; Km = Pm @ C.T @ np.linalg.inv(Sinn)
    Cov_upd = Km @ Sinn @ Km.T                                     # covariance of (posterior - prior) mean
    return dict(rms_surprise_std_units=(np.sqrt(np.diag(Cov_upd)) / np.sqrt(np.diag(Ss))).tolist(),
                share=(np.diag(Cov_upd) / np.diag(Ss) / (np.diag(Cov_upd) / np.diag(Ss)).sum()).tolist(),
                prior_rms_error_std_units=(np.sqrt(np.diag(Pm)) / np.sqrt(np.diag(Ss))).tolist(),
                posterior_rms_error_std_units=(np.sqrt(np.diag(Pm - Cov_upd)) / np.sqrt(np.diag(Ss))).tolist())
out['T4'] = {f'missed_{m}': surprise_after(m) for m in [0, 1, 2, 4, 8]}
out['T4']['note'] = 'missed_0 = steady state on visible steps; missed_m = first observation after m occluded steps (occlusion exit)'
json.dump(out, open('experiments/out/tech_springball_exact.json', 'w'), indent=1)
print(json.dumps({k: (v['eig'] if 'T3' in k else None) for k, v in out.items() if k.startswith('T3')}))
for k, v in out['T4'].items():
    if isinstance(v, dict): print(k, np.round(v['rms_surprise_std_units'], 4), 'share', np.round(v['share'], 3))
