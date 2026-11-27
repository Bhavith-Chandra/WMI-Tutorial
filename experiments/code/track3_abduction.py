"""Rung-3 'abduction' audit pilot. Unit-level action contrast of a +delta x-push at T0, read at K steps.
Truth per episode from the simulator (same state, same friction = same exogenous variable).
Abduction score A = 1 - E(D_model - D_true)^2 / E(D_pop - D_true)^2, D_pop = population-mean true contrast.
Also exact LG version (spring-ball with per-episode friction)."""
import sys, json, numpy as np, torch, common as C, analysis as A_
from train import load_data
sys.path.insert(0, 'paper/tools'); from lgcore import A_of, h as hh
out = {}
# ---- exact LG: per-episode mu ~ U(0.5,2); contrast of position after K steps from impulse B*delta
B = np.array([hh * hh, hh]); mus = np.linspace(0.5, 2.0, 301)
for K in [4, 8, 16]:
    D = np.array([(np.linalg.matrix_power(A_of(m), K - 1) @ B)[0] for m in mus]); Dp = D.mean()
    for name, Dm in [('fixed_mu_mean', np.full_like(D, (np.linalg.matrix_power(A_of(mus.mean()), K - 1) @ B)[0])),
                     ('fixed_mu0.9', np.full_like(D, (np.linalg.matrix_power(A_of(0.9), K - 1) @ B)[0])),
                     ('abducts_mu', D), ('abducts_half', 0.5 * (D + Dp))]:
        out[f'LG_K{K}_{name}'] = float(1 - ((Dm - D) ** 2).mean() / ((Dp - D) ** 2).mean())
# ---- PushBall
DT = C.DT; T0 = 24; delta = 1.0
te = load_data()['test']; st = te['states']; acts = te['actions']
wd = lambda p: np.minimum(np.minimum(p[..., 0], 1 - p[..., 0]), np.minimum(p[..., 1], 1 - p[..., 1]))
for K in [4, 8]:
    a0 = acts[:, T0:T0 + K].copy(); a1 = a0.copy(); a1[:, 0, 0] += delta
    S0 = st[:, T0]
    y0, c0 = C.rollout_np(S0, a0); y1, c1 = C.rollout_np(S0, a1)
    ok = ~(c0.any(1) | c1.any(1)) & (wd(y0[..., :2]) > 0.05).all(1) & (wd(y1[..., :2]) > 0.05).all(1)
    Dt = (y1[:, -1, 0] - y0[:, -1, 0])[ok]; Dp = Dt.mean()
    rec = dict(n=int(ok.sum()), true_contrast_cv=float(Dt.std() / Dt.mean()))
    for s in [0, 1, 2]:
        for tag, m in A_.load_models(s).items():
            with torch.no_grad():
                H = m.filter(C.to_t(te['obs']), C.to_t(te['mask']), C.to_t(te['actions']))[:, T0]
                p0 = m.dec(m.imagine(H, C.to_t(a0))).numpy(); p1 = m.dec(m.imagine(H, C.to_t(a1))).numpy()
            Dm = (p1[:, -1, 0] - p0[:, -1, 0])[ok]
            Dm_cal = Dm * (Dt.mean() / Dm.mean())          # gain-calibrated: removes the average (rung-2) error
            rec[f's{s}_{tag}'] = dict(A_raw=float(1 - ((Dm - Dt) ** 2).mean() / ((Dp - Dt) ** 2).mean()),
                                      A_gain_calibrated=float(1 - ((Dm_cal - Dt) ** 2).mean() / ((Dp - Dt) ** 2).mean()),
                                      gain=float(Dm.mean() / Dt.mean()), corr_unit=float(np.corrcoef(Dm, Dt)[0, 1]),
                                      corr_with_mu=float(np.corrcoef(Dm, S0[ok, 4])[0, 1]))
    rec['true_corr_with_mu'] = float(np.corrcoef(Dt, S0[ok, 4])[0, 1])
    out[f'PB_K{K}'] = rec
json.dump(out, open('experiments/out/track3_abduction.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
