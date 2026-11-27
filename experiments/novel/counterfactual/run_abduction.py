"""Abduction (rung-3) audit on PushBall. Unit-level contrast of a +1 x-push at T0 read K steps later, truth from the
simulator with the episode's own friction. Models: trained/untrained RSSM (3 seeds); planted simulator controls
(true mu, half-abducting mu, population-mean mu, shuffled mu, Bayes posterior over mu = ideal-observer ceiling).
Writes out/novel_counterfactual_parts/abduction.json"""
import sys, json
import numpy as np, torch
import pb
from pb import C, A, CC
sys.path.insert(0, 'experiments/code')
from revision1 import kf_run

te = pb.load_data()['test']; st = te['states']; acts = te['actions']; T0 = pb.T0; DELTA = 1.0
N = len(st); S0 = st[:, T0]; mus = S0[:, 4]
# Bayes posterior over mu at T0 from the history (grid, known dynamics, uniform prior on [0.5, 2])
grid = np.linspace(0.5, 2.0, 61)
_, ll = kf_run(te['obs'][:, :T0 + 1], te['mask'][:, :T0 + 1], te['actions'][:, :T0 + 1], np.repeat(grid[:, None], N, 1))
lw = ll[:, :, T0]; w = np.exp(lw - lw.max(0, keepdims=True)); w /= w.sum(0, keepdims=True)   # (G,N)
mu_bayes = (w * grid[:, None]).sum(0)
out = dict(bayes_mu_rmse=float(np.sqrt(((mu_bayes - mus) ** 2).mean())), bayes_mu_r2=float(1 - ((mu_bayes - mus) ** 2).mean() / mus.var()))


def contrast_sim(S, a0, a1):
    y0, c0 = C.rollout_np(S, a0); y1, c1 = C.rollout_np(S, a1)
    return y1[:, -1, 0] - y0[:, -1, 0], c0, c1, y0, y1


models = {s: A.load_models(s) for s in [0, 1, 2]}
for K in [4, 8, 12]:
    a0 = acts[:, T0:T0 + K].copy(); a1 = a0.copy(); a1[:, 0, 0] += DELTA
    Dt_all, c0, c1, y0, y1 = contrast_sim(S0, a0, a1)
    ok = ~(c0.any(1) | c1.any(1)) & (pb.wall_dist(y0[..., :2]) > 0.05).all(1) & (pb.wall_dist(y1[..., :2]) > 0.05).all(1)
    Dt = Dt_all[ok]; n = int(ok.sum())
    rec = dict(n=n, true_cv=float(Dt.std() / Dt.mean()), true_corr_with_mu=float(np.corrcoef(Dt, mus[ok])[0, 1]))
    # planted controls (simulators with a chosen friction belief)
    def with_mu(mu_hat):
        S = S0.copy(); S[:, 4] = mu_hat; return contrast_sim(S, a0, a1)[0][ok]
    rng = np.random.default_rng(10 + K)
    shuf = mus.copy(); shuf[ok] = rng.permutation(mus[ok])   # shuffle within the evaluated set: E[A] = -1 + O(1/n)
    # Bayes posterior-mean contrast: average the contrast over the posterior on the grid
    Dg = np.stack([contrast_sim(np.c_[S0[:, :4], np.full(N, g)], a0, a1)[0] for g in grid])    # (G,N)
    D_bayes = (w * Dg).sum(0)[ok]
    planted = {'true_mu': with_mu(mus), 'half_abducts': with_mu(0.5 * (mus + mus.mean())),
               'population_mean_mu': with_mu(np.full(N, mus.mean())), 'shuffled_mu': with_mu(shuf),
               'bayes_posterior_ceiling': D_bayes}
    rec['planted'] = {}
    for name, Dm in planted.items():
        r = CC.abduction_score(Dm, Dt)
        lo, hi = pb.boot(lambda i: CC.abduction_score(Dm[i], Dt[i])['A'], n, seed=K)
        r['A_ci95'] = [float(lo), float(hi)]; rec['planted'][name] = r
    # learned models
    per = {'trained': [], 'untrained': []}; stats = {'trained': [], 'untrained': []}; dms = {}
    for s in [0, 1, 2]:
        for tag, m in models[s].items():
            with torch.no_grad():
                H = m.filter(C.to_t(te['obs']), C.to_t(te['mask']), C.to_t(te['actions']))[:, T0]
                p0 = m.dec(m.imagine(H, C.to_t(a0))).numpy(); p1 = m.dec(m.imagine(H, C.to_t(a1))).numpy()
            Dm = (p1[:, -1, 0] - p0[:, -1, 0])[ok]
            r = CC.abduction_score(Dm, Dt); r['corr_with_mu'] = float(np.corrcoef(Dm, mus[ok])[0, 1])
            r['corr_with_bayes_mu'] = float(np.corrcoef(Dm, mu_bayes[ok])[0, 1])
            for key in ['A', 'A_gain_calibrated', 'gain', 'corr_unit']:
                lo, hi = pb.boot(lambda i, Dm=Dm, key=key: CC.abduction_score(Dm[i], Dt[i])[key], n, seed=s)
                r[key + '_ci95'] = [float(lo), float(hi)]
            rec[f's{s}_{tag}'] = r; per[tag].append(r); dms[(s, tag)] = Dm
    for tag in ['trained', 'untrained']:
        agg = {}
        for key in ['A', 'A_gain_calibrated', 'gain', 'corr_unit']:
            fns = [lambda i, Dm=dms[(s, tag)], key=key: CC.abduction_score(Dm[i], Dt[i])[key] for s in [0, 1, 2]]
            agg[key] = pb.summarize_seeds([p[key] for p in per[tag]], fns, [n] * 3)
        rec[f'{tag}_across_seeds'] = agg
    out[f'K{K}'] = rec
    print(K, json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in ('A', 'A_ci95', 'gain', 'corr_unit', 'mean', 'ci95')}) for k, v in rec.items() if k != 'planted'}, default=float)[:1500], flush=True)
    print({k: (round(v['A'], 3), v['A_ci95']) for k, v in rec['planted'].items()}, flush=True)
json.dump(out, open(f'{pb.PARTS}/abduction.json', 'w'), indent=1, default=float)
