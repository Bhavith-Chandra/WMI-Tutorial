"""v6 (expert review M7): is "dynamics alone does not help" an artefact of point-estimate plug-in?
Reproduces the Shapley setup of experiments/novel/counterfactual/run_decision.py exactly (same episodes, goals,
candidates, probe readout), and scores the candidates with the TRUE simulator started from the decoded belief, with
the friction supplied in five ways:
  point      : the probe's point readout of friction (the original 'dyn' player)
  prior_avg  : return averaged over the friction prior U(0.5, 2) (no friction knowledge, but uncertainty kept)
  bayes_mean : the grid Bayes filter's posterior-mean friction from the same history (plug-in)
  bayes_avg  : return averaged over the grid Bayes posterior of friction
  true       : the episode's true friction (= coalition {dyn, mu})
Regret is measured in the world against the best of the 256 candidates, as in the paper.
Usage: python shapley_dyn_v6.py SEED  -> out/v6_shapley_dyn_s{SEED}.json"""
import os, sys, json
sys.path.insert(0, 'experiments/novel/counterfactual'); sys.path.insert(0, 'experiments/code')
import numpy as np, torch
import pb
from pb import C, CC
from revision1 import kf_run
torch.set_num_threads(int(os.environ.get('THREADS', 1)))
seed = int(sys.argv[1]); NE, NC, HP = 400, 256, 10
E = pb.setup(seed); m, te, probe = E['m'], E['te'], E['probe']
rng = np.random.default_rng(4000 + seed)
N = len(te['obs']); h0 = E['Hte'][:, pb.T0]; s0 = te['states'][:, pb.T0]
ep = rng.choice(N, NE, replace=False); goals = rng.uniform(0.1, 0.9, (NE, 2))
cand = np.stack([C.gen_actions(rng, NC, HP) for _ in range(NE)]); Ct = C.to_t(cand); G = C.to_t(goals)
sb = s0[ep]; hb0 = h0[ep]


def true_returns(s):
    Tr, _ = C.rollout_np(np.repeat(s, NC, 0), cand.reshape(NE * NC, HP, 2))
    return -np.linalg.norm(Tr[:, -1, :2].reshape(NE, NC, 2) - goals[:, None], axis=-1)


read = probe.predict(hb0); read[:, :2] = np.clip(read[:, :2], 0, 1); read[:, 4] = np.clip(read[:, 4], 0.05, 4)
Rt = true_returns(sb); best = Rt.max(1); ii = np.arange(NE)
regret = lambda ret: best - Rt[ii, ret.argmax(1)]
with torch.no_grad():
    a = Ct.reshape(NE * NC, HP, 2); p = pb.model_final_pos(m, C.to_t(hb0).repeat_interleave(NC, 0), a).reshape(NE, NC, 2)
    r_model = regret((-torch.linalg.norm(p - G[:, None], dim=-1)).numpy())
grid = np.linspace(0.5, 2.0, 16)
Rg = []
for g in grid:
    s = read.copy(); s[:, 4] = g; Rg.append(true_returns(s))
Rg = np.stack(Rg)                                              # (G, NE, NC)
_, ll = kf_run(te['obs'][ep, :pb.T0 + 1], te['mask'][ep, :pb.T0 + 1], te['actions'][ep, :pb.T0 + 1], np.repeat(grid[:, None], NE, 1))
lw = ll[:, :, pb.T0]; w = np.exp(lw - lw.max(0, keepdims=True)); w /= w.sum(0, keepdims=True)
mu_b = (w * grid[:, None]).sum(0)
s_pt = read.copy(); s_bm = read.copy(); s_bm[:, 4] = mu_b; s_tr = read.copy(); s_tr[:, 4] = sb[:, 4]
regs = dict(model=r_model, dyn_point=regret(true_returns(s_pt)), dyn_prior_avg=regret(Rg.mean(0)),
            dyn_bayes_mean=regret(true_returns(s_bm)), dyn_bayes_avg=regret((w[:, :, None] * Rg).sum(0)),
            dyn_true_mu=regret(true_returns(s_tr)))
out = dict(seed=seed, n=NE, friction_readout_rmse=float(np.sqrt(((read[:, 4] - sb[:, 4]) ** 2).mean())),
           bayes_mean_rmse=float(np.sqrt(((mu_b - sb[:, 4]) ** 2).mean())), regret={}, per_episode={})
for k, v in regs.items():
    lo, hi = pb.boot(lambda i, v=v: v[i].mean(), NE, seed=seed)
    out['regret'][k] = [float(v.mean()), float(lo), float(hi)]; out['per_episode'][k] = v.tolist()
for k in ['dyn_point', 'dyn_prior_avg', 'dyn_bayes_mean', 'dyn_bayes_avg', 'dyn_true_mu']:
    d = regs['model'] - regs[k]; lo, hi = pb.boot(lambda i, d=d: d[i].mean(), NE, seed=seed)
    out['regret'][f'gain_{k}'] = [float(d.mean()), float(lo), float(hi)]
print(json.dumps(out['regret']), flush=True)
json.dump(out, open(f'experiments/out/v6_shapley_dyn_s{seed}.json', 'w'))
