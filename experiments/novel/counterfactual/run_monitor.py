"""Decision-space surprise monitor (documented failure). Re-run of the track-4 pilot with bootstrap intervals.
monitor_res = ||dec(h_prior) - o_t||; monitor_dec = ||a(h_post) - a(h_prior)|| with the MPPI-smoothed planner.
Attack: delta on o_t, ||delta||_inf <= EPS, 30-step PGD maximising ||a(post(o+delta)) - a(post(o))|| - OMEGA relu(res(o+delta)-res(o)).
Usage: python run_monitor.py SEED -> out/novel_counterfactual_parts/monitor_s{SEED}.json"""
import os, sys, json
import numpy as np, torch
from sklearn.metrics import roc_auc_score
import pb
from pb import C, A
torch.set_num_threads(int(os.environ.get('THREADS', 1))); seed = int(sys.argv[1])
NE, NC, HP, LAM = 200, 256, 10, 0.1
te = pb.load_data()['test']; rng = np.random.default_rng(7000 + seed)
m = A.load_models(seed)['trained']; T = pb.T0
ok = np.where((te['mask'][:, T] == 0) & (te['mask'][:, T - 1] == 0))[0]; ep = rng.choice(ok, NE, replace=False)
Hte = A.filt(m, te); hprev = C.to_t(Hte[ep, T - 1]); aprev = C.to_t(te['actions'][ep, T - 1]); o = C.to_t(te['obs'][ep, T]); msk = torch.zeros(NE)
goals = C.to_t(rng.uniform(0.1, 0.9, (NE, 2))); cand = C.to_t(np.stack([C.gen_actions(rng, NC, HP) for _ in range(NE)]))
def post(oo): return m.gru(torch.cat([m.embed(oo, msk), aprev], -1), hprev)
hprior = m.F(hprev, aprev)
def plan(hz):
    p = pb.model_final_pos(m, hz.repeat_interleave(NC, 0), cand.reshape(NE * NC, HP, 2)).reshape(NE, NC, 2)
    w = torch.softmax(-torch.linalg.norm(p - goals[:, None], dim=-1) / LAM, 1); return (w[..., None] * cand[:, :, 0]).sum(1)
res = lambda oo: torch.linalg.norm(m.dec(hprior) - oo, dim=-1)
with torch.no_grad():
    a_prior = plan(hprior); a_clean = plan(post(o)); r_clean = res(o); d_clean = torch.linalg.norm(a_clean - a_prior, dim=-1)
out = {}
for EPS in [0.01, 0.02]:
    for omega in [0.0, 100.0]:
        delta = (torch.rand(NE, 2, generator=torch.Generator().manual_seed(seed)) * 2 - 1) * EPS * 0.1; delta.requires_grad_(True)
        for it in range(30):
            oo = o + delta; aa = plan(post(oo))
            obj = torch.linalg.norm(aa - a_clean, dim=-1) - omega * torch.relu(res(oo) - r_clean)
            g = torch.autograd.grad(obj.sum(), delta)[0]
            with torch.no_grad(): delta += 0.25 * EPS * g.sign(); delta.clamp_(-EPS, EPS)
        with torch.no_grad():
            oo = o + delta; aa = plan(post(oo)); ra = res(oo); da = torch.linalg.norm(aa - a_prior, dim=-1); eff = torch.linalg.norm(aa - a_clean, dim=-1)
        rc, dc, ra_, da_ = r_clean.numpy(), d_clean.numpy(), ra.numpy(), da.numpy()
        y = np.r_[np.zeros(NE), np.ones(NE)]
        au = lambda i, a, b: roc_auc_score(y, np.r_[a[i], b[i]])
        r = dict(action_change_mean=float(eff.mean()), natural_decision_surprise_mean=float(dc.mean()),
                 auroc_residual=au(np.arange(NE), rc, ra_), auroc_decision=au(np.arange(NE), dc, da_),
                 triangle_bound_holds_all=bool((da + 1e-6 >= eff - d_clean).all()))
        r['auroc_residual_ci95'] = list(map(float, pb.boot(lambda i: au(i, rc, ra_), NE, seed=seed)))
        r['auroc_decision_ci95'] = list(map(float, pb.boot(lambda i: au(i, dc, da_), NE, seed=seed)))
        out[f'eps{EPS}_omega{omega}'] = r; print(seed, EPS, omega, r, flush=True)
json.dump(out, open(f'{pb.PARTS}/monitor_s{seed}.json', 'w'), indent=1)
