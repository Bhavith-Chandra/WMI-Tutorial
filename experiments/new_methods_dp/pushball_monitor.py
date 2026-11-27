"""Decision-space surprise monitor vs residual monitor under naive and residual-hiding observation attacks (PushBall RSSM).
monitor_res = ||dec(h_prior) - o_t||; monitor_dec = ||a(h_post) - a(h_prior)|| with a(.) an MPPI-smoothed planner (fixed candidates).
Attack: delta on o_t, ||delta||_inf <= EPS, PGD maximizing ||a(h_post(o+delta)) - a(h_post(o))|| - OMEGA * relu(res(o+delta) - res(o)).
Usage: python pushball_monitor.py SEED"""
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, 'experiments/code')
import common as C, analysis as A
from train import load_data
from sklearn.metrics import roc_auc_score
torch.set_num_threads(8); seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
NE, NC, HP, LAM, EPS = 200, 256, 10, 0.1, float(os.environ.get('EPS', 0.01))
data = load_data(); te = data['test']; rng = np.random.default_rng(7000 + seed)
m = A.load_models(seed)['trained']
for p in m.parameters(): p.requires_grad_(False)
T = A.T0
ok = np.where((te['mask'][:, T] == 0) & (te['mask'][:, T - 1] == 0))[0]; ep = rng.choice(ok, NE, replace=False)
Hte = A.filt(m, te); hprev = C.to_t(Hte[ep, T - 1]); aprev = C.to_t(te['actions'][ep, T - 1]); o = C.to_t(te['obs'][ep, T]); msk = torch.zeros(NE)
goals = C.to_t(rng.uniform(0.1, 0.9, (NE, 2))); cand = C.to_t(np.stack([C.gen_actions(rng, NC, HP) for _ in range(NE)]))
def post(oo): return m.gru(torch.cat([m.embed(oo, msk), aprev], -1), hprev)
hprior = m.F(hprev, aprev)
def plan(hz):
    h = hz.repeat_interleave(NC, 0); a = cand.reshape(NE * NC, HP, 2)
    for k in range(HP): h = m.F(h, a[:, k])
    r = -torch.linalg.norm(m.dec(h).reshape(NE, NC, 2) - goals[:, None], dim=-1)
    w = torch.softmax(r / LAM, 1); return (w[..., None] * cand[:, :, 0]).sum(1)
res = lambda oo: torch.linalg.norm(m.dec(hprior) - oo, dim=-1)
with torch.no_grad():
    a_prior = plan(hprior); a_clean = plan(post(o)); r_clean = res(o)
    d_clean = torch.linalg.norm(a_clean - a_prior, dim=-1)
out = dict(eps=EPS, clean=dict(res_mean=float(r_clean.mean()), dec_mean=float(d_clean.mean())))
for omega in [0.0, 100.0]:
    delta = (torch.rand(NE, 2) * 2 - 1) * EPS * 0.1; delta.requires_grad_(True)
    for it in range(30):
        oo = o + delta; aa = plan(post(oo))
        obj = torch.linalg.norm(aa - a_clean, dim=-1) - omega * torch.relu(res(oo) - r_clean)
        g = torch.autograd.grad(obj.sum(), delta)[0]
        with torch.no_grad(): delta += 0.25 * EPS * g.sign(); delta.clamp_(-EPS, EPS)
    with torch.no_grad():
        oo = o + delta; aa = plan(post(oo)); ra = res(oo); da = torch.linalg.norm(aa - a_prior, dim=-1); eff = torch.linalg.norm(aa - a_clean, dim=-1)
    y = np.r_[np.zeros(NE), np.ones(NE)]
    out[f'omega={omega}'] = dict(action_change_vs_clean_mean=float(eff.mean()), res_mean=float(ra.mean()), dec_mean=float(da.mean()),
        auroc_residual=float(roc_auc_score(y, np.r_[r_clean.numpy(), ra.numpy()])), auroc_decision=float(roc_auc_score(y, np.r_[d_clean.numpy(), da.numpy()])),
        triangle_bound_holds=bool((da + 1e-6 >= eff - d_clean).all()), frac_res_below_clean=float((ra <= r_clean + 1e-6).float().mean()))
print(json.dumps(out, indent=1)); json.dump(out, open(f'experiments/new_methods_dp/pushball_monitor_s{seed}_eps{EPS}.json', 'w'), indent=1)
