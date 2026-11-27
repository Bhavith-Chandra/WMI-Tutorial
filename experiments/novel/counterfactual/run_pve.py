"""Planner-visible error on PushBall with a smooth planner (attempt; admitted only if it passes the stated test).
Planner: minimise J(u) = ||p_H(u) - g||^2 + r ||u||^2 over a 10-step open-loop plan (L-BFGS), on the RSSM (u_hat)
and on the simulator (u_star). Regret = J_world(u_hat) - J_world(u_star). PVE = 1/2 du^T H du with H the
finite-difference Hessian of J_world at u_star. Pre-stated pass test (per seed, episodes whose plans and the segment
between them have no wall contact): median |PVE/regret - 1| <= 0.05 and Spearman(PVE, regret) >= 0.95, and the planted
iso-error pair (friction error vs route error with equal 10-step position MSE) gives regret > 0 vs regret = 0.
Writes out/novel_counterfactual_parts/pve.json"""
import os, sys, json, copy
import numpy as np, torch
from scipy.stats import spearmanr
import pb
from pb import C, A, CC
torch.set_num_threads(int(os.environ.get("THREADS", 2))); torch.set_default_dtype(torch.float64)
NE, HP, RU = int(os.environ.get('NE', 300)), 10, 1e-3
te = pb.load_data()['test']; N = len(te['obs']); T0 = pb.T0
out = dict(r=RU, horizon=HP); SAVE = {}


def Jw_np(s, U, g):
    """s (n,5), U (n,HP,2), g (n,2) -> world cost (n,), contact flag (n,)"""
    Tr, cl = C.rollout_np(s, U)
    return ((Tr[:, -1, :2] - g) ** 2).sum(-1) + RU * (U ** 2).sum((1, 2)), cl.any(1)


def optimise(cost_fn, n, iters=300):
    u = torch.zeros(n, HP, 2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([u], lr=1, max_iter=iters, tolerance_grad=1e-12, tolerance_change=1e-15, history_size=50, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); L = cost_fn(u).sum(); L.backward(); return L
    opt.step(closure)
    g = torch.autograd.grad(cost_fn(u).sum(), u)[0]
    return u.detach(), float(g.abs().max())


def fd_hessian(s, u, g, eps=1e-3):
    n, d = len(s), HP * 2; Hs = np.zeros((n, d, d)); uf = u.reshape(n, d)
    for i in range(d):
        for j in range(i, d):
            vals = []
            for si, sj in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
                v = uf.copy(); v[:, i] += si * eps; v[:, j] += sj * eps
                vals.append(Jw_np(s, v.reshape(n, HP, 2), g)[0])
            Hs[:, i, j] = Hs[:, j, i] = (vals[0] - vals[1] - vals[2] + vals[3]) / (4 * eps * eps)
    return Hs


def segment_contact(s, u0, u1, k=16):
    c = np.zeros(len(s), bool)
    for a in np.linspace(0, 1, k):
        c |= Jw_np(s, u0 + a * (u1 - u0), np.zeros((len(s), 2)))[1]
    return c


def evaluate(s, g, u_hat, u_star):
    Jh, ch = Jw_np(s, u_hat, g); Js, cs = Jw_np(s, u_star, g)
    reg = Jh - Js; du = (u_hat - u_star).reshape(len(s), -1)
    H = fd_hessian(s, u_star, g); pve = 0.5 * np.einsum('ni,nij,nj->n', du, H, du)
    contact = ch | cs | segment_contact(s, u_star, u_hat)
    return reg, pve, contact


rng = np.random.default_rng(99)
ep = rng.choice(N, NE, replace=False); goals = rng.uniform(0.1, 0.9, (NE, 2)); s = te['states'][ep, T0]
St, Gt = torch.as_tensor(s), torch.as_tensor(goals)
cw = lambda u: ((pb.sim_final(St, u)[:, :2] - Gt) ** 2).sum(-1) + RU * (u ** 2).sum((1, 2))
u_star, gmax_w = optimise(cw, NE)
# Newton polish per episode (exact for the quadratic cost wherever the plan has no wall contact)
for it in range(3):
    uu = u_star.clone().requires_grad_(True); gr = torch.autograd.grad(cw(uu).sum(), uu)[0].reshape(NE, -1).numpy()
    Hn = fd_hessian(s, u_star.numpy(), goals)
    u_star = u_star - torch.as_tensor(np.linalg.solve(Hn, gr[..., None])[..., 0].reshape(NE, HP, 2))
uu = u_star.clone().requires_grad_(True); gr = torch.autograd.grad(cw(uu).sum(), uu)[0]
u_star_np = u_star.numpy()
out['world_opt_grad_max_lbfgs'] = gmax_w; out['world_opt_grad_max'] = float(gr.abs().max())

# ---- planted iso-error pair (simulator-built models)
mu_err = 0.5
Sf = s.copy(); Sf[:, 4] = s[:, 4] + mu_err
acts_log = te['actions'][ep, T0:T0 + HP]
Ttrue, _ = C.rollout_np(s, acts_log); Tf, _ = C.rollout_np(Sf, acts_log)
mse_f = float(((Tf[..., :2] - Ttrue[..., :2]) ** 2).sum(-1).mean())
prof = np.sin(np.pi * np.arange(1, HP + 1) / HP)                       # zero at k = H: route error, endpoint exact
c_route = np.sqrt(mse_f / (prof ** 2).mean())
mse_r = float((c_route * prof) ** 2 .mean()) if False else float(((c_route * prof) ** 2).mean())
Sft = torch.as_tensor(Sf)
cf = lambda u: ((pb.sim_final(Sft, u)[:, :2] - Gt) ** 2).sum(-1) + RU * (u ** 2).sum((1, 2))
u_f, _ = optimise(cf, NE)
u_r = u_star.clone()     # the route-error model's predicted endpoint equals the world's, so its optimum is u_star
reg_f, pve_f, con_f = evaluate(s, goals, u_f.numpy(), u_star_np)
reg_r, pve_r, con_r = evaluate(s, goals, u_r.numpy(), u_star_np)
nc = ~con_f
SAVE.update(planted_reg_f=reg_f, planted_pve_f=pve_f, planted_con_f=con_f, planted_reg_r=reg_r)
out['planted'] = dict(mse_friction_model=mse_f, mse_route_model=mse_r, regret_friction=float(reg_f.mean()), regret_route=float(np.abs(reg_r).max()),
                      pve_friction=float(pve_f.mean()), regret_friction_nocontact=float(reg_f[nc].mean()), pve_friction_nocontact=float(pve_f[nc].mean()),
                      median_rel_err_nocontact=float(np.median(np.abs(pve_f[nc] / reg_f[nc] - 1))), frac_contact=float(con_f.mean()))
print('planted', out['planted'], out['world_opt_grad_max_lbfgs'], out['world_opt_grad_max'], flush=True)

# ---- trained RSSMs
for seed in [0, 1, 2]:
    rec = {}
    for tag, m in A.load_models(seed).items():
        md = copy.deepcopy(m).double()
        with torch.no_grad():
            H = md.filter(torch.as_tensor(te['obs'][ep]), torch.as_tensor(te['mask'][ep]), torch.as_tensor(te['actions'][ep]))[:, T0]
        cm = lambda u: ((pb.model_final_pos(md, H, u) - Gt) ** 2).sum(-1) + RU * (u ** 2).sum((1, 2))
        u_hat, gmax = optimise(cm, NE)
        reg, pve, con = evaluate(s, goals, u_hat.numpy(), u_star_np)
        with torch.no_grad():
            P = md.dec(md.imagine(H, torch.as_tensor(acts_log))).numpy()
        mse_ep = ((P - Ttrue[..., :2]) ** 2).sum(-1).mean(1)
        nc = ~con; rel = np.abs(pve / np.where(np.abs(reg) > 0, reg, np.nan) - 1)
        r = dict(model_opt_grad_max=gmax, frac_no_contact=float(nc.mean()), regret_mean=float(reg.mean()),
                 regret_mean_ci95=list(map(float, pb.boot(lambda i: reg[i].mean(), NE, seed=seed))),
                 pve_mean=float(pve.mean()), regret_nocontact_mean=float(reg[nc].mean()), pve_nocontact_mean=float(pve[nc].mean()),
                 median_rel_err_nocontact=float(np.nanmedian(rel[nc])), median_rel_err_contact=float(np.nanmedian(rel[~nc])) if (~nc).any() else None,
                 spearman_pve_regret_nocontact=float(spearmanr(pve[nc], reg[nc])[0]), spearman_pve_regret_contact=float(spearmanr(pve[~nc], reg[~nc])[0]) if (~nc).sum() > 5 else None,
                 spearman_mse_regret=float(spearmanr(mse_ep, reg)[0]),
                 spearman_mse_regret_ci95=list(map(float, pb.boot(lambda i: spearmanr(mse_ep[i], reg[i])[0], NE, seed=seed, B=500))),
                 mean_10step_mse=float(mse_ep.mean()), frac_negative_regret=float((reg < -1e-9).mean()))
        r['pass'] = bool(r['median_rel_err_nocontact'] <= 0.05 and r['spearman_pve_regret_nocontact'] >= 0.95)
        rec[tag] = r
        SAVE.update({f's{seed}_{tag}_reg': reg, f's{seed}_{tag}_pve': pve, f's{seed}_{tag}_con': con, f's{seed}_{tag}_mse': mse_ep})
        print(seed, tag, r, flush=True)
    out[f's{seed}'] = rec
out['pass_all_trained'] = bool(all(out[f's{s}']['trained']['pass'] for s in range(3)) and out['planted']['regret_route'] < 1e-12 and out['planted']['regret_friction'] > 0)
json.dump(out, open(f'{pb.PARTS}/pve.json', 'w'), indent=1, default=float)
np.savez_compressed(f'{pb.PARTS}/pve_arrays.npz', **SAVE)
print('pass_all', out['pass_all_trained'])
