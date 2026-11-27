"""Track-4 verification on PushBall RSSM models (existing checkpoints, no retraining).
P1 decision Jacobian of an MPPI-smoothed planner (fixed 256 candidates, H=10): model (autograd wrt latent) vs world
   (central differences of the same planner run on the simulator wrt true state); per-variable sensitivities via probe lift;
   'dark' decision sensitivity outside the probe span; covariance-identity check.
P2 Shapley regret attribution over {belief-position, belief-velocity, belief-friction, dynamics}; planted belief bias control.
P3 'why A not B': path-integrated action-attribution of the predicted margin vs the world's margin (torch simulator);
   decisions decided by model error.
Usage: python pushball_decision.py SEED"""
import os, sys, json, math, itertools, time
import numpy as np, torch
sys.path.insert(0, 'experiments/code')
import common as C, analysis as A
from train import load_data
torch.set_num_threads(int(os.environ.get('THREADS', 4)))
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
T0 = A.T0; NE, NC, HP = 200, 256, 10; LAM = float(os.environ.get('LAM', 0.01))
t_start = time.time(); R = {}
data = load_data(); te, tr = data['test'], data['train']; rng = np.random.default_rng(4000 + seed)
m = A.load_models(seed)['trained']
for p_ in m.parameters(): p_.requires_grad_(False)
Htr = A.filt(m, {k: v[:1500] for k, v in tr.items()}); Hte = A.filt(m, te)
probe = A.Ridge().fit(A.flat(Htr), A.flat(tr['states'][:1500]), rng=np.random.default_rng(0)); Wall = probe.W  # 64x5
Lift = np.linalg.pinv(Wall.T)                                  # 64x5: unit change of readout v, others fixed
N = len(te['obs']); h0 = Hte[:, T0]; s0 = te['states'][:, T0]
ep = rng.choice(N, NE, replace=False); goals = rng.uniform(0.1, 0.9, (NE, 2))
cand = np.stack([C.gen_actions(rng, NC, HP) for _ in range(NE)])   # (NE,NC,HP,2), sigma=1 as in case A
Ct = C.to_t(cand)

def model_returns(hz, ar=None):  # hz (NE,64) tensor -> (NE,NC)
    ar = Ct if ar is None else ar
    hrep = hz.repeat_interleave(NC, 0); a = ar.reshape(NE * NC, HP, 2)
    h = hrep
    for k in range(HP): h = m.F(h, a[:, k])
    pH = m.dec(h).reshape(NE, NC, 2)
    return -torch.linalg.norm(pH - C.to_t(goals)[:, None], dim=-1)

def true_returns(s, ar=None):
    ar = cand if ar is None else ar
    Tr, cl = C.rollout_np(np.repeat(s, NC, 0), ar.reshape(NE * NC, HP, 2))
    return -np.linalg.norm(Tr[:, -1, :2].reshape(NE, NC, 2) - goals[:, None], axis=-1)

def mppi(ret, lam=LAM):  # ret (NE,NC) torch or np -> first action (NE,2), weights
    if isinstance(ret, np.ndarray): ret = torch.as_tensor(ret)
    w = torch.softmax(ret / lam, 1)
    return (w[..., None] * torch.as_tensor(cand[:, :, 0], dtype=ret.dtype)).sum(1), w

# ---------------- P1 decision Jacobian ----------------
hz = C.to_t(h0[ep]).clone().requires_grad_(True)
rm = model_returns(hz); a_m, w_m = mppi(rm)
J = torch.zeros(NE, 2, 64)
for i in range(2):
    g = torch.autograd.grad(a_m[:, i].sum(), hz, retain_graph=True)[0]; J[:, i] = g
J = J.numpy()
# covariance identity check on 20 episodes: dA/dh = (1/lam) sum_i w_i (u_i0 - a) dR_i/dh
chk = []
for e in range(5):
    hh = C.to_t(h0[ep[e]])[None].clone().requires_grad_(True)
    hr = hh.repeat_interleave(NC, 0); h = hr
    for k in range(HP): h = m.F(h, Ct[e, :, k])
    r_ = -torch.linalg.norm(m.dec(h) - C.to_t(goals[e]), dim=-1)
    gR = torch.stack([torch.autograd.grad(r_[i], hh, retain_graph=True)[0][0] for i in range(NC)])  # (NC,64)
    w = torch.softmax(r_ / LAM, 0).detach(); a = (w[:, None] * Ct[e, :, 0]).sum(0)
    cov = (1 / LAM) * ((w[:, None] * (Ct[e, :, 0] - a))[:, :, None] * gR[:, None, :]).sum(0).numpy()
    chk.append(float(np.abs(cov - J[e]).max() / (np.abs(J[e]).max() + 1e-12)))
ess_m = (1 / (w_m ** 2).sum(1)).detach().numpy()
Jv_model = J @ Lift                                            # (NE,2,5) d action / d readout variable
# world: central differences of the same smoothed planner on the simulator
eps = np.array([1e-3, 1e-3, 1e-3, 1e-3, 1e-3]); Jv_world = np.zeros((NE, 2, 5))
sb = s0[ep]
for v in range(5):
    sp = sb.copy(); sm = sb.copy(); sp[:, v] += eps[v]; sm[:, v] -= eps[v]
    ap, _ = mppi(true_returns(sp)); am_, _ = mppi(true_returns(sm))
    Jv_world[:, :, v] = ((ap - am_) / (2 * eps[v])).numpy()
a_w, w_w = mppi(true_returns(sb)); ess_w = (1 / (w_w ** 2).sum(1)).numpy()
names = ['x', 'y', 'u', 'w', 'mu']
def ent(Jm, Jw):
    out = {}
    for v, n in enumerate(names):
        jm, jw = Jm[:, :, v].ravel(), Jw[:, :, v].ravel()
        ok = np.isfinite(jw) & (np.abs(jw) < 1e3)
        out[n] = dict(mean_abs_model=float(np.abs(jm).mean()), mean_abs_world=float(np.abs(jw[ok]).mean()), corr=float(np.corrcoef(jm[ok], jw[ok])[0, 1]),
                      slope_model_on_world=float((jm[ok] * jw[ok]).sum() / (jw[ok] ** 2).sum()))
    return out
# dark sensitivity: share of ||J||_F^2 orthogonal to span(Wall)
Qw, _ = np.linalg.qr(Wall); Pw = Qw @ Qw.T
dark = (np.linalg.norm(J @ (np.eye(64) - Pw), axis=(1, 2)) ** 2 / np.linalg.norm(J, axis=(1, 2)) ** 2)
# natural-variation version: first-order action change from natural latent differences (test latents at T0) explained by probe span
idx2 = rng.choice(N, (NE, 8))
dh = h0[idx2] - h0[ep][:, None]                                   # (NE,8,64)
full = np.einsum('eij,ekj->eki', J, dh); proj = np.einsum('eij,ekj->eki', J @ Pw, dh)
r2_nat = 1 - ((full - proj) ** 2).sum() / ((full - full.mean((0, 1))) ** 2).sum()
# random-direction control: sensitivity along random unit directions vs along probe lifts (normalized per unit latent norm)
rnd = rng.normal(size=(64, 50)); rnd /= np.linalg.norm(rnd, axis=0)
sens_rand = np.linalg.norm(J @ rnd, axis=1).mean(); sens_lift = {n: float(np.linalg.norm(J @ (Lift[:, v] / np.linalg.norm(Lift[:, v])), axis=1).mean()) for v, n in enumerate(names)}
R['P1'] = dict(lam=LAM, ess_model_median=float(np.median(ess_m)), ess_world_median=float(np.median(ess_w)),
               covariance_identity_max_rel_err=max(chk), per_variable=ent(Jv_model, Jv_world),
               dark_fraction_unweighted_mean=float(dark.mean()), dark_fraction_random_baseline=float((64 - 5) / 64),
               natural_variation_R2_explained_by_probe_span=float(r2_nat),
               sens_per_unit_latent_norm_random_dir=float(sens_rand), sens_per_unit_latent_norm_probe_lift=sens_lift,
               first_action_corr_model_vs_world=float(np.corrcoef(a_m.detach().numpy().ravel(), a_w.numpy().ravel())[0, 1]))
print('P1', json.dumps(R['P1'], indent=0)[:1500], flush=True)

# ---------------- P2 Shapley regret attribution ----------------
read = probe.predict(h0[ep]); read[:, :2] = np.clip(read[:, :2], 0, 1); read[:, 4] = np.clip(read[:, 4], 0.05, 4)
groups = {'pos': [0, 1], 'vel': [2, 3], 'mu': [4]}
Rt_cand = true_returns(sb); best = Rt_cand.max(1); ii = np.arange(NE)
def regret_for(S, hbase, sread):
    corr = [j for g in ['pos', 'vel', 'mu'] if g in S for j in groups[g]]
    if 'dyn' in S:
        s = sread.copy(); s[:, corr] = sb[:, corr]
        ret = true_returns(s)
    else:
        c = np.zeros((NE, 5)); c[:, corr] = (sb - sread)[:, corr]
        with torch.no_grad(): ret = model_returns(C.to_t(hbase + c @ Lift.T)).numpy()
    ch = ret.argmax(1); return float((best - Rt_cand[ii, ch]).mean())
def shapley(hbase, sread):
    P = ['pos', 'vel', 'mu', 'dyn']; vals = {}
    for k in range(5):
        for S in itertools.combinations(P, k): vals[frozenset(S)] = regret_for(set(S), hbase, sread)
    phi = {}
    for v in P:
        o = [p for p in P if p != v]; s = 0
        for k in range(4):
            for S in itertools.combinations(o, k):
                wgt = math.factorial(k) * math.factorial(3 - k) / math.factorial(4)
                s += wgt * (vals[frozenset(S)] - vals[frozenset(S) | {v}])
        phi[v] = s
    return phi, vals[frozenset()], vals[frozenset(P)], {','.join(sorted(k)) or 'none': v for k, v in vals.items()}
phi, tot, rem, vals = shapley(h0[ep], read)
# planted control: bias the model's position belief by +0.15 in x (edit along lift); reread accordingly
bias = np.zeros((NE, 5)); bias[:, 0] = np.where(sb[:, 0] < 0.5, 0.15, -0.15)
hb = h0[ep] + bias @ Lift.T; readb = read + bias
phi_b, tot_b, rem_b, _ = shapley(hb, readb)
R['P2'] = dict(shapley=phi, total_regret=tot, regret_all_corrected=rem, shapley_sum=sum(phi.values()), coalition_values=vals,
               planted_x_bias=dict(shapley=phi_b, total_regret=tot_b, delta_phi={k: phi_b[k] - phi[k] for k in phi}, delta_total=tot_b - tot),
               belief_read_rmse={n: float(np.sqrt(((read[:, j] - sb[:, j]) ** 2).mean())) for j, n in enumerate(names)})
print('P2', json.dumps(R['P2'], indent=0)[:2000], flush=True)

# ---------------- P3 why A not B ----------------
def tstep(s, a):  # torch PushBall step (matches step_np), s (...,5)
    x, y, u, w, mu = s.unbind(-1); d = 1 - mu * C.DT
    u = d * u + a[..., 0] * C.DT; w = d * w + a[..., 1] * C.DT; x = x + u * C.DT; y = y + w * C.DT
    for _ in range(3):
        lo, hi = x < 0, x > 1; x = torch.where(lo, -x, x); x = torch.where(hi, 2 - x, x); u = torch.where(lo | hi, -u, u)
        lo, hi = y < 0, y > 1; y = torch.where(lo, -y, y); y = torch.where(hi, 2 - y, y); w = torch.where(lo | hi, -w, w)
    return torch.stack([x, y, u, w, mu], -1)
def Rworld(s, a, g):
    for k in range(a.shape[-2]): s = tstep(s, a[..., k, :])
    return -torch.linalg.norm(s[..., :2] - g, dim=-1)
def Rmodel(h, a, g):
    for k in range(a.shape[-2]): h = m.F(h, a[..., k, :])
    return -torch.linalg.norm(m.dec(h) - g, dim=-1)
with torch.no_grad(): Rm_all = model_returns(C.to_t(h0[ep])).numpy()
chA = Rm_all.argmax(1); P3 = {}
for bname, chB in [('B=world_best', Rt_cand.argmax(1)), ('B=model_runner_up', np.argsort(-Rm_all, 1)[:, 1])]:
    NS = 32; al = torch.linspace(0, 1, NS + 1)[:-1] + 0.5 / NS
    rows = []
    for e in range(NE):
        if chA[e] == chB[e]: continue
        uA, uB = Ct[e, chA[e]], Ct[e, chB[e]]; path = (uB[None] + al[:, None, None] * (uA - uB)[None]).clone().requires_grad_(True)
        g = C.to_t(goals[e])
        rm_ = Rmodel(C.to_t(h0[ep[e]])[None].repeat(NS, 1), path, g); gm = torch.autograd.grad(rm_.sum(), path)[0]
        rw_ = Rworld(torch.as_tensor(sb[e], dtype=torch.float32)[None].repeat(NS, 1), path, g); gw = torch.autograd.grad(rw_.sum(), path)[0]
        attr_m = ((gm.mean(0)) * (uA - uB)).sum(-1).numpy(); attr_w = ((gw.mean(0)) * (uA - uB)).sum(-1).numpy()
        mhat = Rm_all[e, chA[e]] - Rm_all[e, chB[e]]; mtrue = Rt_cand[e, chA[e]] - Rt_cand[e, chB[e]]
        rows.append(dict(mhat=float(mhat), mtrue=float(mtrue), sum_attr_m=float(attr_m.sum()), sum_attr_w=float(attr_w.sum()),
                         corr_attr=float(np.corrcoef(attr_m, attr_w)[0, 1]) if attr_w.std() > 0 else float('nan'), err_attr=(attr_m - attr_w).tolist()))
    mh = np.array([r['mhat'] for r in rows]); mt = np.array([r['mtrue'] for r in rows])
    sm_ = np.array([r['sum_attr_m'] for r in rows]); sw_ = np.array([r['sum_attr_w'] for r in rows]); ca = np.array([r['corr_attr'] for r in rows])
    EA = np.array([r['err_attr'] for r in rows]); flip = mt < 0
    P3[bname] = dict(n_pairs=len(rows), completeness_model_max_abs=float(np.abs(sm_ - mh).max()), completeness_world_median_abs=float(np.median(np.abs(sw_ - mt))),
                     completeness_world_frac_abs_gt_0p01=float((np.abs(sw_ - mt) > 0.01).mean()),
                     frac_decided_by_error=float(flip.mean()), mean_pred_margin=float(mh.mean()), mean_true_margin=float(mt.mean()),
                     median_corr_attr=float(np.nanmedian(ca)), frac_corr_positive=float(np.nanmean(ca > 0)),
                     median_corr_attr_when_flipped=float(np.nanmedian(ca[flip])) if flip.any() else None,
                     median_corr_attr_when_not_flipped=float(np.nanmedian(ca[~flip])) if (~flip).any() else None,
                     error_attr_by_step_abs_mean=np.abs(EA).mean(0).tolist())
R['P3'] = P3
print('P3', json.dumps(P3, indent=0), flush=True)
R['timing_s'] = time.time() - t_start
json.dump(R, open(f'experiments/new_methods_dp/pushball_decision_s{seed}_lam{LAM}.json', 'w'), indent=1)
print('done', R['timing_s'])
