"""Decision-side methods on PushBall (Case A RSSM, test split, t0=24, random goals, 256 fixed AR(1) candidates, H=10).
  DJ  decision Jacobian of the MPPI-smoothed planner (lam=0.1): model (autograd) vs world (central differences);
      per-variable sensitivities through the probe lift; dark fraction; planted dark control; simulator-as-model
      positive control; untrained twin.
  SH  Shapley regret attribution over {pos, vel, mu, dyn} for the Case A argmax planner; interaction indices;
      planted +-0.15 x-belief bias; shuffled-truth placebo.
  CT  contrastive 'why A not B' attribution with world check; quadrature/contact diagnosis; planted models.
Usage: python run_decision.py SEED -> out/novel_counterfactual_parts/decision_s{SEED}.json"""
import os, sys, json, time, itertools
import numpy as np, torch
import pb
from pb import C, A, CC
torch.set_num_threads(int(os.environ.get('THREADS', 2)))
seed = int(sys.argv[1]); t_start = time.time()
NE, NC, HP, LAM = int(os.environ.get('NE', 400)), 256, 10, 0.1
E = pb.setup(seed); m, mu_, te, probe, Wall, Lift = E['m'], E['u'], E['te'], E['probe'], E['W'], E['Lift']
for p_ in list(m.parameters()) + list(mu_.parameters()): p_.requires_grad_(False)
rng = np.random.default_rng(4000 + seed)
N = len(te['obs']); h0 = E['Hte'][:, pb.T0]; s0 = te['states'][:, pb.T0]
ep = rng.choice(N, NE, replace=False); goals = rng.uniform(0.1, 0.9, (NE, 2))
cand = np.stack([C.gen_actions(rng, NC, HP) for _ in range(NE)]); Ct = C.to_t(cand); G = C.to_t(goals)
sb = s0[ep]; hb0 = h0[ep]; R = {}; names = ['x', 'y', 'u', 'w', 'mu']
B_BOOT = 1000
SAVE = {}


def model_returns(mod, hz):
    a = Ct.reshape(NE * NC, HP, 2); p = pb.model_final_pos(mod, hz.repeat_interleave(NC, 0), a).reshape(NE, NC, 2)
    return -torch.linalg.norm(p - G[:, None], dim=-1)


def true_returns(s):
    Tr, _ = C.rollout_np(np.repeat(s, NC, 0), cand.reshape(NE * NC, HP, 2))
    return -np.linalg.norm(Tr[:, -1, :2].reshape(NE, NC, 2) - goals[:, None], axis=-1)


def mppi(ret):
    ret = torch.as_tensor(ret); return CC.mppi_mean(ret, Ct[:, :, 0].to(ret.dtype), LAM)


def stat_boot(fn, n=NE):
    lo, hi = pb.boot(fn, n, seed=seed, B=B_BOOT); return [float(lo), float(hi)] if np.ndim(lo) == 0 else [lo.tolist(), hi.tolist()]


# ======================================================================== DJ
def jac_model(mod, hz0, planted=None):
    hz = C.to_t(hz0).clone().requires_grad_(True)
    r = model_returns(mod, hz)
    if planted is not None:                                     # + kappa * r^T (z - z0) * (u_i0 . e): zero at z0
        kap, rv, e = planted
        r = r + kap * ((hz - C.to_t(hz0)) @ C.to_t(rv))[:, None] * (Ct[:, :, 0] @ C.to_t(e))
    a, w = mppi(r)
    J = torch.stack([torch.autograd.grad(a[:, i].sum(), hz, retain_graph=True)[0] for i in range(2)], 1)
    return J.numpy(), a.detach().numpy(), w.detach()


J, a_m, w_m = jac_model(m, hb0)
# covariance identity check on 5 episodes
chk = []
for e in range(5):
    hrep = C.to_t(hb0[e])[None].repeat(NC, 1).clone().requires_grad_(True)     # one copy per candidate
    p = pb.model_final_pos(m, hrep, Ct[e]); r_ = -torch.linalg.norm(p - G[e], dim=-1)
    gR = torch.autograd.grad(r_.sum(), hrep)[0]                                  # row i = dR_i/dz
    w = torch.softmax(r_ / LAM, 0).detach()
    cov = CC.mppi_jacobian(w, Ct[e, :, 0], gR, LAM).numpy()
    chk.append(float(np.abs(cov - J[e]).max() / (np.abs(J[e]).max() + 1e-12)))
Jv_m = J @ Lift
eps = 1e-3; Jv_w = np.zeros((NE, 2, 5))
for v in range(5):
    sp, sm = sb.copy(), sb.copy(); sp[:, v] += eps; sm[:, v] -= eps
    Jv_w[:, :, v] = ((mppi(true_returns(sp))[0] - mppi(true_returns(sm))[0]) / (2 * eps)).numpy()
Jv_w2 = np.zeros((NE, 2, 5)); eps2 = 1e-2                       # wider central difference (averages contact jumps)
for v in range(5):
    sp, sm = sb.copy(), sb.copy(); sp[:, v] += eps2; sm[:, v] -= eps2
    Jv_w2[:, :, v] = ((mppi(true_returns(sp))[0] - mppi(true_returns(sm))[0]) / (2 * eps2)).numpy()
a_w, w_w = mppi(true_returns(sb))
# positive control: the simulator used as the 'model' (latent = true state, lift = identity), autograd vs FD
sz = torch.as_tensor(sb).clone().requires_grad_(True)
Tr = pb.sim_final(sz.repeat_interleave(NC, 0), Ct.double().reshape(NE * NC, HP, 2)).reshape(NE, NC, 5)
a_s, _ = CC.mppi_mean(-torch.linalg.norm(Tr[..., :2] - G.double()[:, None], dim=-1), Ct.double()[:, :, 0], LAM)
Jv_s = torch.stack([torch.autograd.grad(a_s[:, i].sum(), sz, retain_graph=True)[0] for i in range(2)], 1).numpy()
# wall flag: any candidate trajectory from this state touches a wall (FD crosses contacts)
_, cl = C.rollout_np(np.repeat(sb, NC, 0), cand.reshape(NE * NC, HP, 2)); wall_frac = cl.reshape(NE, NC, HP).any(-1).mean(1)


def per_var(Jm, Jw, idx):
    out = {}
    for v, n in enumerate(names):
        jm, jw = Jm[idx][:, :, v].ravel(), Jw[idx][:, :, v].ravel()
        out[n] = (np.abs(jm).mean(), np.abs(jw).mean(), np.abs(jm).mean() / np.abs(jw).mean(), np.corrcoef(jm, jw)[0, 1],
                  np.median(np.abs(jm)) / np.median(np.abs(jw)))
    return out


def per_var_full(Jm, Jw):
    pv = per_var(Jm, Jw, allidx)
    ci = stat_boot(lambda i: np.array([[q[2], q[3], q[4]] for q in per_var(Jm, Jw, i).values()]))
    return {n: dict(mean_abs_model=float(q[0]), mean_abs_world=float(q[1]), ratio_model_over_world=float(q[2]), corr=float(q[3]),
                    median_ratio=float(q[4]), ratio_ci95=[ci[0][k][0], ci[1][k][0]], corr_ci95=[ci[0][k][1], ci[1][k][1]],
                    median_ratio_ci95=[ci[0][k][2], ci[1][k][2]]) for k, (n, q) in enumerate(pv.items())}


allidx = np.arange(NE)
dark = CC.dark_fraction(J, Wall)
Qw, _ = np.linalg.qr(Wall); Pw = Qw @ Qw.T
idx2 = rng.choice(N, (NE, 8)); dh = h0[idx2] - hb0[:, None]
full = np.einsum('eij,ekj->eki', J, dh); proj = np.einsum('eij,ekj->eki', J @ Pw, dh)
def r2nat(i): f, p_ = full[i], proj[i]; return 1 - ((f - p_) ** 2).sum() / ((f - f.mean((0, 1))) ** 2).sum()
rnd = rng.normal(size=(64, 50)); rnd /= np.linalg.norm(rnd, axis=0)
sens_rand = float(np.linalg.norm(J @ rnd, axis=1).mean())
sens_lift = {n: float(np.linalg.norm(J @ (Lift[:, v] / np.linalg.norm(Lift[:, v])), axis=1).mean()) for v, n in enumerate(names)}
# planted dark control: direction r orthogonal to the probe span, kappa chosen so the planted part ~ |J|
rv = (np.eye(64) - Pw) @ rng.normal(size=64); rv /= np.linalg.norm(rv); e2 = np.array([1.0, 0.0])
cov_u = torch.einsum('en,eni,enj->eij', w_m, Ct[:, :, 0] - torch.as_tensor(a_m)[:, None], Ct[:, :, 0] - torch.as_tensor(a_m)[:, None]).numpy()
kap = float(LAM * np.median(np.linalg.norm(J, axis=(1, 2))) / np.median(np.linalg.norm(cov_u @ e2, axis=1)))
Jp, _, _ = jac_model(m, hb0, planted=(kap, rv, e2))
Gp = (kap / LAM) * np.einsum('eij,j,k->eik', cov_u, e2, rv)           # predicted planted Jacobian
dark_p = CC.dark_fraction(Jp, Wall)
dark_p_pred = ((((J + Gp) @ (np.eye(64) - Pw)) ** 2).sum((1, 2)) / ((J + Gp) ** 2).sum((1, 2)))
# negative control: untrained twin (its own probe)
Hu_tr = A.filt(mu_, {k: v[:1500] for k, v in E['tr'].items()}); Hu_te = A.filt(mu_, te)
pu = A.Ridge().fit(A.flat(Hu_tr), A.flat(E['tr']['states'][:1500]), rng=np.random.default_rng(0))
Ju, a_u, w_u = jac_model(mu_, Hu_te[ep, pb.T0])
R['DJ'] = dict(lam=LAM, n=NE, ess_model_median=float(np.median(CC.ess(w_m).numpy())), ess_world_median=float(np.median(CC.ess(w_w).numpy())),
               covariance_identity_max_rel_err=max(chk),
               per_variable=per_var_full(Jv_m, Jv_w),                     # world = central differences eps=1e-3
               per_variable_vs_fd_wide=per_var_full(Jv_m, Jv_w2),          # world = central differences eps=1e-2
               per_variable_vs_pathwise=per_var_full(Jv_m, Jv_s),          # world = autograd through the simulator
               sim_pathwise_vs_fd=per_var_full(Jv_s, Jv_w), sim_pathwise_vs_fd_wide=per_var_full(Jv_s, Jv_w2),
               first_action_corr=float(np.corrcoef(a_m.ravel(), a_w.numpy().ravel())[0, 1]),
               first_action_corr_ci95=stat_boot(lambda i: np.corrcoef(a_m[i].ravel(), a_w.numpy()[i].ravel())[0, 1]),
               dark_fraction_mean=float(dark.mean()), dark_fraction_ci95=stat_boot(lambda i: dark[i].mean()),
               dark_fraction_random_baseline=59 / 64,
               natural_R2_probe_span=float(r2nat(allidx)), natural_R2_ci95=stat_boot(r2nat),
               sens_random_dir=sens_rand, sens_probe_lift=sens_lift,
               frac_candidates_with_contact_mean=float(wall_frac.mean()),
               planted_dark=dict(kappa=kap, dark_measured=float(dark_p.mean()), dark_predicted=float(dark_p_pred.mean()),
                                 max_abs_err_jacobian=float(np.abs(Jp - (J + Gp)).max()), dark_unplanted=float(dark.mean())),
               untrained=dict(dark_fraction_mean=float(CC.dark_fraction(Ju, pu.W).mean()),
                              first_action_corr=float(np.corrcoef(a_u.ravel(), a_w.numpy().ravel())[0, 1]),
                              mean_abs_J=float(np.abs(Ju).mean()), trained_mean_abs_J=float(np.abs(J).mean())))
SAVE.update(Jv_m=Jv_m, Jv_w=Jv_w, Jv_w2=Jv_w2, Jv_s=Jv_s, dark=dark, a_m=a_m, a_w=a_w.numpy(), full=full, proj=proj)
print('t', time.time() - t_start); print('DJ', json.dumps(R['DJ'], default=float)[:2500], flush=True)

# ======================================================================== SH
read = probe.predict(hb0); read[:, :2] = np.clip(read[:, :2], 0, 1); read[:, 4] = np.clip(read[:, 4], 0.05, 4)
groups = {'pos': [0, 1], 'vel': [2, 3], 'mu': [4]}; PL = ['pos', 'vel', 'mu', 'dyn']
Rt = true_returns(sb); best = Rt.max(1); ii = np.arange(NE)


def regret_vec(S, hbase, sread, target):
    corr = [j for g in ['pos', 'vel', 'mu'] if g in S for j in groups[g]]
    if 'dyn' in S:
        s = sread.copy(); s[:, corr] = target[:, corr]; ret = true_returns(s)
    else:
        c = np.zeros((NE, 5)); c[:, corr] = (target - sread)[:, corr]
        with torch.no_grad(): ret = model_returns(m, C.to_t(hbase + c @ Lift.T)).numpy()
    return best - Rt[ii, ret.argmax(1)]


def game(hbase, sread, target):
    vals = {S: regret_vec(S, hbase, sread, target) for S in CC.coalitions(PL)}       # per-episode regrets
    phi = CC.shapley_regret(vals, PL)                                                 # per-episode phi
    gain = {S: vals[frozenset()] - vals[S] for S in vals}
    inter = CC.shapley_interaction(gain, PL)
    return vals, phi, inter


def summ(vals, phi, inter):
    o = dict(total=float(vals[frozenset()].mean()), all_corrected=float(vals[frozenset(PL)].mean()),
             phi={p: float(phi[p].mean()) for p in PL}, efficiency_err=float(np.abs(sum(phi.values()) - vals[frozenset()] + vals[frozenset(PL)]).max()),
             interaction={f'{a}x{b}': float(v.mean()) for (a, b), v in inter.items()},
             coalition={','.join(sorted(S)) or 'none': float(v.mean()) for S, v in vals.items()})
    o['phi_ci95'] = {p: stat_boot(lambda i, p=p: phi[p][i].mean()) for p in PL}
    o['share'] = {p: o['phi'][p] / o['total'] for p in PL}
    o['interaction_ci95'] = {f'{a}x{b}': stat_boot(lambda i, v=v: v[i].mean()) for (a, b), v in inter.items()}
    o['total_ci95'] = stat_boot(lambda i: vals[frozenset()][i].mean())
    for key, S in [('dyn_only', {'dyn'}), ('dyn_vel_mu', {'dyn', 'vel', 'mu'}), ('vel_mu', {'vel', 'mu'})]:
        d = vals[frozenset()] - vals[frozenset(S)]
        o[f'gain_{key}'] = float(d.mean()); o[f'gain_{key}_ci95'] = stat_boot(lambda i, d=d: d[i].mean())
    return o


vals, phi, inter = game(hb0, read, sb)
R['SH'] = dict(base=summ(vals, phi, inter), belief_read_rmse={n: float(np.sqrt(((read[:, j] - sb[:, j]) ** 2).mean())) for j, n in enumerate(names)})
bias = np.zeros((NE, 5)); bias[:, 0] = np.where(sb[:, 0] < 0.5, 0.15, -0.15)
vb, pb_, ib = game(hb0 + bias @ Lift.T, read + bias, sb)
dphi = {p: pb_[p] - phi[p] for p in PL}; dtot = vb[frozenset()] - vals[frozenset()]
R['SH']['planted_x_bias'] = dict(summary=summ(vb, pb_, ib), delta_total=float(dtot.mean()), delta_total_ci95=stat_boot(lambda i: dtot[i].mean()),
                                 delta_phi={p: float(dphi[p].mean()) for p in PL},
                                 recovery_pos=float(dphi['pos'].mean() / dtot.mean()),
                                 recovery_pos_ci95=stat_boot(lambda i: dphi['pos'][i].mean() / dtot[i].mean()))
# placebo: 'correct' velocity to another episode's true velocity (a wrong correction); credit must not be positive
tgt = sb.copy(); perm = rng.permutation(NE); tgt[:, 2:4] = sb[perm, 2:4]
vp, pp, ip = game(hb0, read, tgt)
R['SH']['placebo_shuffled_velocity'] = dict(phi_vel=float(pp['vel'].mean()), phi_vel_ci95=stat_boot(lambda i: pp['vel'][i].mean()),
                                            phi=dict((p, float(pp[p].mean())) for p in PL), total=float(vp[frozenset()].mean()))
for p in PL: SAVE[f'phi_{p}'] = phi[p]; SAVE[f'dphi_{p}'] = dphi[p]; SAVE[f'placebo_phi_{p}'] = pp[p]
SAVE['dtot'] = dtot
for (a_, b_), v in inter.items(): SAVE[f'I_{a_}x{b_}'] = v
for S_, v in vals.items(): SAVE['v_' + ('_'.join(sorted(S_)) or 'none')] = v
print('t', time.time() - t_start); print('SH', json.dumps(R['SH'], default=float)[:3000], flush=True)

# ======================================================================== CT
def Rmodel_factory(e):
    h_ = C.to_t(hb0[e])[None]; g = G[e]
    return lambda path: -torch.linalg.norm(pb.model_final_pos(m, h_.repeat(path.shape[0], 1), path) - g, dim=-1)


def Rworld_factory(e, gain0=1.0):
    s_ = torch.as_tensor(sb[e], dtype=torch.float64)[None]; g = G[e].double()
    def f(path):
        p = path.double().clone()
        if gain0 != 1.0: p = torch.cat([p[:, :1] * gain0, p[:, 1:]], 1)
        return -torch.linalg.norm(pb.sim_final(s_.repeat(path.shape[0], 1), p)[:, :2] - g, dim=-1)
    return f


def path_contact(e, uA, uB, n=64):
    al = (np.arange(n) + 0.5) / n; P = uB.numpy()[None] + al[:, None, None] * (uA - uB).numpy()[None]
    _, cl = C.rollout_np(np.repeat(sb[e][None], n, 0), P); return bool(cl.any())


def contrast(model_fac, Rm_all, world_ns=(32, 256)):
    global SAVE_CT
    SAVE_CT = {}
    chA = Rm_all.argmax(1); res = {}
    for bname, chB in [('vs_world_best', Rt.argmax(1)), ('vs_model_runner_up', np.argsort(-Rm_all, 1)[:, 1])]:
        rows = []
        for e in range(NE):
            if chA[e] == chB[e]: continue
            uA, uB = Ct[e, chA[e]], Ct[e, chB[e]]
            am, mm = CC.path_attribution(model_fac(e), uA, uB, 32)
            aw, mw = CC.path_attribution(Rworld_factory(e), uA.double(), uB.double(), world_ns[0])
            aw2, _ = CC.path_attribution(Rworld_factory(e), uA.double(), uB.double(), world_ns[1])
            rows.append(dict(mhat=mm, mtrue=mw, cm=abs(am.sum() - mm), cw=abs(aw.sum() - mw), cw2=abs(aw2.sum() - mw),
                             corr=np.corrcoef(am, aw)[0, 1] if aw.std() > 0 and am.std() > 0 else np.nan,
                             err=am - aw, contact=path_contact(e, uA, uB), jump=mw - aw2.sum()))
        if len(rows) < 3: res[bname] = dict(n_pairs=len(rows)); continue
        mh = np.array([r['mhat'] for r in rows]); mt = np.array([r['mtrue'] for r in rows]); ca = np.array([r['corr'] for r in rows])
        EA = np.array([r['err'] for r in rows]); flip = (mh * mt) < 0; con = np.array([r['contact'] for r in rows])
        cw = np.array([r['cw'] for r in rows]); cw2 = np.array([r['cw2'] for r in rows]); n = len(rows)
        SAVE_CT[bname] = dict(flip=flip, corr=ca, EA=EA, contact=con)
        res[bname] = dict(n_pairs=n, completeness_model_max=float(max(r['cm'] for r in rows)),
                          completeness_world_frac_gt_0p01_q32=float((cw > 0.01).mean()), completeness_world_frac_gt_0p01_q256=float((cw2 > 0.01).mean()),
                          frac_path_with_contact=float(con.mean()),
                          completeness_world_frac_gt_0p01_q256_contact=float((cw2[con] > 0.01).mean()) if con.any() else None,
                          completeness_world_frac_gt_0p01_q256_nocontact=float((cw2[~con] > 0.01).mean()) if (~con).any() else None,
                          contact_jump_abs_mean_contact=float(np.abs([r['jump'] for r, c in zip(rows, con) if c]).mean()) if con.any() else None,
                          contact_jump_abs_max_nocontact=float(np.abs([r['jump'] for r, c in zip(rows, con) if not c]).max()) if (~con).any() else None,
                          frac_decided_by_error=float(flip.mean()), frac_decided_by_error_ci95=stat_boot(lambda i: flip[i].mean(), n),
                          median_corr=float(np.nanmedian(ca)),
                          median_corr_right=float(np.nanmedian(ca[~flip])) if (~flip).any() else None,
                          median_corr_flipped=float(np.nanmedian(ca[flip])) if flip.any() else None,
                          median_corr_right_ci95=stat_boot(lambda i: np.nanmedian(ca[i][~flip[i]]), n) if (~flip).sum() > 5 else None,
                          median_corr_flipped_ci95=stat_boot(lambda i: np.nanmedian(ca[i][flip[i]]), n) if flip.sum() > 5 else None,
                          median_corr_nocontact_right=float(np.nanmedian(ca[~flip & ~con])) if (~flip & ~con).any() else None,
                          median_corr_nocontact_flipped=float(np.nanmedian(ca[flip & ~con])) if (flip & ~con).any() else None,
                          err_by_step=np.abs(EA).mean(0).tolist(), err_share_step3=float(np.abs(EA[:, 3]).sum() / max(np.abs(EA).sum(), 1e-300)), err_share_step0=float(np.abs(EA[:, 0]).sum() / np.abs(EA).sum()),
                          err_share_step0_ci95=stat_boot(lambda i: np.abs(EA[i, 0]).sum() / np.abs(EA[i]).sum(), n))
    return res


with torch.no_grad(): Rm_all = model_returns(m, C.to_t(hb0)).numpy()
R['CT'] = dict(trained=contrast(Rmodel_factory, Rm_all))
for b_, d_ in SAVE_CT.items():
    for k_, v_ in d_.items(): SAVE[f'ct_{b_}_{k_}'] = v_
print('t', time.time() - t_start); print('CT trained', json.dumps(R['CT']['trained'], default=float)[:2500], flush=True)
# planted models built from the simulator: exact model (negative control) and a first-action gain of 0.5 (positive)
# planted_step3: model return = true return + C3 * u_{3,x}; its error lives on plan step 3 only (exact share 1)
C3 = 0.05
def planted_fac(e, c3):
    f = Rworld_factory(e)
    return lambda path: f(path) + c3 * path[:, 3, 0].double()
for tag, c3 in [('planted_exact_sim', 0.0), ('planted_step3_error', C3)]:
    Rp = Rt + c3 * cand[:, :, 3, 0]
    sub = contrast(lambda e, c3=c3: planted_fac(e, c3), Rp)
    R['CT'][tag] = {k: {kk: sub[k].get(kk) for kk in ['n_pairs', 'frac_decided_by_error', 'frac_decided_by_error_ci95', 'median_corr', 'err_by_step', 'err_share_step0', 'err_share_step0_ci95', 'err_share_step3', 'completeness_model_max']} for k in sub}
    print(tag, json.dumps(R['CT'][tag], default=float)[:1200], flush=True)
R['timing_s'] = time.time() - t_start
np.savez_compressed(f'{pb.PARTS}/decision_s{seed}_arrays.npz', **SAVE)
json.dump(R, open(f'{pb.PARTS}/decision_s{seed}.json', 'w'), indent=1, default=float)
print('done', R['timing_s'])
