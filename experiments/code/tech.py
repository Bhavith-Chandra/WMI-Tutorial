"""Techniques T1-T6 on the existing RSSM models (seeds 0-2, no retraining).
Usage: python tech.py  -> out/tech.pkl (all seeds), then aggregate_tech.py"""
import os, time, pickle
import numpy as np, torch
from torch.func import jacrev, vmap
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
import common as C
from train import load_data
import analysis as A

OUT = A.OUT
torch.set_num_threads(int(os.environ.get('THREADS', 2)))
DT = C.DT; VARS = A.VARS
T0, KT = 24, 16
t_start = time.time()
data = load_data(); tr, te, ho = data['train'], data['test'], data['heldout']; ntr = 1500
trs = {k: v[:ntr] for k, v in tr.items()}
SIG = A.flat(tr['states'][:ntr]).std(0)                     # per-variable std (x,y,u,w,mu)
rng0 = np.random.default_rng(0)


def filt(m, obs, mask, acts):
    with torch.no_grad(): return m.filter(C.to_t(obs), C.to_t(mask), C.to_t(acts)).numpy()


def imag(m, h, acts):
    with torch.no_grad(): return m.imagine(C.to_t(h), C.to_t(acts)).numpy()


def dec(m, H):
    with torch.no_grad(): return m.dec(C.to_t(H)).numpy()


def wall_dist(p): return np.minimum(np.minimum(p[..., 0], 1 - p[..., 0]), np.minimum(p[..., 1], 1 - p[..., 1]))


# ---------------- T1 helpers ----------------
def fit_law(P, acts, start_pos):
    """P: positions (N,K,2) of states t0+1..t0+K ; acts (N,K+1,2) actions a_{t0}..; returns per-episode mu_hat, and restitution events."""
    Pf = np.concatenate([start_pos[:, None], P], 1)                 # positions t0..t0+K
    v = np.diff(Pf, axis=1) / DT                                    # velocity of states t0+1..t0+K  (index j -> state t0+1+j)
    N, Kv, _ = v.shape
    near = wall_dist(Pf[:, 1:]) < 0.08                              # state near wall
    mu_hat = np.full(N, np.nan); e_ev = []
    for i in range(N):
        num = den = 0.0
        for j in range(Kv - 1):
            if near[i, j] or near[i, j + 1]: continue
            y_ = v[i, j + 1] - acts[i, j + 1] * DT                  # v_{t+1} - a_t dt  (a_t applied at state t0+1+j)
            num += (v[i, j] * y_).sum(); den += (v[i, j] ** 2).sum()
        if den > 0.5: c = num / den; mu_hat[i] = (1 - c) / DT
        c_use = (1 - mu_hat[i] * DT) if np.isfinite(mu_hat[i]) else None
        if c_use is None: continue
        for j in range(Kv - 2):
            for ax in (0, 1):
                pre = c_use * v[i, j, ax] + acts[i, j + 1, ax] * DT
                if abs(pre) < 0.1: continue
                if np.sign(v[i, j + 2, ax]) == np.sign(v[i, j, ax]): continue
                wall_close = (Pf[i, j + 2, ax] < 0.1) if v[i, j, ax] < 0 else (Pf[i, j + 2, ax] > 0.9)
                if not wall_close: continue
                e = -(v[i, j + 2, ax] - acts[i, j + 2, ax] * DT) / (c_use * pre)
                e_ev.append(e)
    return mu_hat, np.array(e_ev)


res = {s: {} for s in [0, 1, 2]}
store = {}
for seed in [0, 1, 2]:
    rng = np.random.default_rng(6000 + seed)
    m = A.load_models(seed)['trained']
    for p_ in m.parameters(): p_.requires_grad_(False)
    Htr = filt(m, trs['obs'], trs['mask'], trs['actions']); Hte = filt(m, te['obs'], te['mask'], te['actions']); Hho = filt(m, ho['obs'], ho['mask'], ho['actions'])
    p = A.Ridge().fit(A.flat(Htr), A.flat(trs['states']), rng=np.random.default_rng(0))      # filtered-state probe
    # imagined-state probes: k=1 (prior) and pooled k=1..KT
    Xk1, Yk1, Xim, Yim = [], [], [], []
    for t0f in [16, 24, 32]:
        him = imag(m, Htr[:, t0f], trs['actions'][:, t0f:t0f + KT])
        Xk1.append(him[:, 0]); Yk1.append(trs['states'][:, t0f + 1])
        Xim.append(him.reshape(-1, 64)); Yim.append(trs['states'][:, t0f + 1:t0f + 1 + KT].reshape(-1, 5))
    p_k1 = A.Ridge().fit(np.concatenate(Xk1), np.concatenate(Yk1), rng=np.random.default_rng(0))
    p_im = A.Ridge().fit(np.concatenate(Xim), np.concatenate(Yim), rng=np.random.default_rng(0))
    Wall = p.W

    # ===================== T1 imagined-physics identification =====================
    t1 = {}; t0_1, K1 = 16, 40
    for split, d, H in [('test', te, Hte), ('heldout', ho, Hho)]:
        acts = d['actions'][:, t0_1:t0_1 + K1 + 1]
        P = dec(m, imag(m, H[:, t0_1], acts[:, :K1]))                 # decoded imagined positions t0+1..t0+K
        start = d['obs'][:, t0_1].copy(); start = np.where(d['mask'][:, t0_1:t0_1 + 1] > .5, d['states'][:, t0_1, :2], start)   # anchor (obs at t0; true pos if occluded)
        mu_m, e_m = fit_law(P, acts, start)
        Ptrue, _ = C.rollout_np(d['states'][:, t0_1], acts[:, :K1]); mu_t_est, e_t = fit_law(Ptrue[..., :2], acts, d['states'][:, t0_1, :2])
        mu_true = d['states'][:, 0, 4]; ok = np.isfinite(mu_m)
        # action-free variant: imagine with zero actions (removes confounding by the model's action under-response, A3)
        Pz = dec(m, imag(m, H[:, t0_1], np.zeros_like(acts[:, :K1]))); mu_z, e_z = fit_law(Pz, np.zeros_like(acts), start)
        Pzt, _ = C.rollout_np(d['states'][:, t0_1], np.zeros_like(acts[:, :K1])); mu_zt, _ = fit_law(Pzt[..., :2], np.zeros_like(acts), d['states'][:, t0_1, :2])
        okz = np.isfinite(mu_z)
        null_fit = dict(n_fit=int(okz.sum()), mu_hat_mean=float(np.nanmean(mu_z)), corr_vs_true=float(np.corrcoef(mu_z[okz], mu_true[okz])[0, 1]),
                        slope_on_true=float(np.polyfit(mu_true[okz], mu_z[okz], 1)[0]), mae=float(np.abs(mu_z[okz] - mu_true[okz]).mean()),
                        estimator_check_on_true_traj_mae=float(np.nanmean(np.abs(mu_zt - mu_true))),
                        restitution_median=float(np.median(e_z)) if len(e_z) else None, restitution_n=int(len(e_z)))
        t1[split] = dict(n_fit=int(ok.sum()), mu_true_mean=float(mu_true[ok].mean()), mu_hat_model_mean=float(np.nanmean(mu_m)),
                         mu_hat_model_median=float(np.nanmedian(mu_m)),
                         corr_mu_hat_vs_true=float(np.corrcoef(mu_m[ok], mu_true[ok])[0, 1]),
                         slope_mu_hat_on_true=float(np.polyfit(mu_true[ok], mu_m[ok], 1)[0]),
                         mae_mu=float(np.abs(mu_m[ok] - mu_true[ok]).mean()),
                         estimator_check_on_true_traj=dict(mae=float(np.nanmean(np.abs(mu_t_est - mu_true))), corr=float(np.corrcoef(mu_t_est[np.isfinite(mu_t_est)], mu_true[np.isfinite(mu_t_est)])[0, 1])),
                         null_action_fit=null_fit,
                         restitution_model=dict(n=int(len(e_m)), median=float(np.median(e_m)) if len(e_m) else None, iqr=[float(np.percentile(e_m, 25)), float(np.percentile(e_m, 75))] if len(e_m) else None),
                         restitution_estimator_on_true=dict(n=int(len(e_t)), median=float(np.median(e_t)) if len(e_t) else None, iqr=[float(np.percentile(e_t, 25)), float(np.percentile(e_t, 75))] if len(e_t) else None))
        store[('T1', seed, split)] = (mu_true, mu_m, mu_t_est, mu_z)
    res[seed]['T1'] = t1; print(seed, 'T1', flush=True)

    # ===================== T2 metamorphic tests =====================
    acts = te['actions'][:, T0:T0 + KT]
    base = dec(m, imag(m, Hte[:, T0], acts))
    # noise floor: fresh observation noise
    obs_rn = np.where(te['mask'][..., None] > .5, 0, te['states'][..., :2] + rng.normal(0, C.OBS_NOISE, te['obs'].shape))
    Hrn = filt(m, obs_rn, te['mask'], te['actions']); rn = dec(m, imag(m, Hrn[:, T0], acts))
    floor = np.linalg.norm(rn - base, axis=-1)                      # (N,K)
    # (a) mirror x -> 1-x, a_x -> -a_x (occluder band is symmetric)
    om = te['obs'].copy(); om[..., 0] = np.where(te['mask'] > .5, 0, 1 - om[..., 0]); am = te['actions'].copy(); am[..., 0] *= -1
    Hm = filt(m, om, te['mask'], am); pm = dec(m, imag(m, Hm[:, T0], am[:, T0:T0 + KT])); pm[..., 0] = 1 - pm[..., 0]
    v_mirror = np.linalg.norm(pm - base, axis=-1)
    # (b) translation in y by +0.05 (occluder independent of y), only episodes far from y-walls throughout
    dy = 0.05; S = te['states']
    fut, _ = C.rollout_np(S[:, T0], acts)
    yy = np.concatenate([S[:, :T0 + 1, 1], fut[..., 1]], 1)
    far = (yy.min(1) > 0.03) & (yy.max(1) < 0.97 - dy)   # no y-wall interaction in original or shifted episode (up to t0+K)
    ot = te['obs'].copy(); ot[..., 1] = np.where(te['mask'] > .5, 0, ot[..., 1] + dy)
    Ht = filt(m, ot, te['mask'], te['actions']); pt = dec(m, imag(m, Ht[:, T0], acts)); pt[..., 1] -= dy
    v_trans = np.linalg.norm(pt - base, axis=-1)
    # (c) action-null: zero actions; imagined velocity must not grow and must keep direction (away from walls)
    pz = dec(m, imag(m, Hte[:, T0], np.zeros_like(acts)))
    vz = np.diff(pz, axis=1) / DT; sp = np.linalg.norm(vz, axis=-1)
    nearz = wall_dist(pz[:, 1:]) < 0.1
    grow = (sp[:, 1:] > sp[:, :-1] + 0.02) & ~nearz[:, 1:] & ~nearz[:, :-1]
    cosang = (vz[:, 1:] * vz[:, :-1]).sum(-1) / (sp[:, 1:] * sp[:, :-1] + 1e-9)
    turn = np.degrees(np.arccos(np.clip(cosang, -1, 1))); turn = np.where(~nearz[:, 1:] & ~nearz[:, :-1] & (sp[:, :-1] > 0.05), turn, np.nan)
    # implied decay from consecutive speeds under null action (should equal 1 - mu dt)
    ratio = np.where(~nearz[:, 1:] & (sp[:, :-1] > 0.05), sp[:, 1:] / np.maximum(sp[:, :-1], 1e-6), np.nan)
    true_ratio = 1 - S[:, 0, 4] * DT
    # (d) composition: closed loop feeding own decoded predictions back as observations
    h = C.to_t(Hte[:, T0]); cl = []
    with torch.no_grad():
        for k in range(KT):
            hp = m.F(h, C.to_t(acts[:, k])); pk = m.dec(hp); cl.append(pk.numpy())
            e_ = m.embed(pk, torch.zeros(len(pk))); h = m.gru(torch.cat([e_, C.to_t(acts[:, k])], -1), h)
    cl = np.stack(cl, 1); v_comp = np.linalg.norm(cl - base, axis=-1)
    true_err = np.linalg.norm(base - fut[..., :2], axis=-1)        # (N,K) model error with actual actions
    wd = wall_dist(S[:, T0, :2]); grp = {'all': np.ones(len(S), bool), 'near_wall(<0.15)': wd < 0.15, 'open_table(>0.3)': wd > 0.3}
    t2 = {}
    for g, sel in grp.items():
        t2[g] = dict(n=int(sel.sum()), noise_floor_by_k=floor[sel].mean(0).tolist(), mirror_by_k=v_mirror[sel].mean(0).tolist(),
                     composition_by_k=v_comp[sel].mean(0).tolist(), true_error_by_k=true_err[sel].mean(0).tolist(),
                     translation_by_k=v_trans[sel & far].mean(0).tolist() if (sel & far).sum() > 5 else None, n_translation=int((sel & far).sum()),
                     translation_noise_floor_by_k=floor[sel & far].mean(0).tolist() if (sel & far).sum() > 5 else None,
                     null_speed_growth_frac=float(np.nanmean(np.where(~nearz[sel][:, 1:] & ~nearz[sel][:, :-1], grow[sel], np.nan))),
                     null_turn_deg_median=float(np.nanmedian(turn[sel])), null_turn_deg_p90=float(np.nanpercentile(turn[sel], 90)),
                     null_speed_ratio_median=float(np.nanmedian(ratio[sel])), null_true_ratio_median=float(np.median(true_ratio[sel])))
    res[seed]['T2'] = t2; print(seed, 'T2', flush=True)
    store[('T2', seed)] = dict(base=base, true_err=true_err, mirror=v_mirror, comp=v_comp, trans=v_trans, far=far, floor=floor, wd=wd,
                               turn=np.nanmean(np.where(np.isfinite(turn), turn, np.nan), 1), mask_t0=te['mask'][:, T0])

    # ===================== T3 controllability =====================
    KC, NC = 8, 200
    nocol = ~te['cols'][:, T0 + 1:T0 + 1 + KC].any(1); idx = np.where(nocol)[0][:NC]
    Wim = C.to_t(p_im.W); bim = C.to_t(p_im.b)
    def readout_after(hh, aa):
        x = hh[None]
        for k in range(KC): x = m.F(x, aa[k][None])
        return torch.cat([(x @ Wim + bim)[0], m.dec(x)[0]])       # 5 probe readouts + 2 decoded positions
    J = vmap(jacrev(readout_after, argnums=1))(C.to_t(Hte[idx, T0]), C.to_t(acts[idx, :KC])).numpy()   # (n,7,KC,2)
    J = J.reshape(len(idx), 7, -1)
    Dn = np.diag(1 / SIG)
    G = np.einsum('nik,njk->nij', J[:, :5], J[:, :5]); Gn = Dn @ G.mean(0) @ Dn      # normalised readout Gramian (5x5)
    # true Jacobian of s_K wrt actions (linear between collisions): finite differences on the simulator
    Jt = np.zeros((len(idx), 5, KC, 2)); s0 = S[idx, T0]; a0 = acts[idx, :KC]; ref = C.rollout_np(s0, a0)[0][:, -1]
    for k in range(KC):
        for c_ in range(2):
            a1 = a0.copy(); a1[:, k, c_] += 1e-3; Jt[:, :, k, c_] = (C.rollout_np(s0, a1)[0][:, -1] - ref) / 1e-3
    Jt = Jt.reshape(len(idx), 5, -1); Gt = Dn @ np.einsum('nik,njk->nij', Jt, Jt).mean(0) @ Dn
    t3 = dict(horizon=KC, n=int(len(idx)), model_gramian_norm=Gn.tolist(), true_gramian_norm=Gt.tolist(),
              model_diag=np.diag(Gn).tolist(), true_diag=np.diag(Gt).tolist(),
              model_eig=np.sort(np.linalg.eigvalsh(Gn))[::-1].tolist(), true_eig=np.sort(np.linalg.eigvalsh(Gt))[::-1].tolist(),
              model_mu_over_u_diag=float(Gn[4, 4] / Gn[2, 2]), true_mu_over_u_diag=float(Gt[4, 4] / Gt[2, 2]),
              model_decoded_pos_gramian=np.einsum('nik,njk->nij', J[:, 5:], J[:, 5:]).mean(0).tolist(),
              true_pos_gramian=np.einsum('nik,njk->nij', Jt[:, :2], Jt[:, :2]).mean(0).tolist())
    res[seed]['T3'] = t3; print(seed, 'T3', flush=True)

    # ===================== T4 surprise decomposition =====================
    with torch.no_grad():
        Hp_tr = m.F(C.to_t(Htr[:, :-1].reshape(-1, 64)), C.to_t(trs['actions'][:, :-1].reshape(-1, 2))).numpy()
    Xj = np.concatenate([Htr[:, 8:].reshape(-1, 64), Hp_tr.reshape(ntr, -1, 64)[:, 7:].reshape(-1, 64)])
    Yj = np.concatenate([trs['states'][:, 8:].reshape(-1, 5), trs['states'][:, 8:].reshape(-1, 5)])
    pj = A.Ridge().fit(Xj, Yj, rng=np.random.default_rng(0))     # joint probe on posterior and prior states
    with torch.no_grad():
        Hp = m.F(C.to_t(Hte[:, :-1].reshape(-1, 64)), C.to_t(te['actions'][:, :-1].reshape(-1, 2))).numpy().reshape(len(S), -1, 64)
    post = (Hte[:, 1:] @ pj.W + pj.b); prior = (Hp @ pj.W + pj.b)            # states 1..T-1
    sur = np.abs(post - prior) / SIG                                            # normalised surprise per variable
    perr = np.abs(prior - S[:, 1:]) / SIG; poerr = np.abs(post - S[:, 1:]) / SIG
    mk = te['mask'][:, 1:]; mkp = te['mask'][:, :-1]; col = te['cols'][:, 1:]
    tt = np.arange(1, C.T_EP)[None].repeat(len(S), 0) >= 8
    cats = {'visible_no_contact': (mk < .5) & (mkp < .5) & ~col & tt, 'occlusion_exit': (mk < .5) & (mkp > .5) & tt,
            'wall_contact_visible': (mk < .5) & col & tt, 'occluded(sanity, =0 by construction)': (mk > .5) & tt}
    t4 = {'joint_probe_r2_posterior': C.r2(A.flat(S[:, 8:]), A.flat(Hte[:, 8:]) @ pj.W + pj.b).tolist(),
          'joint_probe_r2_prior': C.r2(S[:, 8:].reshape(-1, 5), Hp[:, 7:].reshape(-1, 64) @ pj.W + pj.b).tolist()}
    for cname, sel in cats.items():
        su = sur[sel]; t4[cname] = dict(n=int(sel.sum()), surprise_mean=su.mean(0).tolist(),
                                       surprise_share=(su.mean(0) / su.mean(0).sum()).tolist() if su.mean() > 0 else None,
                                       prior_error_mean=perr[sel].mean(0).tolist(), posterior_error_mean=poerr[sel].mean(0).tolist(),
                                       corr_surprise_vs_prior_error=[float(spearmanr(su[:, j], perr[sel][:, j])[0]) if su[:, j].std() > 0 else None for j in range(5)])
    res[seed]['T4'] = t4; print(seed, 'T4', flush=True)

    # ===================== T5 interventional graph =====================
    idx5 = np.where(~te['cols'][:, T0 + 1])[0]
    h5 = Hte[idx5, T0]; a5 = te['actions'][idx5, T0]; s5 = S[idx5, T0]
    def step_readout(hh):
        with torch.no_grad(): return m.F(C.to_t(hh), C.to_t(a5)).numpy() @ p_k1.W + p_k1.b
    r_base = step_readout(h5)
    s_base, _ = C.step_np(s5, a5)
    Gm = np.zeros((5, 5)); Gt5 = np.zeros((5, 5)); Gm_sd = np.zeros((5, 5)); Gm_abs = np.zeros((5, 5)); Gt_abs = np.zeros((5, 5)); Grand = np.zeros((5, 5)); nkeep = []
    for i in range(5):
        dlt = 0.5 * SIG[i]; c = np.zeros(5); c[i] = dlt
        e = Wall @ np.linalg.solve(Wall.T @ Wall, c)
        s_e = s5.copy(); s_e[:, i] += dlt
        nxt, ce = C.step_np(s_e, a5); keep = ~ce & (s_e[:, 0] > 0) & (s_e[:, 0] < 1) & (s_e[:, 1] > 0) & (s_e[:, 1] < 1)   # no wall interaction after the edit either
        dr = ((step_readout(h5 + e[None]) - r_base) / SIG / (dlt / SIG[i]))[keep]      # normalised response of each readable variable
        ds = ((nxt - s_base) / SIG / (dlt / SIG[i]))[keep]
        rr = rng.normal(size=(len(idx5), 64)); rr *= np.linalg.norm(e) / np.linalg.norm(rr, axis=1, keepdims=True)
        Grand[:, i] = np.abs(((step_readout(h5 + rr) - r_base) / SIG / (dlt / SIG[i]))[keep]).mean(0)
        Gm[:, i] = dr.mean(0); Gm_sd[:, i] = dr.std(0); Gt5[:, i] = ds.mean(0); Gm_abs[:, i] = np.abs(dr).mean(0); Gt_abs[:, i] = np.abs(ds).mean(0); nkeep.append(int(keep.sum()))
    # also: base persistence -- normalised response includes the "self" term (x->x' = 1 in truth)
    res[seed]['T5'] = dict(model=Gm.tolist(), model_sd=Gm_sd.tolist(), true=Gt5.tolist(), model_abs=Gm_abs.tolist(), true_abs=Gt_abs.tolist(), random_dir_abs=Grand.tolist(), n=int(len(idx5)), n_kept_per_source=nkeep,
                           note='entry [j][i] = d(readable j at t+1)/d(readable i at t), both in units of the variable std; rows/cols x,y,u,w,mu')
    print(seed, 'T5', flush=True)

store['SIG'] = SIG
# ===================== T6 auditing without a simulator =====================
t6 = {}
B = np.stack([store[('T2', s)]['base'] for s in [0, 1, 2]])            # (3,N,K,2)
TE = np.stack([store[('T2', s)]['true_err'] for s in [0, 1, 2]])
ens = B.mean(0); S = te['states']; fut, _ = C.rollout_np(S[:, T0], te['actions'][:, T0:T0 + KT])
ens_err = np.linalg.norm(ens - fut[..., :2], axis=-1)
dis = np.mean([np.linalg.norm(B[i] - B[j], axis=-1) for i, j in [(0, 1), (0, 2), (1, 2)]], 0)   # (N,K)
ep_err = ens_err.mean(1); ep_dis = dis.mean(1); hi = ep_err > np.percentile(ep_err, 75)
wd = store[('T2', 0)]['wd']; occ0 = store[('T2', 0)]['mask_t0'] > .5
t6['cross_seed'] = dict(disagreement_by_k=dis.mean(0).tolist(), ensemble_error_by_k=ens_err.mean(0).tolist(), single_seed_error_by_k=TE.mean((0, 1)).tolist(),
                        spearman_disagreement_vs_error=float(spearmanr(ep_dis, ep_err)[0]), auroc_disagreement_for_top25_error=float(roc_auc_score(hi, ep_dis)),
                        disagreement_near_wall=float(ep_dis[wd < 0.15].mean()), disagreement_open=float(ep_dis[wd > 0.3].mean()),
                        disagreement_occluded_t0=float(ep_dis[occ0].mean()) if occ0.any() else None, disagreement_visible_t0=float(ep_dis[~occ0].mean()))
det = {}
for s in [0, 1, 2]:
    d = store[('T2', s)]; e = d['true_err'].mean(1); hi_s = e > np.percentile(e, 75)
    for name, v in [('mirror', d['mirror'].mean(1)), ('composition', d['comp'].mean(1)), ('null_action_turn', d['turn']), ('noise_resample', d['floor'].mean(1))]:
        ok = np.isfinite(v)
        det.setdefault(name, []).append(dict(auroc=float(roc_auc_score(hi_s[ok], v[ok])), spearman=float(spearmanr(v[ok], e[ok])[0]), n=int(ok.sum())))
    # cross-seed disagreement as detector of this seed's own error
    det.setdefault('cross_seed_disagreement', []).append(dict(auroc=float(roc_auc_score(hi_s, ep_dis)), spearman=float(spearmanr(ep_dis, e)[0]), n=len(e)))
t6['detectors_per_seed'] = det
t6['detectors_mean_auroc'] = {k: float(np.mean([x['auroc'] for x in v])) for k, v in det.items()}
t6['detectors_auroc_seed_range'] = {k: [float(min(x['auroc'] for x in v)), float(max(x['auroc'] for x in v))] for k, v in det.items()}
res['T6'] = t6
res['timing_s'] = time.time() - t_start
pickle.dump(dict(res=res, T1=[(k, v) for k, v in store.items() if isinstance(k, tuple) and k[0] == 'T1']), open(f'{OUT}/tech.pkl', 'wb'))
print('done', res['timing_s'])
