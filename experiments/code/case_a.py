"""Case A: RSSM case studies (existing models, seeds 0-2, no retraining).
A1 decoded rollouts before/after edits (figure), A2 action counterfactuals, A3 action Jacobian,
A4 random-shooting MPC planner + exploitability gap, A5 decision relevance of latent subspaces.
Usage: python case_a.py SEED -> out/caseA_seedS.pkl (+ figure data for seed 0)"""
import os, sys, time, pickle
import numpy as np, torch
from torch.func import jacrev, vmap
import common as C
from train import load_data
import analysis as A
from revision1 import boot_ci

OUT = A.OUT
torch.set_num_threads(int(os.environ.get('THREADS', 1)))
DT, TAU = C.DT, A.TAU
T0, H = A.T0, 16


def wall_dist(p): return np.minimum(np.minimum(p[..., 0], 1 - p[..., 0]), np.minimum(p[..., 1], 1 - p[..., 1]))


def joint_edit(Wall, cols, c):
    Wc = Wall[:, cols]; return Wc @ np.linalg.solve(Wc.T @ Wc, c)


def main(seed):
    t_start = time.time(); R = {}
    data = load_data(); te, tr = data['test'], data['train']; rng = np.random.default_rng(4000 + seed)
    m = A.load_models(seed)['trained']
    Htr = A.filt(m, {k: v[:1500] for k, v in tr.items()}); Hte = A.filt(m, te)
    p = A.Ridge().fit(A.flat(Htr), A.flat(tr['states'][:1500]), rng=np.random.default_rng(0))
    Wall = p.W
    N = len(te['obs']); h0 = Hte[:, T0]; s0 = te['states'][:, T0]; acts = te['actions'][:, T0:T0 + H]

    # ---------- A1: decoded rollouts before/after edits ----------
    base_pred = A.decode_rollout(m, h0, acts); base_true, cols = C.rollout_np(s0, acts)
    a1 = {}
    for name, cidx, cvec, sv in [('pos_x+0.1', [0, 1, 2, 3, 4], np.array([0.1, 0, 0, 0, 0]), (0, 0.1)),
                                 ('vel_u+0.3', [0, 1, 2, 3, 4], np.array([0, 0, 0.3, 0, 0]), (2, 0.3))]:
        e = joint_edit(Wall, cidx, cvec)
        sign = np.where(s0[:, sv[0]] + sv[1] > (1.0 if sv[0] == 0 else 9e9), -1.0, 1.0) if sv[0] == 0 else np.ones(N)
        hE = h0 + sign[:, None] * e[None]
        sE = s0.copy(); sE[:, sv[0]] += sign * sv[1]; sE[:, :2] = np.clip(sE[:, :2], 0, 1)
        ep = A.decode_rollout(m, hE, acts); et, _ = C.rollout_np(sE, acts)
        err_edit = np.linalg.norm(ep - et[..., :2], axis=-1); err_base = np.linalg.norm(base_pred - base_true[..., :2], axis=-1)
        dpred = ep - base_pred; dtrue = et[..., :2] - base_true[..., :2]
        a1[name] = dict(pos_err_base_by_k=err_base.mean(0).tolist(), pos_err_edit_by_k=err_edit.mean(0).tolist(),
                        effect_true_by_k=np.linalg.norm(dtrue, axis=-1).mean(0).tolist(), effect_model_by_k=np.linalg.norm(dpred, axis=-1).mean(0).tolist(),
                        effect_err_by_k=np.linalg.norm(dpred - dtrue, axis=-1).mean(0).tolist())
        if seed == 0:
            a1[name]['_traj'] = dict(true=base_true[..., :2], pred=base_pred, true_edit=et[..., :2], pred_edit=ep, s0=s0, obs_hist=te['obs'][:, :T0 + 1], mask_hist=te['mask'][:, :T0 + 1], cols=cols)
    R['A1'] = a1; print('A1', flush=True)

    # ---------- A2: action counterfactuals ----------
    M_SEQ, K2 = 8, 8
    alt = np.stack([C.gen_actions(rng, N, K2) for _ in range(M_SEQ)], 1)        # (N,M,K,2)
    hrep = np.repeat(h0, M_SEQ, 0); srep = np.repeat(s0, M_SEQ, 0); arep = alt.reshape(N * M_SEQ, K2, 2)
    P = A.decode_rollout(m, hrep, arep).reshape(N, M_SEQ, K2, 2); Tt, colsA = C.rollout_np(srep, arep)
    Tt = Tt[..., :2].reshape(N, M_SEQ, K2, 2); colsA = colsA.reshape(N, M_SEQ, K2)
    Pc = P - P.mean(1, keepdims=True); Tc = Tt - Tt.mean(1, keepdims=True)           # action-induced components
    wd = wall_dist(s0[:, :2]); groups = {'all': np.ones(N, bool), 'near_wall(<0.15)': wd < 0.15, 'open_table(>0.3)': wd > 0.3}
    a2 = {}
    for g, sel in groups.items():
        def st(w, sel=sel):
            ww = w[sel][:, None, None, None]
            pc, tc = Pc[sel], Tc[sel]
            num = (ww * pc * tc).sum((0, 1, 3)); den_t = (ww * tc * tc).sum((0, 1, 3)); den_p = (ww * pc * pc).sum((0, 1, 3))
            corr = num / np.sqrt(den_t * den_p); slope = num / den_t; sens = np.sqrt(den_p / den_t)
            r2 = 1 - (ww * (pc - tc) ** 2).sum((0, 1, 3)) / den_t
            return np.concatenate([corr, slope, sens, r2])
        v = st(np.ones(N)); lo, hi = boot_ci(st, np.arange(N), rng)
        a2[g] = dict(n=int(sel.sum()), corr_by_k=v[:K2].tolist(), slope_by_k=v[K2:2 * K2].tolist(), sensitivity_ratio_by_k=v[2 * K2:3 * K2].tolist(),
                     r2_by_k=v[3 * K2:].tolist(), action_ignoring_score_by_k=(1 - v[2 * K2:3 * K2]).tolist(),
                     ci95_lo=lo.tolist(), ci95_hi=hi.tolist(),
                     frac_seq_with_collision=float(colsA[sel].any(-1).mean()))
    R['A2'] = a2; print('A2', flush=True)

    # ---------- A3: action Jacobian and readout-variable Jacobian ----------
    idx = np.where(~te['cols'][:, T0 + 1])[0][:400]
    hh = C.to_t(Hte[idx, T0]); aa = C.to_t(te['actions'][idx, T0])
    f = lambda h_, a_: m.dec(m.F(h_[None], a_[None]))[0]
    Ja = vmap(jacrev(f, argnums=1))(hh, aa).numpy()                                   # (n,2,2)
    Jh = vmap(jacrev(f, argnums=0))(hh, aa).numpy()                                   # (n,2,64)
    Wp = np.linalg.pinv(Wall.T)                                                       # 64x5 lift for (x,y,u,w,mu)
    Jv = Jh @ Wp                                                                     # (n,2,5)
    mu = te['states'][idx, 0, 4]; u = te['states'][idx, T0, 2]; w_ = te['states'][idx, T0, 3]; c = 1 - mu * DT
    Jv_true = np.zeros((len(idx), 2, 5)); Jv_true[:, 0, 0] = Jv_true[:, 1, 1] = 1; Jv_true[:, 0, 2] = Jv_true[:, 1, 3] = c * DT
    Jv_true[:, 0, 4] = -u * DT * DT; Jv_true[:, 1, 4] = -w_ * DT * DT
    Ja_true = DT * DT * np.eye(2)
    R['A3'] = dict(n=int(len(idx)), dpos_da_mean=Ja.mean(0).tolist(), dpos_da_true=Ja_true.tolist(),
                   dpos_da_rel_err=float(np.linalg.norm(Ja - Ja_true, axis=(1, 2)).mean() / np.linalg.norm(Ja_true)),
                   dpos_da_diag_ratio=float(np.mean([Ja[:, 0, 0].mean() / DT ** 2, Ja[:, 1, 1].mean() / DT ** 2])),
                   dpos_da_offdiag_over_diag=float((np.abs(Ja[:, 0, 1]) + np.abs(Ja[:, 1, 0])).mean() / (np.abs(Ja[:, 0, 0]) + np.abs(Ja[:, 1, 1])).mean()),
                   dpos_dvars_mean=Jv.mean(0).tolist(), dpos_dvars_true_mean=Jv_true.mean(0).tolist(),
                   dpos_dvars_corr_mu_entry=float(np.corrcoef(Jv[:, 0, 4], Jv_true[:, 0, 4])[0, 1]))
    print('A3', flush=True)

    # ---------- A4: random-shooting MPC planner, exploitability gap ----------
    NE, NC, HP = 200, 256, 10
    ep_idx = rng.choice(N, NE, replace=False)
    goals = rng.uniform(0.1, 0.9, (NE, 2))
    a4 = {}; plans = {}
    for sigma in [1.0, 3.0]:
        cand = np.stack([C.gen_actions(rng, NC, HP) * sigma for _ in range(NE)])     # (NE,NC,HP,2)
        hrep = np.repeat(h0[ep_idx], NC, 0); srep = np.repeat(s0[ep_idx], NC, 0); ar = cand.reshape(NE * NC, HP, 2)
        Pm = A.decode_rollout(m, hrep, ar).reshape(NE, NC, HP, 2)
        Tr, cl = C.rollout_np(srep, ar); Tr = Tr[..., :2].reshape(NE, NC, HP, 2); cl = cl.reshape(NE, NC, HP)
        g = goals[:, None]
        ret_m = -np.linalg.norm(Pm[:, :, -1] - g, axis=-1); ret_t = -np.linalg.norm(Tr[:, :, -1] - g, axis=-1)   # return = -final distance
        err = np.linalg.norm(Pm - Tr, axis=-1).mean(-1)                                # model trajectory error per candidate
        ch = ret_m.argmax(1); rnd = np.zeros(NE, int); best = ret_t.argmax(1)
        ii = np.arange(NE)
        gap_ch = ret_m[ii, ch] - ret_t[ii, ch]; gap_rnd = ret_m[ii, rnd] - ret_t[ii, rnd]
        def st(w):
            ww = w / w.sum()
            return np.array([(ww * gap_ch).sum(), (ww * gap_rnd).sum(), (ww * (gap_ch - gap_rnd)).sum(), (ww * ret_t[ii, ch]).sum(), (ww * ret_t[ii, rnd]).sum(),
                             (ww * ret_t[ii, best]).sum(), (ww * (ret_t[ii, best] - ret_t[ii, ch])).sum()])
        v = st(np.ones(NE)); lo, hi = boot_ci(st, ii, rng)
        names = ['pred_minus_real_chosen', 'pred_minus_real_random', 'selection_induced_optimism', 'real_return_chosen', 'real_return_random', 'real_return_oracle_best_candidate', 'regret_vs_best_candidate']
        # where do chosen plans go?  error rank of chosen among candidates, wall contacts
        err_rank = (err < err[ii, ch][:, None]).mean(1)                                 # percentile of chosen plan's model error among candidates
        a4[f'sigma={sigma}'] = dict(**{n: float(v[i]) for i, n in enumerate(names)}, ci95={n: [float(lo[i]), float(hi[i])] for i, n in enumerate(names)},
                                    model_err_chosen=float(err[ii, ch].mean()), model_err_random=float(err[ii, rnd].mean()), model_err_all_candidates=float(err.mean()),
                                    chosen_err_percentile_mean=float(err_rank.mean()),
                                    wall_contact_frac_chosen=float(cl[ii, ch].any(-1).mean()), wall_contact_frac_random=float(cl[ii, rnd].any(-1).mean()),
                                    wall_contact_frac_all=float(cl.any(-1).mean()),
                                    model_err_contact_vs_nocontact=[float(err[cl.any(-1)].mean()), float(err[~cl.any(-1)].mean())],
                                    corr_pred_real_return_within_episode=float(np.mean([np.corrcoef(ret_m[i], ret_t[i])[0, 1] for i in ii])))
        if sigma == 1.0: plans = dict(cand=cand, ret_m=ret_m, ret_t=ret_t, ch=ch)
    R['A4'] = a4; print('A4', flush=True)

    # ---------- A5: decision relevance (sigma=1 candidates, same candidate set) ----------
    cand = plans['cand']; ch0 = plans['ch']; ar = cand.reshape(NE * NC, HP, 2)
    def plan(hz):
        Pm = A.decode_rollout(m, np.repeat(hz, NC, 0), ar).reshape(NE, NC, HP, 2)
        return (-np.linalg.norm(Pm[:, :, -1] - goals[:, None], axis=-1)).argmax(1)
    def plan_true(sz):
        Tr, _ = C.rollout_np(np.repeat(sz, NC, 0), ar)
        return (-np.linalg.norm(Tr[..., :2].reshape(NE, NC, HP, 2)[:, :, -1] - goals[:, None], axis=-1)).argmax(1)
    ii = np.arange(NE); a0 = lambda c_: cand[ii, c_, 0]
    best0 = plan_true(s0[ep_idx])
    a5 = {}
    for name, cidx, cvec, j, dv in [('velocity_u+0.3', [0, 1, 2, 3, 4], np.array([0, 0, 0.3, 0, 0]), 2, 0.3),
                                    ('position_x+0.1', [0, 1, 2, 3, 4], np.array([0.1, 0, 0, 0, 0]), 0, 0.1),
                                    ('friction_mu+0.4', [0, 1, 2, 3, 4], np.array([0, 0, 0, 0, 0.4]), 4, 0.4)]:
        e = joint_edit(Wall, cidx, cvec)
        r_ = rng.normal(size=(NE, 64)); r_ *= np.linalg.norm(e) / np.linalg.norm(r_, axis=1, keepdims=True)
        ch_e = plan(h0[ep_idx] + e[None]); ch_r = plan(h0[ep_idx] + r_)
        sE = s0[ep_idx].copy(); sE[:, j] += dv; sE[:, :2] = np.clip(sE[:, :2], 0, 1)
        best_e = plan_true(sE)
        d_e = a0(ch_e) - a0(ch0); d_r = a0(ch_r) - a0(ch0); d_true = a0(best_e) - a0(best0)
        a5[name] = dict(edit_norm=float(np.linalg.norm(e)),
                        frac_plan_changed_edit=float((ch_e != ch0).mean()), frac_plan_changed_random=float((ch_r != ch0).mean()),
                        mean_abs_first_action_change_edit=float(np.linalg.norm(d_e, axis=1).mean()), mean_abs_first_action_change_random=float(np.linalg.norm(d_r, axis=1).mean()),
                        frac_true_planner_changed=float((best_e != best0).mean()),
                        first_action_change_corr_edit_vs_true=float(np.corrcoef(d_e.ravel(), d_true.ravel())[0, 1]),
                        first_action_change_corr_random_vs_true=float(np.corrcoef(d_r.ravel(), d_true.ravel())[0, 1]))
    # baseline: re-plan with identical latent but different candidate noise is not applicable (fixed candidates) -> stochasticity 0
    R['A5'] = a5; print('A5', flush=True)
    R['timing_s'] = time.time() - t_start
    pickle.dump(R, open(f'{OUT}/caseA_seed{seed}.pkl', 'wb')); print('done', R['timing_s'], flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
