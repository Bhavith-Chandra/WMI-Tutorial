"""Case B analyses for the causal transformer world model (tfm.py). Usage: python case_b.py SEED -> out/caseB_seedS.pkl"""
import os, sys, time, pickle
import numpy as np, torch
import common as C
from train import load_data
import analysis as A
import tfm
from revision1 import boot_ci

OUT = A.OUT
torch.set_num_threads(int(os.environ.get('THREADS', 1)))
VARS = A.VARS; T_MIN = 8


def load(seed, kind):
    m = tfm.TWM(); m.load_state_dict(torch.load(f'{OUT}/tfm_{kind}_s{seed}.pt')); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m


def run(m, d, **kw):
    with torch.no_grad():
        return m(C.to_t(d['obs']), C.to_t(d['mask']), C.to_t(d['actions']), return_all=True, **kw)


def one_step(pred, d):
    """pred (N,T,2) at positions t -> s_{t+1}. returns rmse all/visible-query/occluded-query (t>=T_MIN)."""
    e = np.linalg.norm(pred[:, T_MIN:-1] - d['states'][:, T_MIN + 1:, :2], axis=-1)
    occ = d['mask'][:, T_MIN:-1] > .5
    return dict(all=float(np.sqrt((e ** 2).mean())), visible_query=float(np.sqrt((e[~occ] ** 2).mean())), occluded_query=float(np.sqrt((e[occ] ** 2).mean()))), e, occ


def main(seed):
    t_start = time.time(); R = {}
    data = load_data(); tr, te = data['train'], data['test']; ntr = 1500; rng = np.random.default_rng(5000 + seed)
    trs = {k: v[:ntr] for k, v in tr.items()}
    M = {'trained': load(seed, 'trained'), 'untrained': load(seed, 'untrained')}
    out = {k: run(mm, te) for k, mm in M.items()}
    # ---- one-step error vs persistence and vs RSSM (same seed)
    os_, e_t, occ_t = one_step(out['trained'][0].numpy(), te)
    s = te['states']; per = np.linalg.norm(s[:, T_MIN + 1:, :2] - s[:, T_MIN:-1, :2], axis=-1)
    rssm = A.load_models(seed)['trained']; Hr = A.filt(rssm, te)
    with torch.no_grad():
        pr = rssm.dec(rssm.F(C.to_t(Hr[:, T_MIN:-1].reshape(-1, 64)), C.to_t(te['actions'][:, T_MIN:-1].reshape(-1, 2)))).numpy().reshape(len(s), -1, 2)
    er = np.linalg.norm(pr - s[:, T_MIN + 1:, :2], axis=-1)
    rm = lambda e, sel: float(np.sqrt((e[sel] ** 2).mean()))
    ep = np.repeat(np.arange(len(s))[:, None], e_t.shape[1], 1)
    lo, hi = boot_ci(lambda w: np.sqrt(np.array([(w[:, None] * e_t ** 2).sum() / (w.sum() * e_t.shape[1]), (w[:, None] * er ** 2).sum() / (w.sum() * er.shape[1])])), np.arange(len(s)), rng)
    R['one_step_rmse'] = dict(transformer=os_, rssm=dict(all=rm(er, np.ones_like(occ_t)), visible_query=rm(er, ~occ_t), occluded_query=rm(er, occ_t)),
                              persistence=dict(all=rm(per, np.ones_like(occ_t)), visible_query=rm(per, ~occ_t), occluded_query=rm(per, occ_t)),
                              untrained_transformer=one_step(out['untrained'][0].numpy(), te)[0],
                              boot_ci95_all=dict(transformer=[float(lo[0]), float(hi[0])], rssm=[float(lo[1]), float(hi[1])]))
    print('one-step', R['one_step_rmse'], flush=True)

    # ---- B1: per-layer linear probes, visible vs occluded, trained vs untrained
    out_tr = {k: run(mm, trs) for k, mm in M.items()}
    def regimes(d):
        mk = d['mask']; mp = np.concatenate([np.zeros_like(mk[:, :1]), mk[:, :-1]], 1)
        return {'visible_pair': A.flat(((mk < .5) & (mp < .5))[..., None])[:, 0], 'occluded': A.flat((mk > .5)[..., None])[:, 0]}
    rg_tr, rg_te = regimes(trs), regimes(te)
    Ytr, Yte = A.flat(trs['states']), A.flat(te['states'])
    b1 = {}
    for kind in ['trained', 'untrained']:
        for l in range(tfm.NL + 1):
            Xtr = A.flat(out_tr[kind][1][l].numpy()); Xte = A.flat(out[kind][1][l].numpy())
            for reg in ['visible_pair', 'occluded']:
                p = A.Ridge().fit(Xtr[rg_tr[reg]], Ytr[rg_tr[reg]], rng=np.random.default_rng(0))
                b1[f'{kind}/layer{l}/{reg}'] = C.r2(Yte[rg_te[reg]], p.predict(Xte[rg_te[reg]])).tolist()
    R['B1_layer_probes'] = b1; print('B1', flush=True)

    # ---- B2: attention to last visible step during occlusion
    mk = te['mask']; N, T = mk.shape
    last_vis = np.full((N, T), -1)
    for i in range(N):
        lv = -1
        for t in range(T):
            if mk[i, t] < .5: lv = t
            last_vis[i, t] = lv if mk[i, t] > .5 else (t - 1 if t > 0 else -1)   # for visible queries: previous step
    b2 = {}
    for kind in ['trained', 'untrained']:
        att = [a.numpy() for a in out[kind][2]]
        qo = [(i, t) for i in range(N) for t in range(T_MIN, T) if mk[i, t] > .5 and last_vis[i, t] >= 0]
        qv = [(i, t) for i in range(N) for t in range(T_MIN, T) if mk[i, t] < .5]
        qo = np.array(qo); qv = np.array(qv)[rng.choice(len(qv), min(5000, len(qv)), replace=False)]
        res = {}
        for l in range(tfm.NL):
            for h in range(tfm.NH):
                a = att[l][:, h]
                res[f'L{l}H{h}'] = dict(
                    occluded_query_att_to_last_visible=float(a[qo[:, 0], qo[:, 1], last_vis[qo[:, 0], qo[:, 1]]].mean()),
                    occluded_query_att_to_self=float(a[qo[:, 0], qo[:, 1], qo[:, 1]].mean()),
                    occluded_query_att_to_any_visible=float(np.mean([a[i, t, :t + 1][mk[i, :t + 1] < .5].sum() for i, t in qo])),
                    visible_query_att_to_previous=float(a[qv[:, 0], qv[:, 1], qv[:, 1] - 1].mean()),
                    visible_query_att_to_self=float(a[qv[:, 0], qv[:, 1], qv[:, 1]].mean()))
        res['uniform_baseline_occluded_queries'] = float(np.mean(1.0 / (qo[:, 1] + 1)))
        res['n_occluded_queries'] = int(len(qo))
        b2[kind] = res
    R['B2_attention'] = b2; print('B2', flush=True)

    # ---- B3: head ablation (zero / mean) and activation patching (clean = occluder removed)
    m = M['trained']; base_pred = out['trained'][0].numpy()
    def err_q(pred):
        e = np.linalg.norm(pred[:, T_MIN:-1] - s[:, T_MIN + 1:, :2], axis=-1)
        return float(e[occ_t].mean()), float(e[~occ_t].mean())
    base_e = err_q(base_pred)
    heads_mean = [h.mean(0, keepdim=True) for h in out['trained'][3]]           # (1,NH,T,dh) mean over episodes
    b3 = {'base_err_occluded_query': base_e[0], 'base_err_visible_query': base_e[1], 'ablation': {}}
    for l in range(tfm.NL):
        for h in range(tfm.NH):
            sc = torch.ones(tfm.NL, tfm.NH); sc[l, h] = 0
            pz = run(m, te, head_scale=sc)[0].numpy()
            pmn = run(m, te, head_replace={(l, h): heads_mean[l][:, h].expand(N, -1, -1)})[0].numpy()
            ez, em = err_q(pz), err_q(pmn)
            b3['ablation'][f'L{l}H{h}'] = dict(zero_d_err_occluded=ez[0] - base_e[0], zero_d_err_visible=ez[1] - base_e[1],
                                              mean_d_err_occluded=em[0] - base_e[0], mean_d_err_visible=em[1] - base_e[1])
    # patching
    clean = dict(te); clean_obs = s[..., :2] + np.random.default_rng(1).normal(0, C.OBS_NOISE, s[..., :2].shape)
    clean['obs'] = clean_obs; clean['mask'] = np.zeros_like(te['mask'])
    oc = run(m, clean); e_clean = err_q(oc[0].numpy())[0]; e_corr = base_e[0]
    pm = torch.as_tensor(te['mask'] > .5)
    b3['patching'] = {'err_corrupted_occluded': e_corr, 'err_clean_occluded': e_clean}
    for l in range(tfm.NL):
        for h in range(tfm.NH):
            pp = run(m, te, patch={(l, h): (oc[3][l][:, h], pm)})[0].numpy()
            b3['patching'][f'L{l}H{h}'] = float((e_corr - err_q(pp)[0]) / (e_corr - e_clean))
        pp = run(m, te, patch={(l, hh): (oc[3][l][:, hh], pm) for hh in range(tfm.NH)})[0].numpy()
        b3['patching'][f'L{l}_all_heads'] = float((e_corr - err_q(pp)[0]) / (e_corr - e_clean))
    R['B3_heads'] = b3; print('B3', flush=True)

    # ---- B4: action counterfactuals (as A2)
    t0, K2, MS = A.T0, 8, 8
    alt = np.stack([C.gen_actions(rng, N, K2) for _ in range(MS)], 1)          # (N,M,K,2)
    obs = np.repeat(te['obs'][:, :t0 + K2], MS, 0).copy(); msk = np.repeat(te['mask'][:, :t0 + K2], MS, 0).copy()
    act = np.repeat(te['actions'][:, :t0 + K2], MS, 0).copy()
    act[:, t0:t0 + K2] = alt.reshape(N * MS, K2, 2); obs[:, t0 + 1:] = 0; msk[:, t0 + 1:] = 1
    with torch.no_grad(): P = m(C.to_t(obs), C.to_t(msk), C.to_t(act)).numpy()[:, t0:t0 + K2].reshape(N, MS, K2, 2)
    Tt, _ = C.rollout_np(np.repeat(s[:, t0], MS, 0), alt.reshape(N * MS, K2, 2)); Tt = Tt[..., :2].reshape(N, MS, K2, 2)
    Pc = P - P.mean(1, keepdims=True); Tc = Tt - Tt.mean(1, keepdims=True)
    wd = np.minimum(np.minimum(s[:, t0, 0], 1 - s[:, t0, 0]), np.minimum(s[:, t0, 1], 1 - s[:, t0, 1]))
    b4 = {}
    for g, sel in {'all': np.ones(N, bool), 'near_wall(<0.15)': wd < 0.15, 'open_table(>0.3)': wd > 0.3}.items():
        pc, tc = Pc[sel], Tc[sel]
        num = (pc * tc).sum((0, 1, 3)); dt_ = (tc * tc).sum((0, 1, 3)); dp = (pc * pc).sum((0, 1, 3))
        b4[g] = dict(n=int(sel.sum()), corr_by_k=(num / np.sqrt(dt_ * dp)).tolist(), sensitivity_ratio_by_k=np.sqrt(dp / dt_).tolist(),
                     r2_by_k=(1 - ((pc - tc) ** 2).sum((0, 1, 3)) / dt_).tolist())
        b4[g]['action_ignoring_score_by_k'] = (1 - np.array(b4[g]['sensitivity_ratio_by_k'])).tolist()
    # factual imagination error (masked continuation with real actions) for reference
    R['B4_action_cf'] = b4
    R['timing_s'] = time.time() - t_start
    pickle.dump(R, open(f'{OUT}/caseB_seed{seed}.pkl', 'wb')); print('done', R['timing_s'], flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
