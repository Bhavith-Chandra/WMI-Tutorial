"""v6 ideal-observer additions (expert review M6, M8, S5).
PART use   : knowledge/use split of the innovation audit with intervals for the 'use' term X - X_refit, on the clear
             and first-visible strata, with (a) the paper's refit (ridge of o_t on [hp_t, D(hp_t)], 2-fold cross-fit by
             episode) and (b) a 10-fold cross-fitted residual correction (ridge of r_own on hp_t, added to D(hp_t)),
             which shrinks toward the model's own prediction and so overfits less.
PART plant : nonlinear-storage positive control for belief sufficiency without retraining. Append to the trained
             models' latent two coordinates that store the observer's friction posterior mean m only nonlinearly,
             a two-turn spiral (r cos 4 pi u, r sin 4 pi u), r = 0.5 + u, u = (m - 0.5)/1.5 (m is an injective function
             of the pair, but its best linear readout is poor). Linear and kNN sufficiency are recomputed for the
             augmented latent, and for the planted pair alone.
PART auxnl : the friction-head control retrained with a NONLINEAR head (train_aux_nl.py): head R^2 for the posterior
             mean, linear S_mu and kNN S_mu.
Unflagged test episodes (as in the paper). Intervals: episode bootstrap within seed, hierarchical across seeds.
PART causal: the truth-free observer flag uses the whole episode (future observations). Causal version: a row (episode,
             t) is kept iff the sampler has NOT missed a visible observation by > 6 sigma at any step 8..t (past only).
             Recompute R2_B, S, measured R2(v|z), the identity prediction and its residual on those rows (all 600 test
             episodes), base trained models, probes refit on the kept rows.
Usage: python observer_v6.py use plant [auxnl] [causal] -> out/v6_observer_{part}.json"""
import sys, json, os
sys.path.insert(0, 'wmi_audit'); sys.path.insert(0, 'experiments/novel/observer')
import numpy as np, torch
from wmi_audit import pushball as P
from wmi_audit.novel import observer_core as OC, observer_pushball as OP
from wmi_audit.novel.observer_models import load_aux
import run_pushball as RP

torch.set_num_threads(int(os.environ.get('THREADS', 1)))
OUT = 'experiments/out'; NB = 300
data = P.load_data(f'{OUT}/data.npz'); d, B, flag = RP.load_set('test_unflagged', data); st = OP.strata(d, B)
parts = sys.argv[1:]


def hier(draws):
    lo, hi = OC.hier_interval(draws); return [np.asarray(lo).tolist(), np.asarray(hi).tolist()]


if 'use' in parts:
    res = {}
    for stn in ('clear', 'first_visible'):
        pts, drs = [], []
        for seed in range(3):
            m = P.load_model('trained', seed, model_dir=OUT); h, hp, pred = OP.run_model(m, d)
            I = OP.innovation_rows(hp, pred, d, B, st[stn])
            g = I['groups']; rows = st[stn]
            corr = OC.crossfit_ridge(hp[rows], I['r_own'], g, n_folds=10)
            r_cf = I['r_own'] - corr
            def stat(w, I=I, r_cf=r_cf):
                X = OC.excess_ratio(I['r_own'], I['e'], w); Xr = OC.excess_ratio(I['r_refit'], I['e'], w); Xc = OC.excess_ratio(r_cf, I['e'], w)
                return np.stack([X, Xr, Xc, X - Xr, X - Xc])
            pts.append(stat(None)); drs.append(OC.boot(stat, g, B=NB)[2])
            print(stn, seed, np.round(pts[-1], 3), len(g), flush=True)
        res[stn] = dict(rows=['X_own', 'X_refit_2fold', 'X_refit_10fold_residual', 'use_2fold', 'use_10fold'], cols=['p_x', 'p_y'],
                        per_seed=np.stack(pts).tolist(), mean=np.mean(pts, 0).tolist(), hier_ci=hier(drs),
                        n_rows=int(st[stn].sum()))
    json.dump(res, open(f'{OUT}/v6_observer_use.json', 'w'), indent=1)

if 'plant' in parts:
    res = {}
    u = np.clip((B["post_m"][..., 4] - 0.5) / 1.5, 0, 1); rad = 0.5 + u; pl = np.stack([rad * np.cos(4 * np.pi * u), rad * np.sin(4 * np.pi * u)], -1)
    pts = {k: [] for k in ('aug_lin', 'aug_knn', 'pair_lin', 'pair_knn', 'base_lin', 'base_knn')}; drs = {k: [] for k in pts}
    for seed in range(3):
        m = P.load_model('trained', seed, model_dir=OUT); h, _, _ = OP.run_model(m, d)
        scale = h.reshape(-1, h.shape[-1]).std(0).mean()
        for tag, Z in (('base', h), ('aug', np.concatenate([h, scale * pl], -1)), ('pair', pl)):
            R = OP.sufficiency_rows(Z, d, B, knn=True)
            f_lin = lambda w, R=R: OC.r2(R['m'][:, 4], R['m_hat'][:, 4], w)[0]
            f_knn = lambda w, R=R: OC.r2(R['m'][:, 4], R['m_hat_knn'][:, 4], w)[0]
            for kind, f in (('lin', f_lin), ('knn', f_knn)):
                pts[f'{tag}_{kind}'].append(f(None)); drs[f'{tag}_{kind}'].append(OC.boot(f, R['groups'], B=NB)[2])
        print(seed, {k: round(v[-1], 3) for k, v in pts.items()}, flush=True)
    res = {k: dict(per_seed=v, mean=float(np.mean(v)), hier_ci=hier(drs[k])) for k, v in pts.items()}
    res['note'] = 'S_mu = R^2 of the friction posterior mean from the latent; planted pair stores m exactly (S=1 attainable).'
    json.dump(res, open(f'{OUT}/v6_observer_plant.json', 'w'), indent=1)

if 'auxnl' in parts:
    MD = f'{OUT}/v6_models'; res = {}; pts = {k: [] for k in ('head_r2', 'lin', 'knn', 'twin_lin', 'twin_knn')}; drs = {k: [] for k in ('lin', 'knn', 'twin_lin', 'twin_knn')}
    sel = OP.ep_grid(*d['mask'].shape)[1] >= OP.T_MIN
    for seed in range(3):
        for kind, fn in (('', f'{MD}/auxnl_trained_s{seed}.pt'), ('twin_', f'{MD}/auxnl_untrained_s{seed}.pt')):
            m = load_aux(fn, nonlinear=True); h, _, _ = OP.run_model(m, d)
            R = OP.sufficiency_rows(h, d, B, knn=True)
            for k2, key in (('lin', 'm_hat'), ('knn', 'm_hat_knn')):
                f = lambda w, R=R, key=key: OC.r2(R['m'][:, 4], R[key][:, 4], w)[0]
                pts[kind + k2].append(f(None)); drs[kind + k2].append(OC.boot(f, R['groups'], B=NB)[2])
            if kind == '':
                with torch.no_grad(): mh = m.mu_hat(torch.as_tensor(h, dtype=torch.float32)).numpy()
                pts['head_r2'].append(float(OC.r2(B['post_m'][..., 4][sel], mh[sel])[0]))
        print(seed, {k: round(v[-1], 3) for k, v in pts.items()}, flush=True)
    res = {k: dict(per_seed=v, mean=float(np.mean(v)), hier_ci=hier(drs[k]) if k in drs else None) for k, v in pts.items()}
    json.dump(res, open(f'{OUT}/v6_observer_auxnl.json', 'w'), indent=1)

if 'causal' in parts:
    from wmi_audit.novel.observer_smc import SIG
    dA = {k: v[:600] for k, v in data['test'].items()}; BA = dict(np.load(f'{OUT}/belief_smc_test.npz'))
    vis = dA['mask'] < 0.5; z = (np.abs(dA['obs'] - BA['pred_m'][..., :2]) / SIG).max(-1)
    miss = (z > 6.0) & vis; miss[:, :8] = False
    keep_causal = ~(np.cumsum(miss, 1) > 0)                       # (N, T): no miss up to and including t
    N, T = dA['mask'].shape; ep, tt = OP.ep_grid(N, T); sel = (tt >= OP.T_MIN) & keep_causal
    res = dict(rows_kept=int(sel.sum()), rows_total=int((tt >= OP.T_MIN).sum()), episodes_with_any_drop=int((~keep_causal[:, -1]).sum()))
    pts = []; drs = []
    for seed in range(3):
        m = P.load_model('trained', seed, model_dir=OUT); h, _, _ = OP.run_model(m, dA)
        Z, V, Mb, g = h[sel], dA['states'][sel], BA['post_m'][sel], ep[sel]
        vh = OC.crossfit_ridge(Z, V, g); mh = OC.crossfit_ridge(Z, Mb, g)
        def stat(w, V=V, Mb=Mb, vh=vh, mh=mh):
            r = OC.sufficiency_from_oof(V, Mb, vh, mh, w)
            return np.stack([r['bayes_r2'], r['sufficiency'], r['r2_true'], r['identity_pred'], r['r2_true'] - r['identity_pred']])
        pts.append(stat(None)); drs.append(OC.boot(stat, g, B=NB)[2])
        print('causal', seed, np.round(pts[-1], 4), flush=True)
    res.update(rows=['bayes_r2', 'sufficiency', 'r2_true', 'identity_pred', 'identity_residual'], cols=OP.VARS,
               per_seed=np.stack(pts).tolist(), mean=np.mean(pts, 0).tolist(), hier_ci=hier(drs),
               max_abs_identity_residual=float(np.abs(np.stack(pts)[:, 4]).max()))
    json.dump(res, open(f'{OUT}/v6_observer_causal.json', 'w'), indent=1)
