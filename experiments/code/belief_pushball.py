"""Belief/filtering audits of the PushBall GRU world models against the Bayes filter (belief_smc.py output).
A: belief sufficiency S_j = R^2(Bayes mean_j | h) and the decomposition R^2(v|h) = R^2_B - (1-S) Var(m)/Var(v)
B: innovation audit: model residual vs Bayes innovation; label-free predictability of the residual from the past
C: gain audit: how much each belief moves per unit of prediction error, model vs Bayes
D: screening-off: does h_t make the past window redundant for predicting the future?
Usage: python belief_pushball.py  (all seeds; writes out/belief_pushball.json)"""
import json, numpy as np, torch
import common as C
from train import load_data
from analysis import Ridge, load_models

OUT = 'experiments/out'
VARS = ['x', 'y', 'u', 'w', 'mu']
T_MIN = 8
torch.set_num_threads(2)


def r2(y, yh):
    y = np.asarray(y); yh = np.asarray(yh)
    if y.ndim == 1: y, yh = y[:, None], yh[:, None]
    return 1 - ((y - yh) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def nats(r): return -0.5 * np.log(np.clip(1 - np.asarray(r), 1e-12, None))


def ridge_r2(Xtr, Ytr, Xte, Yte):
    pr = Ridge().fit(Xtr, Ytr); return r2(Yte, pr.predict(Xte)), pr


@torch.no_grad()
def run_model(m, d):
    obs, mask, acts = C.to_t(d['obs']), C.to_t(d['mask']), C.to_t(d['actions'])
    h = m.filter(obs, mask, acts)                                   # h_0..h_{T-1}
    N, T, H = h.shape
    hp = m.F(h[:, :-1].reshape(-1, H), acts[:, :-1].reshape(-1, 2)).reshape(N, T - 1, H)   # prior for t=1..T-1
    hp = torch.cat([h[:, :1] * np.nan, hp], 1)                     # align: hp[:, t] = prior of h_t
    pred = m.dec(hp.reshape(-1, H)).reshape(N, T, 2)               # own prediction of o_t
    return h.numpy(), hp.numpy(), pred.numpy()


def window(d, L):
    """features of the past L steps: obs, mask, action (zero padded)."""
    o = np.concatenate([d['obs'], d['mask'][..., None], d['actions']], -1)   # (N,T,5); action a_t is known at t
    N, T, F = o.shape
    out = np.zeros((N, T, F * L))
    for j in range(L):
        out[:, j:, j * F:(j + 1) * F] = o[:, :T - j]
    return out


def main():
    data = load_data(); B = dict(np.load(f'{OUT}/belief_smc_test.npz'))
    n0 = len(B['post_m']); keep = ~np.load(f'{OUT}/belief_smc_test_flag.npy')     # drop SMC-failure episodes (truth-free flag)
    B = {k: v[keep] for k, v in B.items()}; n = int(keep.sum())
    d = {k: v[:n0][keep] for k, v in data['test'].items()}
    S = d['states']; mask = d['mask']; obs = d['obs']
    tr, te = np.arange(n) < n // 2, np.arange(n) >= n // 2
    tsel = np.zeros(d['mask'].shape, bool); tsel[:, T_MIN:] = True
    def F(A, ep, extra=None):
        sel = tsel.copy(); sel[~ep] = False
        if extra is not None: sel &= extra
        return A[sel]
    res = {}
    R2B = r2(F(S, te), F(B['post_m'], te))
    res['bayes_r2'] = R2B.tolist()
    vis = mask < 0.5
    # previous-step visibility for "first visible after occlusion"
    prev_occ = np.zeros_like(vis); prev_occ[:, 1:] = mask[:, :-1] > 0.5
    first_vis = vis & prev_occ
    # reference: kNN on the Bayes belief itself (estimator floor for the kNN index)
    from sklearn.neighbors import KNeighborsRegressor
    Xb = np.concatenate([B['post_m'], np.log(B['post_v'] + 1e-12)], -1)
    mb, sb = F(Xb, tr).mean(0), F(Xb, tr).std(0) + 1e-8
    kb = KNeighborsRegressor(20).fit((F(Xb, tr) - mb) / sb, F(B['post_m'], tr))
    res['knn_floor_on_bayes'] = r2(F(B['post_m'], te), kb.predict((F(Xb, te) - mb) / sb)).tolist()
    print('kNN index computed on the Bayes belief itself (estimator ceiling):', np.round(res['knn_floor_on_bayes'], 3))
    print('Bayes R2 per variable', np.round(R2B, 4), ' Bayes info (nats)', np.round(nats(R2B), 3))
    W8 = window(d, 8); W2 = window(d, 2)
    for seed in (0, 1, 2):
        ms = load_models(seed); rs = {}
        for kind in ('trained', 'untrained'):
            h, hp, pred = run_model(ms[kind], d)
            out = {}
            # ---------------- A: belief sufficiency ----------------
            r_true, _ = ridge_r2(F(h, tr), F(S, tr), F(h, te), F(S, te))
            r_suff, _ = ridge_r2(F(h, tr), F(B['post_m'], tr), F(h, te), F(B['post_m'], te))
            varm = F(B['post_m'], te).var(0); vars_ = F(S, te).var(0)
            out['A'] = dict(r2_true=r_true.tolist(), sufficiency=r_suff.tolist(),
                            decomp_pred=(R2B - (1 - r_suff) * varm / vars_).tolist(),
                            info_fraction=(nats(r_true) / nats(R2B)).tolist())
            # nonparametric merge index: share of Bayes-belief variance left inside latent neighbourhoods
            # (k nearest neighbours in whitened h, fitted on train episodes, evaluated on test episodes)
            from sklearn.neighbors import KNeighborsRegressor
            Htr, Hte = F(h, tr), F(h, te); mu_h, sd_h = Htr.mean(0), Htr.std(0) + 1e-8
            from sklearn.decomposition import PCA
            pca = PCA(whiten=True, n_components=min(32, h.shape[-1])).fit((Htr - mu_h) / sd_h)
            knn = KNeighborsRegressor(20).fit(pca.transform((Htr - mu_h) / sd_h), F(B['post_m'], tr))
            out['A']['sufficiency_knn'] = r2(F(B['post_m'], te), knn.predict(pca.transform((Hte - mu_h) / sd_h))).tolist()
            for reg, msk in [('visible', vis), ('occluded', ~vis)]:
                a, _ = ridge_r2(F(h, tr, msk), F(B['post_m'], tr, msk), F(h, te, msk), F(B['post_m'], te, msk))
                out['A'][f'sufficiency_{reg}'] = a.tolist()
            if kind == 'trained':
                # ---------------- B: innovation audit (own prediction, visible t) ----------------
                sel_v = vis.copy(); sel_v[:, :T_MIN] = False
                r_own = (obs - pred)[sel_v]; e_bayes = (obs - B['pred_m'][..., :2])[sel_v]
                out['B'] = dict(resid_var=r_own.var(0).tolist(), bayes_innov_var=e_bayes.var(0).tolist(),
                                ratio=(r_own.var(0) / e_bayes.var(0)).tolist(), obs_noise_var=C.OBS_NOISE ** 2)
                # label-free: predict the model's residual at t from the past window ending at t-1 (+a_{t-1})
                Wp = np.zeros_like(W8); Wp[:, 1:] = W8[:, :-1]
                trv, tev = sel_v & tr[:, None], sel_v & te[:, None]
                pr = Ridge().fit(Wp[trv], (obs - pred)[trv]); out['B']['resid_predictable_r2'] = r2((obs - pred)[tev], pr.predict(Wp[tev])).tolist()
                pr = Ridge().fit(Wp[trv], (obs - B['pred_m'][..., :2])[trv])
                out['B']['bayes_innov_predictable_r2'] = r2((obs - B['pred_m'][..., :2])[tev], pr.predict(Wp[tev])).tolist()
                # also from the model's own previous latent (does the model 'know' its coming error?)
                hprev = np.zeros_like(h); hprev[:, 1:] = h[:, :-1]
                pr = Ridge().fit(np.c_[hprev[trv], d['actions'][:, :][trv] * 0 + np.roll(d['actions'], 1, 1)[trv]], (obs - pred)[trv])
                out['B']['resid_predictable_from_own_latent_r2'] = r2((obs - pred)[tev], pr.predict(np.c_[hprev[tev], np.roll(d['actions'], 1, 1)[tev]])).tolist()
                for reg, msk in [('first_visible_after_occlusion', first_vis)]:
                    s2 = sel_v & msk
                    out['B'][f'ratio_{reg}'] = ((obs - pred)[s2].var(0) / (obs - B['pred_m'][..., :2])[s2].var(0)).tolist()
                    out['B'][f'rmse_model_{reg}'] = np.sqrt(((obs - pred)[s2] ** 2).mean(0)).tolist()
                    out['B'][f'rmse_bayes_{reg}'] = np.sqrt(((obs - B['pred_m'][..., :2])[s2] ** 2).mean(0)).tolist()
                # ---------------- C: gain audit ----------------
                both = np.concatenate([F(h, tr), F(hp, tr, ~np.isnan(hp[..., 0]))]); ys = np.concatenate([F(S, tr), F(S, tr, ~np.isnan(hp[..., 0]))])
                g = Ridge().fit(both, ys)
                sel_g = sel_v.copy()
                dm = g.predict(h[sel_g]) - g.predict(hp[sel_g]); em = (obs - pred)[sel_g]
                db = (B['post_m'] - B['pred_m'])[sel_g]; eb = (obs - B['pred_m'][..., :2])[sel_g]
                uh_m = g.predict(hp[sel_g])[:, 2:4]; uh_b = B['pred_m'][sel_g][:, 2:4]
                gains = {}
                do = S[sel_g] - g.predict(hp[sel_g])          # oracle: best linear correction of the model's own prior
                for who, D_, E_, U_ in [('model', dm, em, uh_m), ('oracle_for_model_prior', do, em, uh_m), ('bayes', db, eb, uh_b)]:
                    gj = {}
                    for j, v in enumerate(VARS):
                        Xg = E_ if j < 4 else np.c_[E_[:, 0] * U_[:, 0], E_[:, 1] * U_[:, 1]]
                        Xg1 = np.c_[Xg, np.ones(len(Xg))]
                        coef = np.linalg.lstsq(Xg1, D_[:, j], rcond=None)[0]
                        gj[v] = dict(coef=coef[:-1].tolist(), r2=float(r2(D_[:, j], Xg1 @ coef)[0]))
                    gains[who] = gj
                out['C'] = gains
                # first-visible-after-occlusion gains on velocity
                s3 = (sel_v & first_vis)[sel_g]
                fo = {}
                for who, D_, E_ in [('model', dm, em), ('bayes', db, eb)]:
                    Xg1 = np.c_[E_[s3], np.ones(s3.sum())]
                    fo[who] = {v: np.linalg.lstsq(Xg1, D_[s3, j], rcond=None)[0][:-1].tolist() for j, v in enumerate(VARS[:4])}
                out['C']['first_visible'] = fo
                # ---------------- D: screening-off ----------------
                Dres = {}
                for k in (1, 4, 8):
                    T = S.shape[1]; valid = tsel.copy(); valid[:, T - k:] = False
                    fa = np.zeros(S.shape[:2] + (2 * k,))
                    for j in range(k): fa[:, :T - k, 2 * j:2 * j + 2] = d['actions'][:, j:T - k + j]
                    Y = np.zeros_like(S); Y[:, :T - k] = S[:, k:]
                    row = {}
                    for nm, base in [('model_h', h), ('bayes_belief', np.concatenate([B['post_m'], np.log(B['post_v'] + 1e-12)], -1)),
                                     ('window2', W2)]:
                        X1 = np.concatenate([base, fa], -1); X2 = np.concatenate([base, fa, W8], -1)
                        a = valid & tr[:, None]; b = valid & te[:, None]
                        r1 = r2(Y[b], Ridge().fit(X1[a], Y[a]).predict(X1[b])); r2_ = r2(Y[b], Ridge().fit(X2[a], Y[a]).predict(X2[b]))
                        row[nm] = dict(r2_base=r1.tolist(), r2_plus_window=r2_.tolist(), delta=(r2_ - r1).tolist())
                    Dres[k] = row
                from sklearn.neural_network import MLPRegressor
                k = 8; T = S.shape[1]; valid = tsel.copy(); valid[:, T - k:] = False
                fa = np.zeros(S.shape[:2] + (2 * k,))
                for j in range(k): fa[:, :T - k, 2 * j:2 * j + 2] = d['actions'][:, j:T - k + j]
                Y = np.zeros_like(S); Y[:, :T - k] = S[:, k:]
                a = valid & tr[:, None]; b = valid & te[:, None]
                mlp = {}
                for nm, base in [('model_h', h), ('bayes_belief', np.concatenate([B['post_m'], np.log(B['post_v'] + 1e-12)], -1))]:
                    sc = []
                    for X in (np.concatenate([base, fa], -1), np.concatenate([base, fa, W8], -1)):
                        mu_, sd_ = X[a].mean(0), X[a].std(0) + 1e-8; ym, ys_ = Y[a][:, 2:].mean(0), Y[a][:, 2:].std(0)
                        reg = MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=300, early_stopping=True, random_state=0, alpha=1e-4)
                        reg.fit((X[a] - mu_) / sd_, (Y[a][:, 2:] - ym) / ys_)
                        sc.append(r2(Y[b][:, 2:], reg.predict((X[b] - mu_) / sd_) * ys_ + ym))
                    mlp[nm] = dict(vars=['u', 'w', 'mu'], r2_base=sc[0].tolist(), r2_plus_window=sc[1].tolist(), delta=(sc[1] - sc[0]).tolist())
                Dres['mlp_k8'] = mlp
                out['D'] = Dres
            rs[kind] = out
            print(seed, kind, 'S', np.round(out['A']['sufficiency'], 3), 'S_knn', np.round(out['A']['sufficiency_knn'], 3), 'R2true', np.round(out['A']['r2_true'], 3),
                  'info frac', np.round(out['A']['info_fraction'], 3))
        res[f'seed{seed}'] = rs
        t = rs['trained']
        print('  B ratio resid/innov', np.round(t['B']['ratio'], 2), 'resid predictable', np.round(t['B']['resid_predictable_r2'], 3),
              'bayes innov predictable', np.round(t['B']['bayes_innov_predictable_r2'], 3), 'from own latent', np.round(t['B']['resid_predictable_from_own_latent_r2'], 3))
        print('  B first-vis ratio', np.round(t['B']['ratio_first_visible_after_occlusion'], 2))
        gg = lambda who, v: round(t['C'][who][v]['coef'][0], 3)
        print('  C gains model/oracle/bayes  x<-e_x', gg('model','x'), gg('oracle_for_model_prior','x'), gg('bayes','x'),
              ' u<-e_x', gg('model','u'), gg('oracle_for_model_prior','u'), gg('bayes','u'),
              ' mu<-e_x*u', gg('model','mu'), gg('oracle_for_model_prior','mu'), gg('bayes','mu'),
              ' (R2 of gain model mu: model', round(t['C']['model']['mu']['r2'], 3), 'bayes', round(t['C']['bayes']['mu']['r2'], 3), ')')
        print('  C first-visible u<-e_x model/bayes', round(t['C']['first_visible']['model']['u'][0], 3), round(t['C']['first_visible']['bayes']['u'][0], 3))
        for k in (1, 8):
            print(f'  D k={k} delta (x,y,u,w,mu) model_h', np.round(t['D'][k]['model_h']['delta'], 3),
                  'bayes', np.round(t['D'][k]['bayes_belief']['delta'], 3), 'window2', np.round(t['D'][k]['window2']['delta'], 3))
        print('  D MLP k=8 (u,w,mu) model_h', np.round(t['D']['mlp_k8']['model_h']['delta'], 3), 'r2 base', np.round(t['D']['mlp_k8']['model_h']['r2_base'], 3),
              '| bayes', np.round(t['D']['mlp_k8']['bayes_belief']['delta'], 3), 'r2 base', np.round(t['D']['mlp_k8']['bayes_belief']['r2_base'], 3))
    json.dump(res, open(f'{OUT}/belief_pushball.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
