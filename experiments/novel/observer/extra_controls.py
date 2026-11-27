"""Extra controls for Group A on test_unflagged (550 episodes), 3 seeds, episode-bootstrap intervals.
(1) Planted gain on PushBall: posterior = Bayes prior + kappa (Bayes posterior - Bayes prior); Prop. obs-gain
    predicts rho = kappa exactly for every variable.
(2) Lagged (cumulative) friction gain, diagnostic for the same-step gain audit's failed positive control:
    K_M^(k) = slope of g_mu(z_{t+k}) - g_mu(zhat_t) on X_t, K*^(k) = slope of mu - g_mu(zhat_t) on X_t (mu is static,
    so for the Bayes filter K^(k) = K* for every k by the same orthogonality argument). Introduced AFTER the
    same-step positive control failed; reported as a lead, not admitted.
(3) Planted knowledge-vs-use gap: own prediction D(hp) + delta, delta = c * (random linear map of hp), scaled so that
    E delta^2 = E e^2 (Bayes innovation) on the clear stratum. The refit readout (affine in [hp, D(hp)]) can undo
    delta, so X_refit should be unchanged and X_own should rise by about E(delta)^2 / E e^2 = 1 (plus the cross
    term with the model's existing error).
Writes out/novel_observer_extra.json."""
import sys, json, os
sys.path.insert(0, 'wmi_audit')
import numpy as np, torch
from wmi_audit import pushball as P
from wmi_audit.novel import observer_core as OC, observer_pushball as OP
from wmi_audit.novel.observer_models import load_aux

torch.set_num_threads(int(os.environ.get('THREADS', 1)))
OUT = 'experiments/out'; MD = f'{OUT}/novel_observer_models'; NB = 300
KS = (0, 1, 2, 4, 8)


def main():
    data = P.load_data(f'{OUT}/data.npz'); flag = np.load(f'{OUT}/belief_smc_test_flag.npy')
    d = {k: v[~flag] for k, v in data['test'].items()}
    B = {k: v[~flag] for k, v in dict(np.load(f'{OUT}/belief_smc_test.npz')).items()}
    N, T = d['mask'].shape; ep, tt = OP.ep_grid(N, T)
    vis_rows = (tt >= OP.T_MIN) & (d['mask'] < 0.5)
    res = {}
    # ---------------- (1) planted gain on the Bayes filter
    G = OP.bayes_gain_rows(d, B); pg = {}
    for kap in (0.5, 1.0, 2.0):
        post = G['prior'] + kap * (G['post'] - G['prior'])
        f = lambda w: np.array([OP.gain_table(post, G['prior'], G['truth'], G['e'], w)[v]['ratio'] for v in OP.VARS])
        lo, hi, _ = OC.boot(f, G['groups'], B=NB)
        pg[str(kap)] = dict(point=f(None).tolist(), ci=[lo.tolist(), hi.tolist()])
        print('planted kappa', kap, np.round(f(None), 3), flush=True)
    res['planted_gain_bayes'] = pg
    # ---------------- (2) lagged friction gain
    def models():
        for s in (0, 1, 2):
            yield 'base_trained', s, P.load_model('trained', s, model_dir=OUT)
            yield 'base_untrained', s, P.load_model('untrained', s, model_dir=OUT)
            yield 'aux_trained', s, load_aux(f'{MD}/aux_trained_s{s}.pt')
            yield 'aux_untrained', s, load_aux(f'{MD}/aux_untrained_s{s}.pt')
    lagres = {}; draws = {}
    cache = {}
    for kind, s, m in models():
        h, hp, pred = OP.run_model(m, d); cache[(kind, s)] = (h, hp, pred)
        Gm = OP.gain_rows(h, hp, d)
        post = np.full((N, T, 5), np.nan); prior = np.full((N, T, 5), np.nan); e = np.full((N, T, 2), np.nan)
        post[vis_rows], prior[vis_rows], e[vis_rows] = Gm['post'], Gm['prior'], Gm['e']
        # posterior readouts at ALL t>=T_MIN are needed for t+k (the probe from this fold applied to every h)
        allrows = tt >= OP.T_MIN
        pa = OC.crossfit_ridge(np.concatenate([h[allrows], hp[vis_rows]]), np.concatenate([d['states'][allrows], d['states'][vis_rows]]),
                               np.concatenate([ep[allrows], ep[vis_rows]]))
        post_all = np.full((N, T), np.nan); post_all[allrows] = pa[:allrows.sum(), 4]
        prior_mu = np.full((N, T), np.nan); prior_mu[vis_rows] = pa[allrows.sum():, 4]
        X = np.stack([e[..., 0] * prior[..., 2], e[..., 1] * prior[..., 3]], -1)
        row = {}
        for k in KS:
            ok = vis_rows.copy()
            if k: ok[:, T - k:] = False
            fut = np.full((N, T), np.nan); fut[:, :T - k] = post_all[:, k:]
            Xk, g = X[ok], ep[ok]; dM = (fut - prior_mu)[ok]; dO = (d['states'][..., 4] - prior_mu)[ok]
            def f(w):
                KM = OC._cov_coef(dM, Xk, w); KSt = OC._cov_coef(dO, Xk, w)
                uM, uS = Xk @ KM, Xk @ KSt; ww = np.ones(len(uM)) if w is None else w
                uS0 = uS - (ww * uS).sum() / ww.sum(); uM0 = uM - (ww * uM).sum() / ww.sum()
                return (ww * uM0 * uS0).sum() / (ww * uS0 ** 2).sum()
            lo, hi, dr = OC.boot(f, g, B=NB)
            row[k] = dict(point=float(f(None)), ci=[float(lo), float(hi)]); draws.setdefault((kind, k), []).append(dr)
        lagres.setdefault(kind, []).append(row)
        print('lag gain', kind, s, {k: round(v['point'], 3) for k, v in row.items()}, flush=True)
    # Bayes filter lagged (should be ~1 at every k)
    postB = B['post_m'][..., 4]; priorB = B['pred_m'][..., 4]
    eB = d['obs'] - B['pred_m'][..., :2]; XB = np.stack([eB[..., 0] * B['pred_m'][..., 2], eB[..., 1] * B['pred_m'][..., 3]], -1)
    brow = {}
    for k in KS:
        ok = vis_rows.copy()
        if k: ok[:, T - k:] = False
        fut = np.full((N, T), np.nan); fut[:, :T - k] = postB[:, k:]
        Xk = XB[ok]; dM = (fut - priorB)[ok]; dO = (d['states'][..., 4] - priorB)[ok]
        KM = OC._cov_coef(dM, Xk); KSt = OC._cov_coef(dO, Xk); uM, uS = Xk @ KM, Xk @ KSt
        brow[k] = float(np.cov(uM, uS)[0, 1] / uS.var(ddof=1))
    summ = {}
    for kind, rows in lagres.items():
        summ[kind] = {}
        for k in KS:
            lo, hi = OC.hier_interval(draws[(kind, k)])
            summ[kind][k] = dict(per_seed=[r[k]['point'] for r in rows], per_seed_ci=[r[k]['ci'] for r in rows],
                                 mean=float(np.mean([r[k]['point'] for r in rows])), hier_ci=[float(lo), float(hi)])
    summ['bayes_filter'] = brow
    res['lagged_mu_gain'] = summ
    # ---------------- (3) planted use gap (base_trained)
    st = OP.strata(d, B); rows = st['clear']; ug = {}
    rng = np.random.default_rng(0)
    for s in (0, 1, 2):
        h, hp, pred = cache[('base_trained', s)]
        I0 = OP.innovation_rows(hp, pred, d, B, rows)
        Wr = rng.normal(size=(hp.shape[-1], 2)); raw = hp[rows] @ Wr; raw = raw - raw.mean(0)
        c = np.sqrt((I0['e'] ** 2).mean(0) / (raw ** 2).mean(0)); delta = np.zeros_like(pred); delta[rows] = raw * c
        I1 = OP.innovation_rows(hp, pred + delta, d, B, rows)
        f = lambda w: np.concatenate([OC.excess_ratio(I0['r_own'], I0['e'], w), OC.excess_ratio(I0['r_refit'], I0['e'], w),
                                      OC.excess_ratio(I1['r_own'], I1['e'], w), OC.excess_ratio(I1['r_refit'], I1['e'], w)])
        lo, hi, _ = OC.boot(f, I0['groups'], B=NB)
        cross = 2 * (I0['r_own'] * (-delta[rows])).mean(0) / (I0['e'] ** 2).mean(0)
        ug[s] = dict(names=['own_before_x', 'own_before_y', 'refit_before_x', 'refit_before_y', 'own_planted_x', 'own_planted_y',
                            'refit_planted_x', 'refit_planted_y'], point=f(None).tolist(), ci=[lo.tolist(), hi.tolist()],
                     expected_own_increase=(1 + cross).tolist())
        print('use gap', s, np.round(f(None), 2), 'expected own increase', np.round(1 + cross, 2), flush=True)
    res['planted_use_gap'] = ug
    json.dump(res, open(f'{OUT}/novel_observer_extra.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
