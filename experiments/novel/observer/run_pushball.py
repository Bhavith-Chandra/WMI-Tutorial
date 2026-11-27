"""Group A ("The ideal observer") on PushBall: belief sufficiency, gain calibration, innovation audit, against the
SMC Bayes filter, for baseline GRU world models (trained + untrained twin) and the positive-control GRU with an
auxiliary friction head (trained + untrained twin), 3 seeds each, on
  test_unflagged (main: train-range mu, SMC-flagged episodes removed), test_all (sensitivity: flagged kept),
  heldout_unflagged / heldout_all (mu in [2.5, 3.5], never seen in training; SMC uses the held-out prior).
Probes are cross-fitted by episode (2 folds) inside each set; intervals: episode bootstrap within seed (B draws)
and a hierarchical seed+episode bootstrap across seeds.
Writes out/novel_observer_pushball.pkl (all draws) and out/novel_observer_pushball_summary.json."""
import sys, json, pickle, time, os
sys.path.insert(0, 'wmi_audit')
import numpy as np, torch
from wmi_audit import pushball as P
from wmi_audit.novel import observer_core as OC, observer_pushball as OP
from wmi_audit.novel.observer_models import load_aux
from wmi_audit.novel.observer_smc import flag_failures, filter_quality

torch.set_num_threads(int(os.environ.get('THREADS', 2)))
OUT = 'experiments/out'; MD = f'{OUT}/novel_observer_models'
NB = int(os.environ.get('NB', 300))
SETS = os.environ.get('SETS', 'test_unflagged,test_all,heldout_unflagged,heldout_all').split(',')


def load_set(name, data):
    split = name.split('_')[0]
    if split == 'test':
        B = dict(np.load(f'{OUT}/belief_smc_test.npz')); flag = np.load(f'{OUT}/belief_smc_test_flag.npy')
    else:
        B = dict(np.load(f'{OUT}/novel_observer_smc_heldout.npz')); flag = B.pop('flag')
    d = {k: v[:len(B['post_m'])] for k, v in data[split].items()}
    keep = ~flag if name.endswith('unflagged') else np.ones(len(flag), bool)
    return {k: v[keep] for k, v in d.items()}, {k: v[keep] for k, v in B.items()}, flag


def models():
    for seed in [int(x) for x in os.environ.get('SEEDS', '0,1,2').split(',')]:
        yield 'base_trained', seed, P.load_model('trained', seed, model_dir=OUT)
        yield 'base_untrained', seed, P.load_model('untrained', seed, model_dir=OUT)
        if os.path.exists(f'{MD}/aux_trained_s{seed}.pt'):
            yield 'aux_trained', seed, load_aux(f'{MD}/aux_trained_s{seed}.pt')
            yield 'aux_untrained', seed, load_aux(f'{MD}/aux_untrained_s{seed}.pt')


def m1_stats(R, w, knn):
    s = OC.sufficiency_from_oof(R['v'], R['m'], R['v_hat'], R['m_hat'], w)
    out = [s['bayes_r2'], s['sufficiency'], s['r2_true'], s['identity_pred'], s['info_fraction']]
    vis = R['vis']; ww = np.ones(len(vis)) if w is None else w
    out.append(OC.r2(R['m'][vis], R['m_hat'][vis], ww[vis])); out.append(OC.r2(R['m'][~vis], R['m_hat'][~vis], ww[~vis]))
    out.append(OC.r2(R['m'], R['m_hat_knn'], w) if knn else np.full(5, np.nan))
    return np.stack(out)          # (8 stats, 5 vars)


M1_NAMES = ['bayes_r2', 'sufficiency', 'r2_true', 'identity_pred', 'info_fraction', 'sufficiency_visible',
            'sufficiency_occluded', 'sufficiency_knn']


def m2_stats(G, w):
    t = OP.gain_table(G['post'], G['prior'], G['truth'], G['e'], w)
    return np.array([[t[v]['ratio'], t[v]['K_model'][0 if j != 1 and j != 3 else 1] if j < 4 else t[v]['K_model'].sum(),
                      t[v]['K_oracle'][0 if j != 1 and j != 3 else 1] if j < 4 else t[v]['K_oracle'].sum(),
                      t[v]['gain_model_r2']] for j, v in enumerate(OP.VARS)])   # (5 vars, 4)


M2_NAMES = ['ratio', 'K_model_own_coord', 'K_oracle_own_coord', 'gain_model_r2']


def m3_stats(I, w):
    return np.stack([OC.excess_ratio(I['r_own'], I['e'], w), OC.excess_ratio(I['r_refit'], I['e'], w)])   # (2, 2)


def summarise(per_seed_point, per_seed_draws):
    """per_seed_point: list of arrays; per_seed_draws: list of (B, ...) arrays."""
    pts = np.stack(per_seed_point)
    ci_seed = [np.nanpercentile(dr, [2.5, 97.5], 0) for dr in per_seed_draws]
    lo, hi = OC.hier_interval(per_seed_draws)
    return dict(per_seed=pts.tolist(), per_seed_ci=[c.tolist() for c in ci_seed], mean=np.nanmean(pts, 0).tolist(),
                sd=np.nanstd(pts, 0, ddof=1).tolist(), hier_ci=[lo.tolist(), hi.tolist()])


def main():
    data = P.load_data(f'{OUT}/data.npz'); res = {}
    for sname in SETS:
        t0 = time.time()
        d, B, flag = load_set(sname, data)
        split = sname.split('_')[0]
        full_d = {k: v[:len(flag)] for k, v in data[split].items()}
        full_B = dict(np.load(f'{OUT}/belief_smc_test.npz')) if split == 'test' else dict(np.load(f'{OUT}/novel_observer_smc_heldout.npz'))
        sr = dict(n_episodes=len(d['mask']), n_flagged=int(flag.sum()),
                  filter_quality_all=filter_quality(full_d['states'], full_B),
                  filter_quality_unflagged=filter_quality(full_d['states'], full_B, ~flag))
        st = OP.strata(d, B)
        sr['strata_rows'] = {k: int(v.sum()) for k, v in st.items()}
        # Bayes filter itself: gain ratio must be 1 (estimator check) and its own innovation X = 1 by definition
        BG = OP.bayes_gain_rows(d, B)
        pt = m2_stats(BG, None); lo, hi, _ = OC.boot(lambda w: m2_stats(BG, w), BG['groups'], B=NB)
        sr['bayes_gain'] = dict(point=pt.tolist(), ci=[lo.tolist(), hi.tolist()], names=M2_NAMES)
        # planted innovation control: ohat = Bayes prediction + delta, delta = c * predicted velocity * dt with
        # c chosen so that E delta^2 / E e^2 = 1 (expected X = 2 if the Bayes innovation is orthogonal to delta)
        rows = st['clear']; e = d['obs'][rows] - B['pred_m'][rows][:, :2]; vel = B['pred_m'][rows][:, 2:4] * P.DT
        c = np.sqrt((e ** 2).mean(0) / (vel ** 2).mean(0)); delta = c * vel
        g_cl = OP.ep_grid(*d['mask'].shape)[0][rows]
        pl = lambda w: OC.excess_ratio(e - delta, e, w)
        lo, hi, _ = OC.boot(pl, g_cl, B=NB)
        sr['planted_innovation'] = dict(expected=2.0, measured=pl(None).tolist(), ci=[lo.tolist(), hi.tolist()],
                                        cross_term=(2 * (e * delta).mean(0) / (e ** 2).mean(0)).tolist())
        acc = {}
        for kind, seed, m in models():
            h, hp, pred = OP.run_model(m, d)
            knn = (sname == 'test_unflagged')
            R = OP.sufficiency_rows(h, d, B, knn=knn)
            p1 = m1_stats(R, None, knn); _, _, d1 = OC.boot(lambda w: m1_stats(R, w, knn), R['groups'], B=NB)
            G = OP.gain_rows(h, hp, d)
            p2 = m2_stats(G, None); _, _, d2 = OC.boot(lambda w: m2_stats(G, w), G['groups'], B=NB)
            p3, d3 = {}, {}
            for stn in ('clear', 'visible', 'first_visible'):
                I = OP.innovation_rows(hp, pred, d, B, st[stn])
                p3[stn] = m3_stats(I, None); d3[stn] = OC.boot(lambda w: m3_stats(I, w), I['groups'], B=NB)[2]
            extra = {}
            if kind == 'aux_trained':            # the head's own readout: lower bound on S_mu
                with torch.no_grad():
                    mh = m.mu_hat(torch.as_tensor(h, dtype=torch.float32)).numpy()
                sel = OP.ep_grid(*d['mask'].shape)[1] >= OP.T_MIN
                extra['head_r2_vs_bayes_mean'] = float(OC.r2(B['post_m'][..., 4][sel], mh[sel])[0])
                extra['head_r2_vs_true_mu'] = float(OC.r2(d['states'][..., 4][sel], mh[sel])[0])
            a = acc.setdefault(kind, dict(p1=[], d1=[], p2=[], d2=[], p3={k: [] for k in p3}, d3={k: [] for k in p3}, extra=[]))
            a['p1'].append(p1); a['d1'].append(d1); a['p2'].append(p2); a['d2'].append(d2); a['extra'].append(extra)
            for k in p3: a['p3'][k].append(p3[k]); a['d3'][k].append(d3[k])
            print(sname, kind, seed, 'S', np.round(p1[1], 3), 'gain', np.round(p2[:, 0], 3), 'X_clear own/refit',
                  np.round(p3['clear'], 2), extra, round(time.time() - t0), flush=True)
        for kind, a in acc.items():
            sr[kind] = dict(m1=summarise(a['p1'], a['d1']), m2=summarise(a['p2'], a['d2']),
                            m3={k: summarise(a['p3'][k], a['d3'][k]) for k in a['p3']}, extra=a['extra'])
        sr['names'] = dict(m1=M1_NAMES, m2=M2_NAMES, m3=['own', 'refit'], vars=OP.VARS)
        res[sname] = sr
        pickle.dump(res, open(f'{OUT}/novel_observer_pushball.pkl', 'wb'))
    json.dump(res, open(f'{OUT}/novel_observer_pushball_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
