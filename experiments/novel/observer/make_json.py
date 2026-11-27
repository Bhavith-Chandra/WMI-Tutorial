"""Assemble out/novel_observer.json (+ novel_observer.csv) for Group A from:
  the closed-form spring-ball oracle (novel.observer_lg.lg_report),
  out/novel_observer_pushball_summary.json (run_pushball.py),
  out/novel_observer_conflict_key.json (conflict_orthogonality.py),
  the aux-model training logs,
and apply the admission rule of NEW_METHODS_SPEC.md with criteria fixed in this file (ADMISSION_CRITERIA)."""
import sys, json, csv
sys.path.insert(0, 'wmi_audit')
import numpy as np
from wmi_audit.novel.observer_lg import lg_report

OUT = 'experiments/out'
V = ['x', 'y', 'u', 'w', 'mu']
ADMISSION_CRITERIA = {
    'sufficiency': 'LG: identity exact (<1e-8) for every zoo model and S=1 for Kalman; positive: aux-friction GRU S_mu '
                   'hierarchical CI lower > baseline S_mu CI upper, and S_mu >= (head R2 vs Bayes mean) - 0.02 '
                   '(probe recovers what the planted head carries); negative: untrained twin S_mu CI upper < trained '
                   'S_mu CI lower for both families; PushBall 3 seeds with intervals; pytest passes.',
    'gain': 'LG: Kalman ratio = 1 exactly and planted gains x0.3/x3 recovered; positive: the Bayes filter run through '
            'the same estimator on PushBall gives |rho-1| <= 0.1 for every variable, and the aux-friction GRU gives '
            'rho_mu with hierarchical CI inside [0.75, 1.33]; negative: untrained twin rho_mu CI excludes 1; '
            'PushBall 3 seeds with intervals; pytest passes.',
    'innovation': 'LG: identity exact, X=1 iff Kalman; positive: planted predictor (Bayes + known delta) recovers '
                  'X=2 within 5%; negative: untrained twin X CI lower > 2; PushBall 3 seeds with intervals; pytest.',
    'orthogonality_certify': 'Admitted only as a rejection test (theorem); as a certificate it fails by '
                             'Prop. obs-ortho (iii) and by the PushBall power gap.',
}


def pick(summ, kind, m, stat_idx=None, stratum=None):
    s = summ[kind][m] if stratum is None else summ[kind][m][stratum]
    mean, lo, hi = np.array(s['mean']), np.array(s['hier_ci'][0]), np.array(s['hier_ci'][1])
    ps = np.array(s['per_seed']); ps_ci = np.array(s['per_seed_ci'])
    if stat_idx is not None:
        idx = (stat_idx,) if not isinstance(stat_idx, tuple) else stat_idx
        mean, lo, hi = mean[idx], lo[idx], hi[idx]; ps = ps[(slice(None),) + idx]; ps_ci = ps_ci[(slice(None), slice(None)) + idx]
    return dict(mean=mean.tolist(), ci=[lo.tolist(), hi.tolist()], per_seed=ps.tolist(), per_seed_ci=ps_ci.tolist())


def main():
    lg = lg_report()
    pb = json.load(open(f'{OUT}/novel_observer_pushball_summary.json'))
    cf = json.load(open(f'{OUT}/novel_observer_conflict_key.json'))
    aux_logs = [json.load(open(f'{OUT}/novel_observer_models/aux_log_s{s}.json')) for s in (0, 1, 2)]
    J = dict(group='observer', variables=V, admission_criteria=ADMISSION_CRITERIA,
             lg={k: v for k, v in lg.items()}, sets={}, conflict=cf,
             extra_controls=json.load(open(f'{OUT}/novel_observer_extra.json')),
             knn_ceiling_on_bayes_belief=json.load(open(f'{OUT}/novel_observer_knn_ceiling.json')),
             aux_training=dict(lam=aux_logs[0]['lam'], iters=aux_logs[0]['iters'], final=[l['log'][-1] for l in aux_logs]))
    for sname, S in pb.items():
        M1, M2 = S['names']['m1'], S['names']['m2']
        row = dict(n_episodes=S['n_episodes'], n_flagged=S['n_flagged'], filter_quality_all=S['filter_quality_all'],
                   filter_quality_unflagged=S['filter_quality_unflagged'], strata_rows=S['strata_rows'],
                   bayes_gain=S['bayes_gain'], planted_innovation=S['planted_innovation'])
        for kind in ('base_trained', 'base_untrained', 'aux_trained', 'aux_untrained'):
            if kind not in S: continue
            k = {}
            for i, nm in enumerate(M1): k[f'm1_{nm}'] = pick(S, kind, 'm1', i)
            for i, nm in enumerate(M2): k[f'm2_{nm}'] = pick(S, kind, 'm2', (slice(None), i))
            for st in S[kind]['m3']:
                k[f'm3_X_own_{st}'] = pick(S, kind, 'm3', 0, st); k[f'm3_X_refit_{st}'] = pick(S, kind, 'm3', 1, st)
            # identity discrepancy |measured R2(v|z) - (R2_B - (1-S) Var m/Var v)| per seed
            ps = np.array(S[kind]['m1']['per_seed'])
            k['m1_identity_max_abs_err'] = float(np.abs(ps[:, 2] - ps[:, 3]).max())
            k['extra'] = S[kind]['extra']
            row[kind] = k
        J['sets'][sname] = row
    # ------------------------------------------------------------------ admission decisions
    T = J['sets']['test_unflagged']; adm = {}
    lg_id = max(np.abs(np.array(v['r2_true']) - np.array(v['identity_pred'])).max() for kk, v in lg.items() if not kk.startswith('_'))
    smu = lambda kind: (T[kind]['m1_sufficiency']['mean'][4], T[kind]['m1_sufficiency']['ci'][0][4], T[kind]['m1_sufficiency']['ci'][1][4])
    head = np.mean([e['head_r2_vs_bayes_mean'] for e in T['aux_trained']['extra']])
    c1 = dict(lg_identity_max_err=lg_id, lg_ok=bool(lg_id < 1e-8 and abs(lg['exact Kalman']['sufficiency'][1] - 1) < 1e-8),
              pos_ok=bool(smu('aux_trained')[1] > smu('base_trained')[2] and smu('aux_trained')[0] >= head - 0.02),
              head_r2_vs_bayes_mean=float(head),
              neg_ok=bool(smu('base_untrained')[2] < smu('base_trained')[1] and smu('aux_untrained')[2] < smu('aux_trained')[1]),
              pushball_identity_max_err=max(T[k]['m1_identity_max_abs_err'] for k in ('base_trained', 'aux_trained', 'base_untrained', 'aux_untrained')))
    c1['admit'] = c1['lg_ok'] and c1['pos_ok'] and c1['neg_ok']
    bg = np.array(T['bayes_gain']['point'])[:, 0]
    rmu = lambda kind: (T[kind]['m2_ratio']['mean'][4], T[kind]['m2_ratio']['ci'][0][4], T[kind]['m2_ratio']['ci'][1][4])
    g_lg = lg['exact Kalman']['gain']['ratio']
    c2 = dict(lg_ok=bool(np.allclose(g_lg, 1, atol=1e-8)), bayes_filter_ratios=bg.tolist(),
              bayes_ok=bool(np.abs(bg - 1).max() <= 0.1), aux_rho_mu=rmu('aux_trained'),
              pos_ok=bool(np.abs(bg - 1).max() <= 0.1 and rmu('aux_trained')[1] >= 0.75 and rmu('aux_trained')[2] <= 1.33),
              untrained_rho_mu=rmu('base_untrained'), aux_untrained_rho_mu=rmu('aux_untrained'),
              neg_ok=bool(not (rmu('base_untrained')[1] <= 1 <= rmu('base_untrained')[2]) and not (rmu('aux_untrained')[1] <= 1 <= rmu('aux_untrained')[2])))
    c2['admit'] = c2['lg_ok'] and c2['pos_ok'] and c2['neg_ok']
    pl = T['planted_innovation']
    xl = lambda kind: T[kind]['m3_X_own_clear']['ci'][0]
    c3 = dict(lg_ok=bool(abs(lg['exact Kalman']['innovation']['own']['excess_ratio'] - 1) < 1e-10),
              planted=pl, pos_ok=bool(np.abs(np.array(pl['measured']) / 2 - 1).max() <= 0.05),
              neg_ok=bool(min(xl('base_untrained')) > 2 and min(xl('aux_untrained')) > 2))
    c3['admit'] = c3['lg_ok'] and c3['pos_ok'] and c3['neg_ok']
    adm['belief_sufficiency'] = c1; adm['gain_calibration'] = c2; adm['innovation_audit'] = c3
    adm['orthogonality_as_certificate'] = dict(admit=False, reason='Prop. obs-ortho (iii); PushBall leak-free R2 ~0.02 '
                                               'against an available 1-1/X ~0.75')
    J['admission'] = adm
    json.dump(J, open(f'{OUT}/novel_observer.json', 'w'), indent=1, default=float)
    # flat csv of headline rows
    with open(f'{OUT}/novel_observer.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['set', 'model', 'metric', 'variable', 'mean', 'ci_lo', 'ci_hi'])
        for sname, row in J['sets'].items():
            for kind in ('base_trained', 'base_untrained', 'aux_trained', 'aux_untrained'):
                if kind not in row: continue
                for met in ('m1_bayes_r2', 'm1_sufficiency', 'm1_r2_true', 'm1_info_fraction', 'm1_sufficiency_knn', 'm2_ratio'):
                    for j, v in enumerate(V):
                        d = row[kind][met]; w.writerow([sname, kind, met, v, d['mean'][j], d['ci'][0][j], d['ci'][1][j]])
                for st in ('clear', 'visible', 'first_visible'):
                    for met in (f'm3_X_own_{st}', f'm3_X_refit_{st}'):
                        for j, v in enumerate(['x', 'y']):
                            d = row[kind][met]; w.writerow([sname, kind, met, v, d['mean'][j], d['ci'][0][j], d['ci'][1][j]])
    print(json.dumps(adm, indent=1, default=float))


if __name__ == '__main__':
    main()
