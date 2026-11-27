"""Merge demo outputs into results.json["v5"] and write v5_*.csv + v5_cost_table.csv.
Usage: python aggregate_v5.py [--results PATH] [--csv-dir DIR]"""
import os, sys, json, csv, argparse, platform
import numpy as np
import ctx as X

ap = argparse.ArgumentParser(); ap.add_argument('--results', default=None); ap.add_argument('--csv-dir', default=X.OUT)
args = ap.parse_args()
L = lambda n: json.load(open(os.path.join(X.OUT, n)))
t16, b1, vb, ce, bp = L('t1_t6.json'), L('b1.json'), L('v5_b.json'), L('cost_extra.json'), L('b1_posthoc.json')
T = {}
for n in ['t1_t6.json', 'b1.json', 'b1_posthoc.json', 'v5_b.json', 'cost_extra.json']:
    for k, v in L('timings_' + n).items(): T.setdefault(k, []).extend(v)
S = vb['summary']


def _posthoc_summary(bp):
    from wmi_audit.stats import seed_ci
    out = {}
    for vn in bp:
        for met in ['euclidean', 'mahalanobis']:
            for q in ['changed_edit', 'changed_random', 'changed_edit_minus_random', 'corr_edit_true', 'corr_random_true', 'corr_edit_minus_random']:
                vals = [bp[vn][s][f'decision/{met}'][q]['value'] for s in '012']; m, lo, hi = seed_ci(vals)
                out[f'{vn}/decision/{met}/{q}'] = dict(mean=m, seed_ci95=[lo, hi], per_seed=vals)
            for k in ['k=4', 'k=8', 'k=16']:
                for q in ['slope_edit', 'slope_random']:
                    vals = [bp[vn][s][f'edit_slope/{met}'][k][q] for s in '012']; m, lo, hi = seed_ci(vals)
                    out[f'{vn}/edit_slope/{met}/{k}/{q}'] = dict(mean=m, seed_ci95=[lo, hi], per_seed=vals)
    return out

v5 = dict(
    note=('v5 experiments (tutorial v5). Produced by paper_v4/code/wmi_audit/run_all_demos.py with the tested package '
          'wmi_audit. seed_ci95 = t-interval over training seeds 0-2 (multiplier 4.30); per-seed episode-bootstrap CIs are in '
          'the per_seed blocks. Existing PushBall models were not retrained; B1 adds new planted models.'),
    B1_planted_positive_control={vn: dict(verdict=b1[vn]['verdict'], summary=b1[vn]['summary'],
                                          per_seed={s: {k: v for k, v in b1[vn][s].items()} for s in ['0', '1', '2']})
                                 for vn in ['original', 'mu_input', 'vel_obs']},
    B1_posthoc_diagnostics=dict(note='POST HOC (after seeing the pre-declared verdicts): decision relevance with Euclidean (v4) and '
                                     'Mahalanobis controls, and friction-edit slope on decoded positions vs the matched world edit.', per_model=bp,
                                summary=_posthoc_summary(bp)),
    B2_logged_push={k: v for k, v in S.items() if k.startswith('B2/')},
    B3_controllability_null={k: v for k, v in t16['summary'].items() if k.startswith('B3_') or k in ('T3_model_diag', 'T3_mu_over_u')},
    B4_calibration=dict(summary={k: v for k, v in S.items() if k.startswith('B4/')},
                        per_seed={s: vb['per_seed'][s]['B4'] for s in ['0', '1', '2']}),
    B5_omega=dict(summary={k: v for k, v in S.items() if k.startswith('B5/')},
                  per_seed={s: vb['per_seed'][s]['B5'] for s in ['0', '1', '2']}),
    C6_guarantee=dict(summary={k: v for k, v in S.items() if k.startswith('C6/')},
                      per_seed={s: vb['per_seed'][s]['C6'] for s in ['0', '1', '2']},
                      definition='X_t: |D(F(h_t, a_t)) - s_{t+1}[pos]| > tau = 0.02, h_t filtered on the trajectory itself; '
                                 'executed = chosen MPC plan run in the simulator from s_t0 (t0 = 24, 10 steps, 200 episodes, '
                                 'fresh observation noise); logged = held-out test trajectories at the same steps. '
                                 'union_bound = sum_t Pr(X_t) over H = 10; empirical_any_miss = Pr(any X_t).'),
    package_T1_T6=t16['summary'],
    cost_extra=ce,
    timings_raw=T,
    environment=dict(python=platform.python_version(), machine=platform.machine(), cpu_count=os.cpu_count()),
)

# ---------------- cost table ----------------
REQ = [  # technique, timing keys, simulator, ground-truth labels, real executions, retraining, notes
    ('Probes + controls (trained, twin, obs baselines)', ['probes_with_controls'], 'no', 'yes (state labels)', 'no', 'no (twin = saved init weights)', 'episode-split CV; seed 0, 4 feature sets'),
    ('Transfer vs refit / calibration (B4)', ['B4_calibration'], 'no', 'yes', 'no', 'no', 'per seed, both scopes and both probes'),
    ('Belief diff (T1)', ['T1_belief_diff'], 'only to validate the estimator', 'no for the fit; true parameter to score it', 'no', 'no', '40-step imagination, null + logged pushes, 2 splits'),
    ('Logged-push confound check (B2)', ['B2_logged_push'], 'world check only', 'true parameter to score', 'no', 'no', ''),
    ('Metamorphic tests (T2)', ['T2_metamorphic'], 'no', 'no (true error only for reference)', 'no', 'no', 'mirror + noise floor + composition'),
    ('Controllability Gramian (T3)', ['T3_gramian'], 'for the comparison (or known dynamics)', 'yes (readout labels)', 'no', 'no', '200 starts, K = 8, vmap(jacrev)'),
    ('Gramian nulls (B3)', ['B3_controllability_nulls'], 'no', 'yes', 'no', 'no', 'twin + 20 shuffled-label + 50 random readouts + shuffled actions'),
    ('Surprise decomposition (T4)', ['T4_surprise'], 'no', 'yes (for error correlation)', 'no', 'no', ''),
    ('Interventional graph (T5)', ['T5_graph'], 'for the comparison', 'yes', 'no', 'no', 'whitened + Euclidean'),
    ('Joint edits + support filter', ['joint_edits'], 'yes (matched world edit)', 'yes', 'no', 'no', 'seed 0; 2 metrics x (edit, random)'),
    ('DAS / interchange, one restart (fit)', ['DAS_one_restart'], 'yes (counterfactual targets)', 'yes', 'no', 'no', 'velocity, 4000 pairs, 400 steps; x4 restarts x seeds x variables in a full audit'),
    ('DAS evaluation', ['DAS_eval'], 'yes', 'yes', 'no', 'no', '1500 pairs, 16 steps'),
    ('Exploitation audit: XGap, Omega, null (B5)', ['B5_exploitation_audit'], 'yes, or real executions of all candidates', 'no', 'yes without a simulator (unsafe on road)', 'no', '200 episodes x 256 candidates x 10 steps, per force scale'),
    ('WM-relative guarantee (C6)', ['C6_guarantee'], 'no if executed trajectories are logged with state labels', 'yes (true next position)', 'yes (the deployed policy\'s trajectories)', 'no', ''),
    ('Decision relevance + graph (B1 intervention corner)', ['B1_intervention'], 'yes (true planner on edited state)', 'yes', 'no', 'no', 'per model'),
    ('Representation corner (B1)', ['B1_representation'], 'no', 'yes', 'no', 'no', 'per model'),
    ('Behaviour corner (B1)', ['B1_behaviour'], 'no', 'true parameter to score', 'no', 'no', 'per model'),
    ('Cross-seed disagreement (T6)', ['T6_cross_seed'], 'no', 'no (yes to score as a detector)', 'no', 'YES: >= 3 independently trained models', 'cost here excludes training (~165 s per seed for PushBall)'),
    ('Encoding pass (shared)', ['encode'], 'no', 'no', 'no', 'no', '1500 train + 2 x 600 test/held-out episodes'),
]
rows = []
for name, keys, sim, lab, real, ret, note in REQ:
    ent = [e for k in keys for e in T.get(k, [])]
    if not ent: continue
    secs = [e['seconds'] for e in ent]; cpu = [e.get('cpu_seconds', np.nan) for e in ent]; la = [e.get('loadavg_1min', np.nan) for e in ent]
    counts = {k: v for k, v in ent[0].items() if k not in ('seconds', 'threads', 'cpu_seconds', 'loadavg_1min')}
    rows.append(dict(technique=name, wallclock_s_mean_per_run=round(float(np.mean(secs)), 2), wallclock_s_max=round(float(np.max(secs)), 2),
                     cpu_s_mean_per_run=round(float(np.nanmean(cpu)), 2) if np.isfinite(cpu).any() else '', loadavg_1min_mean=round(float(np.nanmean(la)), 2) if np.isfinite(la).any() else '',
                     n_runs=len(secs), cpu_threads=ent[0]['threads'], data_per_run=';'.join(f'{k}={v}' for k, v in counts.items()),
                     needs_simulator=sim, needs_ground_truth_labels=lab, needs_real_executions=real, needs_retraining=ret, notes=note))
rows.append(dict(technique='Training one PushBall RSSM (reference)', wallclock_s_mean_per_run=165, wallclock_s_max='', cpu_s_mean_per_run='', loadavg_1min_mean='', n_runs=3, cpu_threads=1,
                 data_per_run='4000 episodes x 3000 iterations', needs_simulator='data only', needs_ground_truth_labels='no', needs_real_executions='no',
                 needs_retraining='-', notes='from experiments/README.md runtime section (v4), not re-measured'))
v5['cost_table'] = rows


def wcsv(name, rows_, fields=None):
    path = os.path.join(args.csv_dir, name)
    fields = fields or list(rows_[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows_)


def flat_rows(d, prefix=''):
    out = []
    for k, v in d.items():
        if isinstance(v, dict) and 'mean' in v and 'seed_ci95' in v:
            mn = np.asarray(v['mean'], dtype=float); lo = np.asarray(v['seed_ci95'][0], dtype=float); hi = np.asarray(v['seed_ci95'][1], dtype=float)
            out.append(dict(key=prefix + k, mean=np.round(mn, 5).tolist(), seed_ci95_lo=np.round(lo, 5).tolist(), seed_ci95_hi=np.round(hi, 5).tolist(),
                            per_seed=np.round(np.asarray(v['per_seed'], dtype=float), 5).tolist()))
    return out


wcsv('v5_cost_table.csv', rows)
wcsv('v5_B1_planted.csv', [dict(model=vn, **r) for vn in ['original', 'mu_input', 'vel_obs'] for r in flat_rows(b1[vn]['summary'])])
wcsv('v5_B1_verdicts.csv', [dict(model=vn, **{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in b1[vn]['verdict'].items()}) for vn in ['original', 'mu_input', 'vel_obs']])
wcsv('v5_B2_logged_push.csv', flat_rows(v5['B2_logged_push']))
wcsv('v5_B3_controllability_null.csv', flat_rows(v5['B3_controllability_null']))
wcsv('v5_B4_calibration.csv', flat_rows(v5['B4_calibration']['summary']))
wcsv('v5_B5_omega.csv', flat_rows(v5['B5_omega']['summary']))
wcsv('v5_C6_guarantee.csv', flat_rows(v5['C6_guarantee']['summary']))
wcsv('v5_T1_T6_package.csv', flat_rows(t16['summary']))
wcsv('v5_B1_posthoc.csv', flat_rows(v5['B1_posthoc_diagnostics']['summary']))

res_path = args.results
if res_path:
    r = json.load(open(res_path)) if os.path.exists(res_path) else {}
    r['v5'] = json.loads(json.dumps(v5, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    json.dump(r, open(res_path, 'w'), indent=1)
    print('wrote', res_path)
json.dump(json.loads(json.dumps(v5, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))), open(os.path.join(X.OUT, 'results_v5.json'), 'w'), indent=1)
print('wrote CSVs to', args.csv_dir)
