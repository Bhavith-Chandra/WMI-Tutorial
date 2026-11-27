"""Aggregate per-seed results into results.json, CSVs and figures."""
import pickle, json, csv, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'experiments/out'
VARS = ['x', 'y', 'u', 'w', 'mu']
VLAB = {'x': '$x$', 'y': '$y$', 'u': '$u$', 'w': '$w$', 'mu': r'$\mu$'}
SEEDS = sorted(int(f.split('seed')[-1].split('.')[0]) for f in glob.glob(f'{OUT}/seed*.pkl'))
P = [pickle.load(open(f'{OUT}/seed{s}.pkl', 'rb')) for s in SEEDS]
R = [p['R'] for p in P]
DT = 0.1

plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'axes.linewidth': 0.6, 'lines.linewidth': 1.2, 'legend.frameon': False,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6})
GR = ['0.0', '0.35', '0.6', '0.8']
LS = ['-', '--', ':', '-.']


def ms(vals):
    a = np.array(vals, dtype=float)
    return a.mean(0), a.std(0)


def msd(vals):
    m, s = ms(vals)
    return {'mean': np.round(m, 4).tolist(), 'std': np.round(s, 4).tolist()}


def get(r, path):
    for k in path: r = r[k]
    return r


def agg(path):
    return msd([get(r, path) for r in R])


results = {'seeds': SEEDS, 'note': 'mean and std over seeds; lists are per variable [x,y,u,w,mu] or per rollout step'}
rows = []

# ---------- Exp 1 ----------
e1 = {}
for f in ['trained_h', 'untrained_h', 'last_obs', 'last_two_obs']:
    for key in ['r2', 'r2_visible', 'r2_occluded']:
        e1[f'{f}/{key}'] = agg(['exp1', f, key])
        m, s = ms([r['exp1'][f][key] for r in R])
        for i, v in enumerate(VARS):
            rows.append(dict(features=f, subset=key, variable=v, mean=m[i], std=s[i]))
e1['selectivity'] = {k: msd([r['exp1']['selectivity'][k] for r in R]) for k in R[0]['exp1']['selectivity']}
results['exp1_present'] = e1
with open(f'{OUT}/exp1_probes.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(f'{OUT}/exp1_selectivity.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['features/probe/task', 'mean_R2', 'std'])
    for k, v in e1['selectivity'].items(): w.writerow([k, v['mean'], v['std']])

fig, ax = plt.subplots(figsize=(4.6, 2.2))
names = [('trained_h', 'trained $h_t$'), ('untrained_h', 'untrained $h_t$'), ('last_two_obs', 'last two obs'), ('last_obs', 'last obs')]
hatches = ['', '////', '....', 'xxxx']
for i, (f, lab) in enumerate(names):
    m, s = ms([r['exp1'][f]['r2'] for r in R])
    ax.bar(np.arange(5) + (i - 1.5) * 0.2, np.clip(m, -0.1, None), 0.2, yerr=s, color=GR[i], hatch=hatches[i], edgecolor='0.2', linewidth=0.4, label=lab, error_kw=dict(lw=0.6, capsize=1.5))
ax.set_xticks(range(5)); ax.set_xticklabels([VLAB[v] for v in VARS]); ax.set_ylabel(r'probe $R^2$ (held-in test)'); ax.set_ylim(-0.1, 1.05)
ax.axhline(0, color='0.5', lw=0.5)
h, l = ax.get_legend_handles_labels(); fig.legend(h, l, fontsize=7, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(f'{OUT}/fig_probes_r2.pdf'); plt.close(fig)

# ---------- Exp 2 ----------
e2 = {}
rows = []
for var in ['u', 'w', 'mu']:
    for kind in ['probe', 'random']:
        for met in ['agreement', 'cosine', 'slope']:
            v = msd([r['exp2'][var][kind][met] for r in R]); e2[f'{var}/{kind}/{met}'] = v
            rows.append(dict(variable=var, direction=kind, metric=met, mean=v['mean'], std=v['std']))
    e2[f'{var}/probe/readout_change'] = {vv: msd([r['exp2'][var]['probe']['readout_change'][vv] for r in R]) for vv in VARS}
    e2[f'{var}/edit_norm'] = msd([r['exp2'][var]['edit_norm_mean'] for r in R])
    e2[f'{var}/h_norm'] = msd([r['exp2'][var]['h_norm_mean'] for r in R])
results['exp2_used'] = e2
with open(f'{OUT}/exp2_edits.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.1), sharey=False)
for ax, var, lab in [(axes[0], 'u', 'velocity edit ($u$)'), (axes[1], 'mu', r'friction edit ($\mu$)')]:
    k = np.arange(1, len(P[0]['curves2'][(var, 'true')][0]) + 1)
    for j, (kind, l) in enumerate([('true', 'true physics'), ('probe', 'probe direction'), ('random', 'random direction')]):
        m, s = ms([p['curves2'][(var, kind)][0] for p in P])
        ax.plot(k, m, color=GR[j], ls=LS[j], label=l); ax.fill_between(k, m - s, m + s, color=GR[j], alpha=0.2, lw=0)
    ax.set_xlabel('rollout step $k$'); ax.text(0.03, 0.95, lab, transform=ax.transAxes, va='top', fontsize=8)
axes[0].set_ylabel(r'mean $\|\Delta\hat p_k\|$ (table units)'); axes[1].legend(fontsize=7, loc='center right')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_edits.pdf'); plt.close(fig)

# ---------- Exp 3 ----------
e3 = {}; rows = []
keys = R[0]['exp3'].keys()
for key in keys:
    for cond in ['das', 'no_intervention', 'factual', 'random_rotation']:
        for met in ['iia', 'iia_informative', 'mean_err', 'informative_frac']:
            v = msd([r['exp3'][key][cond][met] for r in R]); e3[f'{key}/{cond}/{met}'] = v
            for j, (mm, ss) in enumerate(zip(v['mean'], v['std'])):
                rows.append(dict(setting=key, condition=cond, metric=met, k=j, mean=mm, std=ss))
results['exp3_das'] = e3
with open(f'{OUT}/exp3_das.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.1), sharey=True)
for ax, var, lab in [(axes[0], 'vel', 'velocity ($k_{sub}=2$)'), (axes[1], 'mu', r'friction $\mu$ ($k_{sub}=1$)')]:
    curves = [(f'{var}/trained/test', 'das', 'DAS, trained'), (f'{var}/trained/test', 'no_intervention', 'no intervention'),
              (f'{var}/trained/test', 'random_rotation', 'random rotation'), (f'{var}/untrained/test', 'das', 'DAS, untrained twin')]
    for j, (key, cond, l) in enumerate(curves):
        m, s = ms([r['exp3'][key][cond]['iia'] for r in R]); k = np.arange(len(m))
        ax.plot(k, m, color=GR[j], ls=LS[j], label=l, marker='o' if j == 0 else None, ms=2)
    m, s = ms([r['exp3'][f'{var}/trained/heldout']['das']['iia'] for r in R])
    ax.plot(k, m, color='0.0', ls=(0, (1, 3)), label=r'DAS, trained, held-out $\mu$')
    ax.set_xlabel('rollout step $k$'); ax.text(0.97, 0.95, lab, transform=ax.transAxes, ha='right', va='top', fontsize=8)
axes[0].set_ylabel(r'IIA$(k)$, $\tau=0.02$'); axes[0].legend(fontsize=6.5, loc='center right')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_das_iia.pdf'); plt.close(fig)

# ---------- Exp 4 ----------
e4 = {}; rows = []
for split, base in [('test', ['exp4']), ('heldout', ['exp6', 'exp4_heldout'])]:
    for cond in ['imagined', 'persistence', 'filtered']:
        v = agg(base + [cond]); e4[f'{split}/{cond}'] = v
        for k, (mm, ss) in enumerate(zip(v['mean'], v['std'])):
            for i, var in enumerate(VARS): rows.append(dict(split=split, condition=cond, k=k + 1, variable=var, mean=mm[i], std=ss[i]))
    for cond in ['imagined', 'persistence']:
        v = agg(base + ['occluded_start', cond]); e4[f'{split}/occluded_start/{cond}'] = v
        for k, (mm, ss) in enumerate(zip(v['mean'], v['std'])):
            for i, var in enumerate(VARS): rows.append(dict(split=split, condition='occluded_start_' + cond, k=k + 1, variable=var, mean=mm[i], std=ss[i]))
    e4[f'{split}/occluded_start/n'] = [get(r, base + ['occluded_start', 'n']) for r in R]
results['exp4_propagated'] = e4
with open(f'{OUT}/exp4_imagination.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.0), sharey=True)
for ax, (split, base, lab) in zip(axes, [('test', ['exp4'], r'held-in $\mu$'), ('heldout', ['exp6', 'exp4_heldout'], r'held-out $\mu$'),
                                          ('occ', ['exp4', 'occluded_start'], r'start inside occluder (held-in)')]):
    mi, _ = ms([get(r, base + ['imagined']) for r in R]); mp, _ = ms([get(r, base + ['persistence']) for r in R])
    k = np.arange(1, len(mi) + 1)
    for i, var in enumerate(['x', 'u', 'mu']):
        j = VARS.index(var)
        ax.plot(k, mi[:, j], color=GR[i], ls='-', label=f'{VLAB[var]} imagined')
        ax.plot(k, mp[:, j], color=GR[i], ls=':', label=f'{VLAB[var]} persistence')
    ax.set_xlabel('imagination step $k$'); ax.text(0.97, 0.05, lab, transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5)
    ax.set_ylim(-1, 1.02)
axes[0].set_ylabel(r'probe $R^2$ (clipped at $-1$)')
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=6.5, ncol=6, loc='upper center', bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{OUT}/fig_imagination_r2.pdf'); plt.close(fig)

# ---------- Exp 5 ----------
e5 = {'L_used': R[0]['exp5']['L_used'], 'L_numeric_max_opnorm': R[0]['exp5']['L_numeric_max_opnorm'],
      'frac_collision_free_windows': msd([r['exp5']['frac_collision_free_windows'] for r in R])}
rows = []
for mn in ['trained', 'untrained']:
    for key in ['e_k_nocol', 'e_k_all', 'e_k_col', 'delta_mean_per_k', 'bound_mean', 'bound_tightness', 'decoded_pos_err_nocol', 'decoded_pos_err_all']:
        v = agg(['exp5', mn, key]); e5[f'{mn}/{key}'] = v
        for k, (mm, ss) in enumerate(zip(v['mean'], v['std'])): rows.append(dict(model=mn, quantity=key, k=k, mean=mm, std=ss))
    for key in ['delta_bar', 'delta_p95', 'per_traj_bound_holds_frac_nocol', 'per_traj_bound_holds_frac_col', 'commutation_residual_mean',
                'commutation_residual_median', 'lyapunov_spectrum_per_s', 'lyapunov_leading_std_over_traj']:
        e5[f'{mn}/{key}'] = agg(['exp5', mn, key])
e5['true/lyapunov_spectrum_per_s'] = agg(['exp5', 'true', 'lyapunov_spectrum_per_s'])
e5['true/mean_mu'] = agg(['exp5', 'true', 'mean_mu'])
results['exp5_dynamics'] = e5
with open(f'{OUT}/exp5_dynamics.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(f'{OUT}/exp5_lyapunov_commutation.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['system', 'lambda_1..', 'commutation_residual_mean'])
    for mn in ['trained', 'untrained']: w.writerow([mn, e5[f'{mn}/lyapunov_spectrum_per_s'], e5[f'{mn}/commutation_residual_mean']])
    w.writerow(['true', e5['true/lyapunov_spectrum_per_s'], ''])
fig, ax = plt.subplots(figsize=(3.3, 2.2))
m, s = ms([r['exp5']['trained']['e_k_nocol'] for r in R]); k = np.arange(len(m))
ax.plot(k, m, color='0.0', marker='o', ms=2, label=r'$e_k$ (probe state error, no collision)')
ax.fill_between(k, m - s, m + s, color='0.0', alpha=0.15, lw=0)
mb, sb = ms([r['exp5']['trained']['bound_mean'] for r in R])
ax.plot(k, mb, color='0.4', ls='--', label=r'bound $L^k e_0+\bar\delta\sum_{j<k} L^j$')
mc, _ = ms([r['exp5']['trained']['e_k_col'] for r in R]); ax.plot(k, mc, color='0.6', ls=':', label=r'$e_k$ (windows with collision)')
md, _ = ms([[0] + r['exp5']['trained']['decoded_pos_err_nocol'] for r in R]); ax.plot(k[1:], md[1:], color='0.3', ls='-.', label='decoded position error')
ax.set_yscale('log'); ax.set_xlabel('rollout step $k$'); ax.set_ylabel('error (state units)'); ax.legend(fontsize=5.5, loc='lower right')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_bound.pdf'); plt.close(fig)
fig, ax = plt.subplots(figsize=(3.0, 2.0))
for j, (mn, l) in enumerate([('trained', 'trained'), ('untrained', 'untrained twin')]):
    m, s = ms([r['exp5'][mn]['lyapunov_spectrum_per_s'] for r in R])
    ax.errorbar(np.arange(1, len(m) + 1) + 0.1 * j, m, yerr=s, color=GR[j], marker='os'[j], ms=3, ls='none', label=l, capsize=1.5, lw=0.6)
m, s = ms([r['exp5']['true']['lyapunov_spectrum_per_s'] for r in R])
ax.plot(np.arange(1, len(m) + 1) - 0.1, m, color='0.0', marker='x', ls='none', label='true PushBall (4D)')
ax.axhline(0, color='0.6', lw=0.5); ax.set_xlabel('exponent index $i$'); ax.set_ylabel(r'$\lambda_i$ (1/s)'); ax.legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_lyapunov.pdf'); plt.close(fig)

# ---------- Exp 6 ----------
e6 = {k: msd([r['exp6']['probes'][k] for r in R]) for k in R[0]['exp6']['probes']}
adv = {}
rows = []
for k in R[0]['exp6']['adversarial']:
    if k == 'clean':
        v = msd([r['exp6']['adversarial'][k] for r in R]); adv['clean'] = v
        rows.append(dict(eps=0, attack='clean', probe_pos_err=v['mean'][0], probe_std=v['std'][0], model_pred_err=v['mean'][1], model_std=v['std'][1]))
    else:
        for att in ['random', 'pgd']:
            v = msd([r['exp6']['adversarial'][k][att] for r in R]); adv[f'{k}/{att}'] = v
            rows.append(dict(eps=float(k.split('=')[1]), attack=att, probe_pos_err=v['mean'][0], probe_std=v['std'][0], model_pred_err=v['mean'][1], model_std=v['std'][1]))
e6['adversarial(probe_pos_err, model_one_step_pred_err)'] = adv
results['exp6_generalized'] = e6
with open(f'{OUT}/exp6_heldout_probes.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['quantity', 'mean', 'std'])
    for k, v in e6.items():
        if k.startswith('adversarial'): continue
        w.writerow([k, v['mean'], v['std']])
with open(f'{OUT}/exp6_adversarial.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fig, ax = plt.subplots(figsize=(3.3, 2.2))
eps = sorted(set(r['eps'] for r in rows if r['eps'] > 0))
for j, (att, l) in enumerate([('pgd', 'PGD'), ('random', 'random sign')]):
    pe = [next(r for r in rows if r['eps'] == e and r['attack'] == att) for e in eps]
    ax.plot(eps, [p['probe_pos_err'] for p in pe], color='0.0', ls=LS[j], marker='o', ms=2.5, label=f'probe position error, {l}')
    ax.plot(eps, [p['model_pred_err'] for p in pe], color='0.55', ls=LS[j], marker='s', ms=2.5, label=f'model next-step error, {l}')
c = rows[0]; ax.axhline(c['probe_pos_err'], color='0.0', lw=0.5, ls=(0, (1, 2))); ax.axhline(c['model_pred_err'], color='0.55', lw=0.5, ls=(0, (1, 2)))
ax.set_xscale('log'); ax.set_xticks(eps); ax.set_xticklabels([f'{e:g}' for e in eps]); ax.minorticks_off(); ax.set_xlabel(r'$L_\infty$ budget $\epsilon$ (table units)'); ax.set_ylabel('mean error (table units)'); ax.legend(fontsize=6)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_adversarial.pdf'); plt.close(fig)

results['timing_s_per_seed'] = [r['timing_s'] for r in R]
json.dump(results, open(f'{OUT}/results.json', 'w'), indent=1)
print('ok', SEEDS)
