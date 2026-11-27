"""Aggregate Revision-1 analyses into results.json['revision1'], rev1_*.csv and fig_rev1_*.pdf."""
import pickle, json, csv, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'experiments/out'
SEEDS = sorted(int(f.split('seed')[-1].split('.')[0]) for f in glob.glob(f'{OUT}/rev1_seed*.pkl'))
R = [pickle.load(open(f'{OUT}/rev1_seed{s}.pkl', 'rb')) for s in SEEDS]
T975 = {2: 4.303, 3: 3.182, 4: 2.776}[len(SEEDS) - 1] if len(SEEDS) > 1 else np.nan
VARS = ['x', 'y', 'u', 'w', 'mu']
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'axes.linewidth': 0.6, 'lines.linewidth': 1.2, 'legend.frameon': False})


def get(r, path):
    for k in path: r = r[k]
    return r


def S(path):
    """across-seed summary: mean, sd, 95% t-interval (n=len(SEEDS))."""
    a = np.array([get(r, path) for r in R], dtype=float)
    m, s = a.mean(0), a.std(0, ddof=1)
    h = T975 * s / np.sqrt(len(a))
    rd = lambda x: np.round(x, 4).tolist()
    return {'mean': rd(m), 'sd': rd(s), 'seed_ci95': [rd(m - h), rd(m + h)]}


def Sboot(path_lo, path_hi):
    """mean over seeds of within-seed episode-bootstrap 95% CI bounds."""
    lo = np.array([get(r, path_lo) for r in R], float).mean(0); hi = np.array([get(r, path_hi) for r in R], float).mean(0)
    return [np.round(lo, 4).tolist(), np.round(hi, 4).tolist()]


rev = {'seeds': SEEDS, 'interval_note': 'seed_ci95 = mean +/- t_{0.975,n-1} sd/sqrt(n) over seeds (n=3); boot_ci95 = within-seed episode-cluster bootstrap (500 resamples), bounds averaged over seeds'}

# item 1
r1 = {}; rows = []
for k in R[0]['item1_probes_by_regime']:
    if k in ('bootstrap95', 'n_test_rows'): continue
    v = S(['item1_probes_by_regime', k]); r1[k] = v
    for i, var in enumerate(VARS): rows.append(dict(key=k, variable=var, mean=v['mean'][i], sd=v['sd'][i], seed_ci_lo=v['seed_ci95'][0][i], seed_ci_hi=v['seed_ci95'][1][i]))
r1['boot_ci95'] = {k: Sboot(['item1_probes_by_regime', 'bootstrap95', k, 0], ['item1_probes_by_regime', 'bootstrap95', k, 1]) for k in R[0]['item1_probes_by_regime']['bootstrap95']}
r1['n_test_rows'] = R[0]['item1_probes_by_regime']['n_test_rows']
rev['item1_probes_by_regime'] = r1
with open(f'{OUT}/rev1_probes_by_regime.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# item 2
r2 = {}
for k, v in R[0]['item2_oracle'].items():
    if k.endswith('by_t'): r2[k] = {t: S(['item2_oracle', k, t]) for t in v}
    else: r2[k] = S(['item2_oracle', k])
rev['item2_oracle'] = r2
with open(f'{OUT}/rev1_oracle.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['quantity', 'mean', 'sd', 'seed_ci95'])
    for k, v in r2.items():
        if 'by_t' in k:
            for t, vv in v.items(): w.writerow([f'{k}/t={t}', vv['mean'], vv['sd'], vv['seed_ci95']])
        else: w.writerow([k, v['mean'], v['sd'], v['seed_ci95']])

# item 3
r3 = {}; rows = []
for var in R[0]['item3_edits']:
    for kk in R[0]['item3_edits'][var]:
        for met in ['agreement', 'slope']:
            v = S(['item3_edits', var, kk, met]); bci = Sboot(['item3_edits', var, kk, f'{met}_ci95', 0], ['item3_edits', var, kk, f'{met}_ci95', 1])
            r3[f'{var}/{kk}/{met}'] = dict(**v, boot_ci95=bci)
            rows.append(dict(variable=var, direction_horizon=kk, metric=met, mean=v['mean'], sd=v['sd'], seed_ci95=v['seed_ci95'], boot_ci95=bci))
rev['item3_edits'] = r3
with open(f'{OUT}/rev1_edits.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# item 4
r4 = {}; rows = []
for key in R[0]['item4_das_corrected']:
    d = {}
    for n in ['iia_inf_das', 'iia_inf_null', 'iia_inf_rand', 'acc_inf_factual', 'delta_iia_corrected', 'iia_all_das', 'iia_all_null', 'iia_all_rand']:
        v = S(['item4_das_corrected', key, n, 'value']); bci = Sboot(['item4_das_corrected', key, n, 'ci95_lo'], ['item4_das_corrected', key, n, 'ci95_hi'])
        d[n] = dict(**v, boot_ci95=bci)
        for k in range(len(v['mean'])):
            rows.append(dict(setting=key, quantity=n, k=k, mean=v['mean'][k], sd=v['sd'][k], seed_ci_lo=v['seed_ci95'][0][k], seed_ci_hi=v['seed_ci95'][1][k], boot_ci_lo=bci[0][k], boot_ci_hi=bci[1][k]))
    d['informative_frac'] = S(['item4_das_corrected', key, 'informative_frac'])
    d['n_informative_seed0'] = R[0]['item4_das_corrected'][key]['n_informative']
    for k in range(len(d['informative_frac']['mean'])):
        rows.append(dict(setting=key, quantity='informative_frac', k=k, mean=d['informative_frac']['mean'][k], sd=d['informative_frac']['sd'][k], seed_ci_lo='', seed_ci_hi='', boot_ci_lo='', boot_ci_hi=''))
    r4[key] = d
rev['item4_das_corrected'] = r4
with open(f'{OUT}/rev1_das_corrected.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fig, axes = plt.subplots(2, 2, figsize=(5.4, 3.2), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
for c, (var, lab) in enumerate([('vel', 'velocity ($k_{sub}=2$)'), ('mu', r'friction $\mu$ ($k_{sub}=1$)')]):
    ax = axes[0, c]; d = r4[f'{var}/test']; k = np.arange(len(d['delta_iia_corrected']['mean']))
    ok = np.array(d['informative_frac']['mean']) >= 0.02          # hide steps with <2% informative pairs (estimates undefined/noisy)
    for n, col, ls, l in [('iia_inf_das', '0.0', '-', 'DAS'), ('iia_inf_null', '0.45', '--', 'null (no swap)'), ('iia_inf_rand', '0.65', ':', 'random rotation'),
                          ('acc_inf_factual', '0.3', '-.', 'factual accuracy')]:
        m = np.where(ok, d[n]['mean'], np.nan); s = np.where(ok, d[n]['sd'], np.nan)
        ax.plot(k, m, color=col, ls=ls, label=l); ax.fill_between(k, m - s, m + s, color=col, alpha=0.15, lw=0)
    m = np.where(ok, d['delta_iia_corrected']['mean'], np.nan); lo, hi = [np.where(ok, x, np.nan) for x in d['delta_iia_corrected']['boot_ci95']]
    ax.errorbar(k, m, yerr=[m - lo, hi - m], color='0.0', marker='o', ms=2.5, ls='none', lw=0.7, capsize=1.5, label=r'$\Delta$IIA (corrected), 95% CI')
    ax.axhline(0, color='0.6', lw=0.5); ax.text(0.97, 0.95, lab, transform=ax.transAxes, ha='right', va='top', fontsize=8)
    axes[1, c].bar(k, d['informative_frac']['mean'], color='0.6', width=0.7); axes[1, c].set_ylim(0, 1); axes[1, c].set_xlabel('rollout step $k$')
axes[0, 0].set_ylabel('IIA on informative pairs'); axes[1, 0].set_ylabel('informative\nfraction', fontsize=8)
axes[0, 1].legend(fontsize=6, loc='center right')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_rev1_das_informative.pdf'); plt.close(fig)

# item 5
r5 = {k: S(['item5_lipschitz_bound', k]) for k in ['L_measured_max_opnorm_trainrange', 'L_measured_heldout_range', 'L_empirical_max_ratio_random_dirs', 'true_exponent_exact_avg_per_s', 'n_nocol', 'n_contact']}
rows = []
for Ln in ['L_1p1', 'L_measured']:
    for q in R[0]['item5_lipschitz_bound'][Ln]:
        v = S(['item5_lipschitz_bound', Ln, q]); r5[f'{Ln}/{q}'] = v
        if isinstance(v['mean'], list):
            for k, (mm, ss) in enumerate(zip(v['mean'], v['sd'])): rows.append(dict(L=Ln, quantity=q, k=k, mean=mm, sd=ss))
        else: rows.append(dict(L=Ln, quantity=q, k='', mean=v['mean'], sd=v['sd']))
rev['item5_lipschitz_bound'] = r5
with open(f'{OUT}/rev1_bound.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fig, ax = plt.subplots(figsize=(3.5, 2.4))
k = np.arange(len(r5['L_measured/e_k_nocol']['mean']))
m = np.array(r5['L_measured/e_k_nocol']['mean']); s = np.array(r5['L_measured/e_k_nocol']['sd'])
ax.plot(k, m, color='0.0', marker='o', ms=2, label=r'$e_k$ (no contact)'); ax.fill_between(k, m - s, m + s, color='0.0', alpha=0.15, lw=0)
ax.plot(k, r5['L_measured/bound_mean_form']['mean'], color='0.35', ls='--', label=r'mean-form bound, $L=1.030$')
ax.plot(k, r5['L_1p1/bound_mean_form']['mean'], color='0.65', ls='--', label=r'mean-form bound, $L=1.1$')
ax.plot(k, r5['L_measured/trajwise_bound_mean_nocol']['mean'], color='0.35', ls='-.', label=r'trajectory-wise bound, $L=1.030$ (mean)')
ax.plot(k, r5['L_measured/e_k_contact']['mean'], color='0.5', ls=':', label=r'$e_k$ (windows with contact)')
ax.set_yscale('log'); ax.set_xlabel('rollout step $k$'); ax.set_ylabel('state error (state units)'); ax.legend(fontsize=5.8, loc='upper left')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_rev1_bound.pdf'); plt.close(fig)

# item 6
r6 = {k: S(['item6_lyapunov', k]) for k in ['latent_top4_per_step', 'latent_top4_per_s', 'probe_subspace_per_step', 'probe_subspace_per_s', 'true_per_step']}
for k in ['model_rate_per_step', 'model_rate_per_s', 'true_rate_per_step', 'model_sep', 'true_sep']:
    r6[f'direct_x_perturb/{k}'] = S(['item6_lyapunov', 'direct_x_perturb', k])
rev['item6_lyapunov'] = r6
with open(f'{OUT}/rev1_lyapunov.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['quantity', 'mean', 'sd', 'seed_ci95'])
    for k, v in r6.items(): w.writerow([k, v['mean'], v['sd'], v['seed_ci95']])

# item 7
rev['item7_contact'] = {k: S(['item7_contact', k]) for k in R[0]['item7_contact']}
with open(f'{OUT}/rev1_contact.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['quantity', 'mean', 'sd', 'seed_ci95'])
    for k, v in rev['item7_contact'].items(): w.writerow([k, v['mean'], v['sd'], v['seed_ci95']])

# item 9
r9 = {}; rows = []
for k in R[0]['item9_stealth_adv']:
    r9[k] = {q: S(['item9_stealth_adv', k, q]) for q in R[0]['item9_stealth_adv'][k]}
    rows.append(dict(setting=k, **{q: v['mean'] for q, v in r9[k].items()}))
rev['item9_stealth_adv'] = r9
keys = sorted({kk for r in rows for kk in r}, key=lambda x: (x != 'setting', x))
with open(f'{OUT}/rev1_stealth_adv.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

# item 3 scatter figure (k=1, seed 0)
fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.3))
for ax, var, lab in [(axes[0], 'u', 'velocity edit ($u$)'), (axes[1], 'mu', r'friction edit ($\mu$)')]:
    dt_, dp = R[0]['item3_scatter_k1'][var]; xs, ys = dt_.ravel(), dp.ravel()
    ax.scatter(xs, ys, s=2, color='0.3', alpha=0.4, lw=0)
    lim = np.abs(np.r_[xs, ys]).max() * 1.05; ax.plot([-lim, lim], [-lim, lim], color='0.6', lw=0.6, ls='--', label='ideal (slope 1)')
    sl = (xs * ys).sum() / (xs * xs).sum(); ax.plot([-lim, lim], [-sl * lim, sl * lim], color='0.0', lw=0.9, label=f'fit slope {sl:.2f}')
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal')
    ax.set_xlabel('true $\\Delta p_1$ (table units)'); ax.text(0.03, 0.97, lab, transform=ax.transAxes, va='top', fontsize=8); ax.legend(fontsize=6, loc='lower right')
axes[0].set_ylabel('model $\\Delta \\hat p_1$ (table units)')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_rev1_edit_scatter_k1.pdf'); plt.close(fig)

rev['timing_s_per_seed'] = [r['timing_s'] for r in R]
res = json.load(open(f'{OUT}/results.json'))
res['revision1'] = rev
json.dump(res, open(f'{OUT}/results.json', 'w'), indent=1)
print('ok', SEEDS)
