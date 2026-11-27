"""Aggregate Revision-2 analyses into results.json['revision2'], rev2_*.csv and fig_rev2_*.pdf."""
import pickle, json, csv, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'experiments/out'
SEEDS = sorted(int(f.split('seed')[-1].split('.')[0]) for f in glob.glob(f'{OUT}/rev2_seed*.pkl'))
R = [pickle.load(open(f'{OUT}/rev2_seed{s}.pkl', 'rb')) for s in SEEDS]
T975 = 4.303
VARS = ['x', 'y', 'u', 'w', 'mu']
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'axes.linewidth': 0.6, 'lines.linewidth': 1.2, 'legend.frameon': False})


def get(r, path):
    for k in path: r = r[k]
    return r


def S(path):
    a = np.array([get(r, path) for r in R], dtype=float)
    m, s = np.nanmean(a, 0), np.nanstd(a, 0, ddof=1); h = T975 * s / np.sqrt(len(a))
    rd = lambda x: np.round(x, 4).tolist()
    return {'mean': rd(m), 'sd': rd(s), 'seed_ci95': [rd(m - h), rd(m + h)]}


def B(path):  # mean of within-seed bootstrap bounds; path points to [lo, hi]
    lo = np.nanmean(np.array([get(r, path)[0] for r in R], float), 0); hi = np.nanmean(np.array([get(r, path)[1] for r in R], float), 0)
    return [np.round(lo, 4).tolist(), np.round(hi, 4).tolist()]


rev = {'seeds': SEEDS, 'interval_note': 'seed_ci95 = mean +/- 4.303 sd/sqrt(3) over seeds; boot_ci95 = within-seed episode-cluster bootstrap (500 resamples), bounds averaged over seeds'}

# ---- A2
a2 = {k: S(['A2_refit_imagined', k]) for k in ['transfer', 'refit', 'gap_transfer_minus_refit', 'filtered_same_time']}
for k in ['transfer_ci95', 'refit_ci95', 'gap_ci95']:
    a2[k.replace('_ci95', '_boot_ci95')] = {int(R[0]['A2_refit_imagined'][k][i][0]): B(['A2_refit_imagined', k, i, slice(1, 3)]) for i in range(len(R[0]['A2_refit_imagined'][k]))}
rev['A2_refit_imagined'] = a2
with open(f'{OUT}/rev2_refit_imagined.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['k', 'variable', 'transfer_mean', 'transfer_sd', 'refit_mean', 'refit_sd', 'gap_mean', 'gap_seed_ci_lo', 'gap_seed_ci_hi', 'filtered_mean'])
    for k in range(len(a2['transfer']['mean'])):
        for i, v in enumerate(VARS):
            w.writerow([k + 1, v, a2['transfer']['mean'][k][i], a2['transfer']['sd'][k][i], a2['refit']['mean'][k][i], a2['refit']['sd'][k][i],
                        a2['gap_transfer_minus_refit']['mean'][k][i], a2['gap_transfer_minus_refit']['seed_ci95'][0][k][i], a2['gap_transfer_minus_refit']['seed_ci95'][1][k][i], a2['filtered_same_time']['mean'][k][i]])
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.1), sharey=True)
kk = np.arange(1, len(a2['transfer']['mean']) + 1)
for ax, var in zip(axes, ['u', 'w', 'mu']):
    i = VARS.index(var)
    for key, col, ls, lab in [('filtered_same_time', '0.6', ':', 'encoded states (same time)'), ('refit', '0.0', '-', 'refit on imagined'), ('transfer', '0.4', '--', 'transfer (encoded probe)')]:
        m = np.array(a2[key]['mean'])[:, i]; s = np.array(a2[key]['sd'])[:, i]
        ax.plot(kk, m, color=col, ls=ls, label=lab); ax.fill_between(kk, m - s, m + s, color=col, alpha=0.18, lw=0)
    ax.set_xlabel('imagination step $k$'); ax.text(0.97, 0.05, {'u': '$u$', 'w': '$w$', 'mu': r'$\mu$'}[var], transform=ax.transAxes, ha='right', va='bottom')
    ax.set_ylim(-1, 1.02)
axes[0].set_ylabel(r'probe $R^2$ (clipped at $-1$)')
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=6.5, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{OUT}/fig_rev2_transfer_vs_refit.pdf'); plt.close(fig)

# ---- A4
a4 = {}; rows = []
for reg in ['visible_pair', 'occluded']:
    d = {'r2': {f: S(['A4_min_margins', reg, 'r2', f]) for f in R[0]['A4_min_margins'][reg]['r2']},
         'margin_min': S(['A4_min_margins', reg, 'margin_min']), 'margin_min_boot_ci95': B(['A4_min_margins', reg, 'margin_min_ci95']),
         'margins_each': {c: S(['A4_min_margins', reg, 'margins_each', c]) for c in R[0]['A4_min_margins'][reg]['margins_each']},
         'binding_contrast_per_seed': [r['A4_min_margins'][reg]['binding_contrast'] for r in R],
         'oracle_normalised_r2': S(['A4_min_margins', reg, 'oracle_normalised_r2']), 'oracle_normalised_r2_boot_ci95': B(['A4_min_margins', reg, 'oracle_norm_r2_ci95']),
         'oracle_normalised_margin': S(['A4_min_margins', reg, 'oracle_normalised_margin']), 'oracle_normalised_margin_boot_ci95': B(['A4_min_margins', reg, 'oracle_norm_margin_ci95'])}
    # binding contrast on seed-mean margins
    me = np.array([d['margins_each'][c]['mean'] for c in d['margins_each']]); names = list(d['margins_each'])
    d['binding_contrast_on_mean'] = [names[i] for i in me.argmin(0)]
    a4[reg] = d
    for i, v in enumerate(VARS):
        rows.append(dict(regime=reg, variable=v, trained_r2=d['r2']['trained_h']['mean'][i], oracle_r2=d['r2']['oracle']['mean'][i],
                         margin_min=d['margin_min']['mean'][i], margin_min_seed_ci=f"[{d['margin_min']['seed_ci95'][0][i]}, {d['margin_min']['seed_ci95'][1][i]}]",
                         margin_min_boot_ci=f"[{d['margin_min_boot_ci95'][0][i]}, {d['margin_min_boot_ci95'][1][i]}]",
                         binding_contrast=d['binding_contrast_on_mean'][i], oracle_norm_r2=d['oracle_normalised_r2']['mean'][i], oracle_norm_margin=d['oracle_normalised_margin']['mean'][i],
                         **{f'margin_vs_{c}': d['margins_each'][c]['mean'][i] for c in names}))
rev['A4_min_margins'] = a4
with open(f'{OUT}/rev2_min_margins.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ---- A6
a6 = {'edits': {}, 'das': {}}
for var in VARS:
    p = ['A6_friction', f'edit/{var}']
    e = {'informative_frac_by_k': S(p + ['informative_frac_by_k']), 'agreement_inf_by_k': S(p + ['agreement_inf_by_k']), 'slope_inf_by_k': S(p + ['slope_inf_by_k']),
         'first_k_with_50pct_informative_per_seed': [get(r, p + ['first_k_with_50pct_informative']) for r in R],
         'support': {k: S(p + ['support', k]) for k in R[0]['A6_friction'][f'edit/{var}']['support']},
         'support_random_same_norm': {k: S(p + ['support_random_same_norm', k]) for k in R[0]['A6_friction'][f'edit/{var}']['support']}}
    if all('at_first_k' in get(r, p) for r in R):
        e['at_first_k'] = {k: S(p + ['at_first_k', k]) for k in ['k', 'n_inf', 'agreement', 'slope']}
        e['at_first_k']['agreement_boot_ci95'] = B(p + ['at_first_k', 'agreement_ci95']); e['at_first_k']['slope_boot_ci95'] = B(p + ['at_first_k', 'slope_ci95'])
    a6['edits'][var] = e
a6['support_real_heldout'] = {k: S(['A6_friction', 'support_real_heldout', k]) for k in R[0]['A6_friction']['support_real_heldout']}
for var in ['vel', 'mu']:
    p = ['A6_friction', 'das', var]
    a6['das'][var] = {k: S(p + [k]) for k in ['summary_delta_iia', 'delta_iia_corr', 'power_bound_acc_minus_null', 'normalised_gain', 'iia_inf_das', 'iia_inf_null', 'acc_inf_factual', 'informative_frac', 'maxstat_obs', 'maxstat_perm_p']}
    a6['das'][var]['summary_boot_ci95'] = B(p + ['summary_ci95'])
    a6['das'][var]['delta_iia_corr_boot_ci95'] = B(p + ['delta_iia_corr_ci95']); a6['das'][var]['power_bound_boot_ci95'] = B(p + ['power_bound_ci95'])
    a6['das'][var]['declared_horizons_per_seed'] = [get(r, p + ['declared_horizons']) for r in R]
    a6['das'][var]['maxstat_perm_p_per_seed'] = [get(r, p + ['maxstat_perm_p']) for r in R]
rev['A6_friction'] = a6
with open(f'{OUT}/rev2_friction.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['quantity', 'mean', 'sd', 'seed_ci95', 'boot_ci95'])
    for var in VARS:
        e = a6['edits'][var]
        if 'at_first_k' in e:
            for q in ['k', 'n_inf', 'agreement', 'slope']: w.writerow([f'edit/{var}/at_first_k/{q}', e['at_first_k'][q]['mean'], e['at_first_k'][q]['sd'], e['at_first_k'][q]['seed_ci95'], e['at_first_k'].get(f'{q}_boot_ci95', '')])
        w.writerow([f'edit/{var}/informative_frac_by_k', e['informative_frac_by_k']['mean'], e['informative_frac_by_k']['sd'], '', ''])
        for q in ['frac_outside_maha_p99', 'frac_outside_knn_p99']:
            w.writerow([f'edit/{var}/support/{q}', e['support'][q]['mean'], e['support'][q]['sd'], e['support'][q]['seed_ci95'], ''])
            w.writerow([f'edit/{var}/support_random/{q}', e['support_random_same_norm'][q]['mean'], e['support_random_same_norm'][q]['sd'], '', ''])
    for var in ['vel', 'mu']:
        d = a6['das'][var]
        w.writerow([f'das/{var}/summary_delta_iia', d['summary_delta_iia']['mean'], d['summary_delta_iia']['sd'], d['summary_delta_iia']['seed_ci95'], d['summary_boot_ci95']])
        w.writerow([f'das/{var}/maxstat_perm_p_per_seed', d['maxstat_perm_p_per_seed'], '', '', ''])
        for q in ['delta_iia_corr', 'power_bound_acc_minus_null', 'normalised_gain', 'iia_inf_null', 'acc_inf_factual', 'informative_frac']:
            w.writerow([f'das/{var}/{q}', d[q]['mean'], d[q]['sd'], d[q]['seed_ci95'], d.get('delta_iia_corr_boot_ci95' if q == 'delta_iia_corr' else ('power_bound_boot_ci95' if q == 'power_bound_acc_minus_null' else 'x'), '')])

# ---- A10 twin
tw = {'twin_refit_readout_one_step_rmse': S(['A10_twin_refit_das', 'twin_refit_readout_one_step_rmse'])}
for var in ['vel', 'mu']:
    tw[var] = {k: S(['A10_twin_refit_das', var, k]) for k in ['iia_inf_das_k0to3', 'iia_inf_null_k0to3', 'acc_inf_factual_k0to3']}
    tw[var]['das_boot_ci95'] = B(['A10_twin_refit_das', var, 'das_ci95'])
rev['A10_twin_refit_das'] = tw

# ---- A7
a7 = {}
for nm in ['plain_x_probe', 'joint_xyuw', 'joint_xyuwmu']:
    p = ['A7_controlled_perturbation', nm]
    a7[nm] = {k: S(p + [k]) for k in ['edit_norm', 'model_sep_nocol', 'true_sep_nocol', 'ratio_sep_model_over_true']}
    a7[nm]['readout_change_k0'] = {v: S(p + ['readout_change_k0', v]) for v in VARS}
    a7[nm]['ratio_boot_ci95'] = B(p + ['ratio_ci95'])
    a7[nm]['support'] = {k: S(p + ['support', k]) for k in R[0]['A7_controlled_perturbation'][nm]['support']}
a7['N1_readout_projected_rate_per_step_by_k'] = S(['A7_controlled_perturbation', 'N1_readout_projected_rate_per_step_by_k'])
a7['N1_true_rate_per_step_by_k'] = S(['A7_controlled_perturbation', 'N1_true_rate_per_step_by_k'])
a7['n_nocol'] = [r['A7_controlled_perturbation']['n_nocol'] for r in R]
rev['A7_controlled_perturbation'] = a7
with open(f'{OUT}/rev2_controlled_perturbation.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['edit', 'k', 'model_sep_mean', 'true_sep_mean', 'ratio_mean', 'ratio_sd', 'ratio_seed_ci_lo', 'ratio_seed_ci_hi', 'ratio_boot_ci_lo', 'ratio_boot_ci_hi'])
    for nm in ['plain_x_probe', 'joint_xyuw', 'joint_xyuwmu']:
        d = a7[nm]
        for k in range(len(d['ratio_sep_model_over_true']['mean'])):
            w.writerow([nm, k + 1, d['model_sep_nocol']['mean'][k], d['true_sep_nocol']['mean'][k], d['ratio_sep_model_over_true']['mean'][k], d['ratio_sep_model_over_true']['sd'][k],
                        d['ratio_sep_model_over_true']['seed_ci95'][0][k], d['ratio_sep_model_over_true']['seed_ci95'][1][k], d['ratio_boot_ci95'][0][k], d['ratio_boot_ci95'][1][k]])
fig, ax = plt.subplots(figsize=(3.4, 2.3))
for nm, col, ls, lab in [('plain_x_probe', '0.55', '--', 'x-probe edit (Eq. 13)'), ('joint_xyuw', '0.0', '-', 'joint edit, $u,w,y$ readouts fixed'), ('joint_xyuwmu', '0.3', ':', r'joint edit, $u,w,y,\mu$ fixed')]:
    m = np.array(a7[nm]['ratio_sep_model_over_true']['mean']); s = np.array(a7[nm]['ratio_sep_model_over_true']['sd']); k = np.arange(1, len(m) + 1)
    ax.plot(k, m, color=col, ls=ls, label=lab); ax.fill_between(k, m - s, m + s, color=col, alpha=0.18, lw=0)
ax.axhline(1, color='0.7', lw=0.6); ax.set_xlabel('imagination step $k$'); ax.set_ylabel('model sep. / true sep.'); ax.legend(fontsize=6.3, loc='lower right')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_rev2_controlled_perturbation.pdf'); plt.close(fig)

# ---- A10 contact
cc = {}
for lab in R[0]['A10_contact_edit']:
    cc[lab] = {}
    for ax in ['x', 'y']:
        p = ['A10_contact_edit', lab, ax]
        cc[lab][ax] = {k: S(p + [k]) for k in ['n', 'refl_frac_base', 'refl_frac_edit', 'refl_frac_random', 'edit_norm_mean']}
        cc[lab][ax]['edit_minus_base_boot_ci95'] = B(p + ['edit_minus_base_ci95']); cc[lab][ax]['random_minus_base_boot_ci95'] = B(p + ['random_minus_base_ci95'])
        cc[lab][ax]['support_edit'] = {k: S(p + ['support_edit', k]) for k in R[0]['A10_contact_edit'][lab][ax]['support_edit']}
rev['A10_contact_edit'] = cc
with open(f'{OUT}/rev2_contact_edit.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['test', 'axis', 'n', 'refl_base', 'refl_edit', 'refl_random', 'edit_minus_base_boot_ci95', 'random_minus_base_boot_ci95', 'frac_edit_outside_knn_p99'])
    for lab, d in cc.items():
        for ax, v in d.items():
            w.writerow([lab, ax, v['n']['mean'], v['refl_frac_base']['mean'], v['refl_frac_edit']['mean'], v['refl_frac_random']['mean'], v['edit_minus_base_boot_ci95'], v['random_minus_base_boot_ci95'], v['support_edit']['frac_outside_knn_p99']['mean']])

rev['timing_s_per_seed'] = [r['timing_s'] for r in R]
res = json.load(open(f'{OUT}/results.json')); res['revision2'] = rev
json.dump(res, open(f'{OUT}/results.json', 'w'), indent=1)
print('ok', SEEDS)
