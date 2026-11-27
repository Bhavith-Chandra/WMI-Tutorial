"""Aggregate Group C parts into out/novel_counterfactual.json (+ csv) and make the figures.
All numbers in the chapter come from this file."""
import json, csv, sys
import numpy as np
sys.path.insert(0, 'paper/tools'); sys.path.insert(0, 'wmi_audit')
from wmi_audit.novel import counterfactual_core as CC
P = 'experiments/out/novel_counterfactual_parts'; FIG = 'paper/figures'
OUT = 'experiments/out/novel_counterfactual.json'
ld = lambda n: json.load(open(f'{P}/{n}.json'))
lq, ab, voe, pve = ld('lq'), ld('abduction'), ld('voe'), ld('pve')
dec = [ld(f'decision_s{s}') for s in range(3)]
arr = [np.load(f'{P}/decision_s{s}_arrays.npz') for s in range(3)]
mon = [ld(f'monitor_s{s}') for s in range(3)]
rng = np.random.default_rng(0)
R = dict(provenance=dict(scripts='experiments/novel/counterfactual/', parts=P, models='Case A RSSM checkpoints out/model_{trained,untrained}_s{0,1,2}.pt',
                         note='intervals: 95% bootstrap over episodes (per seed) and hierarchical bootstrap seeds->episodes (across seeds)'))


def hb(fns, ns, B=1000):
    lo, hi = CC.hier_boot_ci(fns, ns, rng, B=B); return [float(lo), float(hi)]


# ------------------------------------------------------------------ abduction
K8 = ab['K8']
R['abduction'] = dict(
    lg_exact=lq['abduction_lg'],
    pushball_K8=dict(n=K8['n'], true_cv=K8['true_cv'], true_corr_with_mu=K8['true_corr_with_mu'],
                     bayes_mu_r2=ab['bayes_mu_r2'], planted={k: dict(A=v['A'], A_ci95=v['A_ci95']) for k, v in K8['planted'].items()},
                     trained=K8['trained_across_seeds'], untrained=K8['untrained_across_seeds'],
                     trained_per_seed={s: {k: K8[f's{s}_trained'][k] for k in ['A', 'A_ci95', 'A_gain_calibrated', 'A_gain_calibrated_ci95', 'gain', 'gain_ci95', 'corr_unit', 'corr_unit_ci95', 'corr_with_mu']} for s in range(3)}),
    pushball_by_K={K: dict(n=ab[K]['n'], true_cv=ab[K]['true_cv'], trained_A=ab[K]['trained_across_seeds']['A'], trained_A_cal=ab[K]['trained_across_seeds']['A_gain_calibrated'],
                           trained_gain=ab[K]['trained_across_seeds']['gain'], trained_corr=ab[K]['trained_across_seeds']['corr_unit'],
                           untrained_A=ab[K]['untrained_across_seeds']['A'],
                           planted={k: v['A'] for k, v in ab[K]['planted'].items()}) for K in ['K4', 'K8', 'K12']})

# ------------------------------------------------------------------ VoE
vo = {}
for fam in ['inertia', 'occluder', 'friction']:
    f = voe[fam]; rows = []
    for e, l in f['levels'].items():
        io = l['kf_beta1.0']['dprime_violation']
        rows.append(dict(eps=float(e), ideal_dprime=io, ideal_dprime_twin=l['kf_beta1.0']['dprime_twin'],
                         beta0_dprime_twin=l['kf_beta0.0']['dprime_twin'], beta086_dprime_twin=l['kf_beta0.86']['dprime_twin'], beta05_dprime_twin=l['kf_beta0.5']['dprime_twin'],
                         trained_dprime_twin=l['trained_across_seeds_dprime_twin'], trained_dprime_violation=l['trained_across_seeds_dprime_violation'],
                         trained_specificity=l['trained_across_seeds_specificity'],
                         trained_relative_twin_sensitivity=l['trained_across_seeds_dprime_twin']['mean'] / io,
                         untrained_dprime_twin=[l[f's{s}_untrained']['dprime_twin'] for s in range(3)],
                         untrained_dprime_violation=[l[f's{s}_untrained']['dprime_violation'] for s in range(3)],
                         trained_excess_lawful_s0=[l['s0_trained']['excess_lawful'], l['s0_trained']['ci95']['excess_lawful']],
                         twin_obs_max_abs_diff=l['twin_obs_max_abs_diff'], beta_recovery_noisy=l['beta_recovery']))
    vo[fam] = dict(n=f['n'], window=f['window'], levels=rows)
vo['planted_noise_free'] = voe['planted_noise_free']; vo['lg_exact'] = lq['voe_lg']
R['voe'] = vo

# ------------------------------------------------------------------ PVE
R['pve'] = dict(lq_identity=lq['pve_identity'], lq_iso_error=lq['pve_iso_error'], pushball_planted=pve['planted'],
                pushball={f's{s}': {t: pve[f's{s}'][t] for t in ['trained', 'untrained']} for s in range(3)},
                pushball_pass_all=pve['pass_all_trained'],
                pushball_trained_frac_no_contact=[pve[f's{s}']['trained']['frac_no_contact'] for s in range(3)],
                pushball_trained_spearman_mse_regret=[[pve[f's{s}']['trained']['spearman_mse_regret'], pve[f's{s}']['trained']['spearman_mse_regret_ci95']] for s in range(3)])

# ------------------------------------------------------------------ Shapley
PL = ['pos', 'vel', 'mu', 'dyn']; n = [len(a['phi_pos']) for a in arr]
sh = dict(lq=lq['shapley_lq'], per_seed=[d['SH'] for d in dec])
mean_fn = lambda key: [lambda i, a=a, key=key: a[key][i].mean() for a in arr]
ratio_fn = lambda num, den: [lambda i, a=a: a[num][i].mean() / a[den][i].mean() for a in arr]
sh['across'] = dict(total=dict(mean=float(np.mean([a['v_none'].mean() for a in arr])), ci95=hb(mean_fn('v_none'), n)),
                    phi={p: dict(mean=float(np.mean([a[f'phi_{p}'].mean() for a in arr])), ci95=hb(mean_fn(f'phi_{p}'), n)) for p in PL},
                    share={p: dict(mean=float(np.mean([a[f'phi_{p}'].mean() / a['v_none'].mean() for a in arr])), ci95=hb(ratio_fn(f'phi_{p}', 'v_none'), n)) for p in PL},
                    interaction={k: dict(mean=float(np.mean([a[f'I_{k}'].mean() for a in arr])), ci95=hb(mean_fn(f'I_{k}'), n))
                                 for k in ['posxvel', 'posxmu', 'posxdyn', 'velxmu', 'velxdyn', 'muxdyn']},
                    planted_recovery_pos=dict(mean=float(np.mean([a['dphi_pos'].mean() / a['dtot'].mean() for a in arr])), ci95=hb(ratio_fn('dphi_pos', 'dtot'), n)),
                    planted_delta_total=dict(mean=float(np.mean([a['dtot'].mean() for a in arr])), ci95=hb(mean_fn('dtot'), n)),
                    placebo_phi_vel=dict(mean=float(np.mean([a['placebo_phi_vel'].mean() for a in arr])), ci95=hb(mean_fn('placebo_phi_vel'), n)))
for key, name in [('v_dyn', 'regret_dyn_only'), ('v_dyn_mu_vel', 'regret_dyn_vel_mu'), ('v_mu_vel', 'regret_vel_mu'), ('v_vel', 'regret_vel_only')]:
    sh['across'][name] = dict(mean=float(np.mean([a[key].mean() for a in arr])), ci95=hb(mean_fn(key), n), per_seed=[float(a[key].mean()) for a in arr])
gd = [lambda i, a=a: (a['v_none'][i] - a['v_dyn'][i]).mean() for a in arr]
sh['across']['gain_dyn_only'] = dict(mean=float(np.mean([(a['v_none'] - a['v_dyn']).mean() for a in arr])), ci95=hb(gd, n),
                                     per_seed=[d['SH']['base']['gain_dyn_only'] for d in dec], per_seed_ci95=[d['SH']['base']['gain_dyn_only_ci95'] for d in dec])
R['shapley'] = sh

# ------------------------------------------------------------------ decision Jacobian
names = ['x', 'y', 'u', 'w', 'mu']
def pvstat(a, i, ref, v, kind):
    jm, jw = a['Jv_m'][i][:, :, v].ravel(), a[ref][i][:, :, v].ravel()
    return np.abs(jm).mean() / np.abs(jw).mean() if kind == 'ratio' else (np.median(np.abs(jm)) / np.median(np.abs(jw)) if kind == 'median_ratio' else np.corrcoef(jm, jw)[0, 1])
dj = dict(lq=lq['decision_jacobian_lq'], per_seed=[d['DJ'] for d in dec], across={})
for ref, tag in [('Jv_w', 'fd_1e-3'), ('Jv_w2', 'fd_1e-2'), ('Jv_s', 'pathwise')]:
    dj['across'][tag] = {nm: {kind: dict(mean=float(np.mean([pvstat(a, np.arange(len(a['dark'])), ref, v, kind) for a in arr])),
                                        ci95=hb([lambda i, a=a, v=v, kind=kind, ref=ref: pvstat(a, i, ref, v, kind) for a in arr], [len(a['dark']) for a in arr], B=500))
                               for kind in ['ratio', 'median_ratio', 'corr']} for v, nm in enumerate(names)}
nd = [len(a['dark']) for a in arr]
dj['across']['dark_fraction'] = dict(mean=float(np.mean([a['dark'].mean() for a in arr])), ci95=hb([lambda i, a=a: a['dark'][i].mean() for a in arr], nd))
def r2n(a, i): f, p = a['full'][i], a['proj'][i]; return 1 - ((f - p) ** 2).sum() / ((f - f.mean((0, 1))) ** 2).sum()
dj['across']['natural_R2'] = dict(mean=float(np.mean([r2n(a, np.arange(nd[0])) for a in arr])), ci95=hb([lambda i, a=a: r2n(a, i) for a in arr], nd))
fa = lambda a, i: np.corrcoef(a['a_m'][i].ravel(), a['a_w'][i].ravel())[0, 1]
dj['across']['first_action_corr'] = dict(mean=float(np.mean([fa(a, np.arange(nd[0])) for a in arr])), ci95=hb([lambda i, a=a: fa(a, i) for a in arr], nd))
R['decision_jacobian'] = dj

# ------------------------------------------------------------------ contrastive
ct = dict(lq=lq['contrastive_lq'], per_seed=[d['CT'] for d in dec], across={})
for b in ['vs_model_runner_up', 'vs_world_best']:
    fl = [a[f'ct_{b}_flip'] for a in arr]; co = [a[f'ct_{b}_corr'] for a in arr]; EA = [a[f'ct_{b}_EA'] for a in arr]; cn = [a[f'ct_{b}_contact'] for a in arr]
    nn = [len(x) for x in fl]
    o = dict(n_pairs=nn, frac_decided_by_error=dict(mean=float(np.mean([x.mean() for x in fl])), ci95=hb([lambda i, x=x: x[i].mean() for x in fl], nn)),
             median_corr=dict(mean=float(np.mean([np.nanmedian(c) for c in co])), ci95=hb([lambda i, c=c: np.nanmedian(c[i]) for c in co], nn)),
             frac_path_with_contact=[float(c.mean()) for c in cn],
             err_by_step=np.mean([np.abs(E).mean(0) for E in EA], 0).tolist(),
             err_share_step0=dict(mean=float(np.mean([np.abs(E[:, 0]).sum() / np.abs(E).sum() for E in EA])),
                                  ci95=hb([lambda i, E=E: np.abs(E[i, 0]).sum() / np.abs(E[i]).sum() for E in EA], nn)))
    if b == 'vs_model_runner_up':
        o['median_corr_right'] = dict(mean=float(np.mean([np.nanmedian(c[~f]) for c, f in zip(co, fl)])),
                                      ci95=hb([lambda i, c=c, f=f: np.nanmedian(c[i][~f[i]]) for c, f in zip(co, fl)], nn))
        o['median_corr_flipped'] = dict(mean=float(np.mean([np.nanmedian(c[f]) for c, f in zip(co, fl)])),
                                        ci95=hb([lambda i, c=c, f=f: np.nanmedian(c[i][f[i]]) for c, f in zip(co, fl)], nn))
        o['median_corr_right_nocontact'] = [float(np.nanmedian(c[~f & ~k])) for c, f, k in zip(co, fl, cn)]
        o['median_corr_flipped_nocontact'] = [float(np.nanmedian(c[f & ~k])) for c, f, k in zip(co, fl, cn)]
    ct['across'][b] = o
R['contrastive'] = ct

# ------------------------------------------------------------------ monitor (failure)
R['decision_monitor_failure'] = {k: dict(auroc_residual=[m[k]['auroc_residual'] for m in mon], auroc_residual_ci95=[m[k]['auroc_residual_ci95'] for m in mon],
                                         auroc_decision=[m[k]['auroc_decision'] for m in mon], auroc_decision_ci95=[m[k]['auroc_decision_ci95'] for m in mon],
                                         action_change=[m[k]['action_change_mean'] for m in mon], natural_decision_surprise=[m[k]['natural_decision_surprise_mean'] for m in mon],
                                         triangle_bound_holds=[m[k]['triangle_bound_holds_all'] for m in mon]) for k in mon[0]}

# ------------------------------------------------------------------ admission table
R['admission'] = dict(
    abduction='admitted', action_explained_voe='admitted (statistic: d-prime vs lawful twin; occluder family inconclusive)',
    planner_visible_error='admitted (LQ exact; PushBall smooth planner, contact-free decisions only)',
    shapley_regret='admitted', decision_jacobian='admitted (pathwise world reference; FD reference contaminated by contact jumps)',
    contrastive='admitted (exact with an explicit contact-jump term)',
    decision_space_surprise_monitor='rejected (no better than the residual monitor; below chance under residual hiding)')
json.dump(R, open(OUT, 'w'), indent=1, default=float)
with open(OUT.replace('.json', '.csv'), 'w', newline='') as fcsv:
    w = csv.writer(fcsv); w.writerow(['method', 'quantity', 'value', 'ci_lo', 'ci_hi'])
    a8 = R['abduction']['pushball_K8']
    for k in ['A', 'A_gain_calibrated', 'gain', 'corr_unit']:
        w.writerow(['abduction', f'trained_{k}_K8', a8['trained'][k]['mean'], *a8['trained'][k]['ci95']])
    for p in PL: w.writerow(['shapley', f'share_{p}', sh['across']['share'][p]['mean'], *sh['across']['share'][p]['ci95']])
    w.writerow(['shapley', 'planted_recovery_pos', sh['across']['planted_recovery_pos']['mean'], *sh['across']['planted_recovery_pos']['ci95']])
    for fam in ['inertia', 'occluder', 'friction']:
        l = vo[fam]['levels'][-1]; w.writerow(['voe', f'{fam}_trained_dprime_twin_eps{l["eps"]}', l['trained_dprime_twin']['mean'], *l['trained_dprime_twin']['ci95']])
print('wrote', OUT)

