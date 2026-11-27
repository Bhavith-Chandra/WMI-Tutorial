"""Aggregate techniques T1-T6 into results.json['techniques'], out/tech_*.csv, out/fig_tech_*.pdf."""
import pickle, json, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'experiments/out'
P = pickle.load(open(f'{OUT}/tech.pkl', 'rb')); R = P['res']; T1s = dict(P['T1'])
SB = json.load(open(f'{OUT}/tech_springball_exact.json'))
SEEDS = [0, 1, 2]; VARS = ['x', 'y', 'u', 'w', 'mu']; VL = ['$x$', '$y$', '$u$', '$w$', r'$\mu$']; T975 = 4.303
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'axes.linewidth': 0.6, 'lines.linewidth': 1.2, 'legend.frameon': False})


def S(vals):
    a = np.array(vals, float); m = np.nanmean(a, 0); s = np.nanstd(a, 0, ddof=1); h = T975 * s / np.sqrt(len(a)); rd = lambda x: np.round(x, 4).tolist()
    return {'mean': rd(m), 'sd': rd(s), 'seed_ci95': [rd(m - h), rd(m + h)]}


tech = {'seeds': SEEDS, 'interval_note': 'seed_ci95 = mean +/- 4.303 sd/sqrt(3) over the 3 RSSM seeds'}

# ---------- T1
t1 = {}; rows = []
for sp in ['test', 'heldout']:
    d = {}
    for q in ['mu_true_mean', 'mu_hat_model_mean', 'corr_mu_hat_vs_true', 'slope_mu_hat_on_true', 'mae_mu']:
        d[f'with_actions/{q}'] = S([R[s]['T1'][sp][q] for s in SEEDS])
    for q in ['mu_hat_mean', 'corr_vs_true', 'slope_on_true', 'mae', 'estimator_check_on_true_traj_mae']:
        d[f'null_actions/{q}'] = S([R[s]['T1'][sp]['null_action_fit'][q] for s in SEEDS])
    d['estimator_check_on_true_traj_with_actions'] = R[0]['T1'][sp]['estimator_check_on_true_traj']
    d['restitution_model_with_actions_median'] = S([R[s]['T1'][sp]['restitution_model']['median'] for s in SEEDS])
    d['restitution_model_with_actions_iqr_seed0'] = R[0]['T1'][sp]['restitution_model']['iqr']
    d['restitution_model_null_actions_median'] = S([R[s]['T1'][sp]['null_action_fit']['restitution_median'] for s in SEEDS])
    d['restitution_estimator_on_true'] = R[0]['T1'][sp]['restitution_estimator_on_true']
    t1[sp] = d
    for k, v in d.items():
        if isinstance(v, dict) and 'mean' in v: rows.append(dict(split=sp, quantity=k, mean=v['mean'], sd=v['sd'], seed_ci95=v['seed_ci95']))
# pooled held-in + held-out (null-action fit): does the model's implied friction track true friction across regimes?
pooled = []
for s in SEEDS:
    mt = np.r_[T1s[('T1', s, 'test')][0], T1s[('T1', s, 'heldout')][0]]; mz = np.r_[T1s[('T1', s, 'test')][3], T1s[('T1', s, 'heldout')][3]]
    ok = np.isfinite(mz); pooled.append([np.corrcoef(mt[ok], mz[ok])[0, 1], np.polyfit(mt[ok], mz[ok], 1)[0]])
from scipy.stats import spearmanr
sp_ = []; med = {'test': [], 'heldout': []}; med_a = {'test': [], 'heldout': []}
for s in SEEDS:
    mt = np.r_[T1s[('T1', s, 'test')][0], T1s[('T1', s, 'heldout')][0]]; mz = np.r_[T1s[('T1', s, 'test')][3], T1s[('T1', s, 'heldout')][3]]; ok = np.isfinite(mz)
    sp_.append(spearmanr(mt[ok], mz[ok])[0])
    for sp in ['test', 'heldout']: med[sp].append(np.nanmedian(T1s[('T1', s, sp)][3])); med_a[sp].append(np.nanmedian(T1s[('T1', s, sp)][1]))
t1['pooled_heldin_heldout_null_actions'] = dict(corr=S([p[0] for p in pooled]), slope=S([p[1] for p in pooled]), spearman=S(sp_))
for sp in ['test', 'heldout']:
    t1[sp]['null_actions/mu_hat_median'] = S(med[sp]); t1[sp]['with_actions/mu_hat_median'] = S(med_a[sp])
    rows.append(dict(split=sp, quantity='null_actions/mu_hat_median', mean=t1[sp]['null_actions/mu_hat_median']['mean'], sd=t1[sp]['null_actions/mu_hat_median']['sd'], seed_ci95=t1[sp]['null_actions/mu_hat_median']['seed_ci95']))
    rows.append(dict(split=sp, quantity='with_actions/mu_hat_median', mean=t1[sp]['with_actions/mu_hat_median']['mean'], sd=t1[sp]['with_actions/mu_hat_median']['sd'], seed_ci95=t1[sp]['with_actions/mu_hat_median']['seed_ci95']))
rows.append(dict(split='pooled', quantity='null_actions/corr', mean=t1['pooled_heldin_heldout_null_actions']['corr']['mean'], sd=t1['pooled_heldin_heldout_null_actions']['corr']['sd'], seed_ci95=t1['pooled_heldin_heldout_null_actions']['corr']['seed_ci95']))
rows.append(dict(split='pooled', quantity='null_actions/slope', mean=t1['pooled_heldin_heldout_null_actions']['slope']['mean'], sd=t1['pooled_heldin_heldout_null_actions']['slope']['sd'], seed_ci95=t1['pooled_heldin_heldout_null_actions']['slope']['seed_ci95']))
tech['T1_imagined_physics'] = t1
with open(f'{OUT}/tech_T1.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.6), sharey=True)
for ax, (j, lab) in zip(axes, [(3, 'action-free imagination'), (1, 'imagination with logged actions')]):
    for sp, col, mk in [('test', '0.2', 'o'), ('heldout', '0.6', 's')]:
        mt = np.concatenate([T1s[('T1', s, sp)][0] for s in SEEDS]); mh = np.concatenate([T1s[('T1', s, sp)][j] for s in SEEDS])
        ax.scatter(mt, mh, s=2, color=col, marker=mk, alpha=0.35, lw=0, label={'test': r'held-in $\mu$', 'heldout': r'held-out $\mu$'}[sp])
    ax.plot([0.4, 3.6], [0.4, 3.6], color='0.0', lw=0.6, ls='--', label='truth')
    ax.set_xlabel(r'true $\mu$ (1/s)'); ax.text(0.03, 0.97, lab, transform=ax.transAxes, va='top', fontsize=7.5); ax.set_xlim(0.3, 3.7); ax.set_ylim(-1.5, 5)
axes[0].set_ylabel(r'model-implied $\hat\mu$ (1/s)'); axes[0].legend(fontsize=6.5, loc='lower right', markerscale=3)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_tech_T1_belief_diff.pdf'); plt.close(fig)

# ---------- T2
t2 = {}; rows = []
for g in R[0]['T2']:
    d = {}
    for q in ['noise_floor_by_k', 'mirror_by_k', 'composition_by_k', 'true_error_by_k', 'translation_by_k', 'translation_noise_floor_by_k']:
        if all(R[s]['T2'][g][q] is not None for s in SEEDS): d[q] = S([R[s]['T2'][g][q] for s in SEEDS])
    for q in ['n', 'n_translation', 'null_speed_growth_frac', 'null_turn_deg_median', 'null_turn_deg_p90', 'null_speed_ratio_median', 'null_true_ratio_median']:
        d[q] = S([R[s]['T2'][g][q] for s in SEEDS])
    t2[g] = d
    for q, v in d.items():
        if isinstance(v['mean'], list):
            for k, (mm, ss) in enumerate(zip(v['mean'], v['sd'])): rows.append(dict(group=g, quantity=q, k=k + 1, mean=mm, sd=ss))
        else: rows.append(dict(group=g, quantity=q, k='', mean=v['mean'], sd=v['sd']))
tech['T2_metamorphic'] = t2
with open(f'{OUT}/tech_T2.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fig, ax = plt.subplots(figsize=(3.6, 2.5)); k = np.arange(1, 17)
for q, col, ls, lab in [('true_error_by_k', '0.0', '-', 'true error (needs simulator)'), ('composition_by_k', '0.25', '--', 'composition violation'),
                        ('mirror_by_k', '0.45', '-.', 'mirror violation'), ('translation_by_k', '0.6', ':', 'translation violation ($n$=55)'),
                        ('noise_floor_by_k', '0.75', '-', 'noise floor (resampled obs. noise)')]:
    m = np.array(t2['all'][q]['mean']); s = np.array(t2['all'][q]['sd'])
    ax.plot(k, m, color=col, ls=ls, label=lab); ax.fill_between(k, m - s, m + s, color=col, alpha=0.15, lw=0)
ax.set_xlabel('imagination step $k$'); ax.set_ylabel('mean distance (table units)'); ax.legend(fontsize=6)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_tech_T2_metamorphic.pdf'); plt.close(fig)

# ---------- T3
t3 = {q: S([R[s]['T3'][q] for s in SEEDS]) for q in ['model_diag', 'model_eig', 'model_mu_over_u_diag', 'model_gramian_norm']}
t3.update(true_diag=R[0]['T3']['true_diag'], true_eig=R[0]['T3']['true_eig'], true_mu_over_u_diag=R[0]['T3']['true_mu_over_u_diag'],
          true_gramian_norm=R[0]['T3']['true_gramian_norm'], horizon=R[0]['T3']['horizon'], n_per_seed=R[0]['T3']['n'],
          springball_exact={k: v for k, v in SB.items() if k.startswith('T3')},
          note='Gramian of readable variables (x,y,u,w,mu) at horizon 8 w.r.t. the 8 action vectors, rows/cols scaled by variable std; readouts on imagined states use a probe refit on imagined states; true from simulator finite differences (collision-free windows)')
tech['T3_controllability'] = t3
with open(f'{OUT}/tech_T3.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['variable', 'model_diag_mean', 'model_diag_sd', 'true_diag'])
    for i, v in enumerate(VARS): w.writerow([v, t3['model_diag']['mean'][i], t3['model_diag']['sd'][i], t3['true_diag'][i]])
    w.writerow([]); w.writerow(['eig_index', 'model_eig_mean', 'model_eig_sd', 'true_eig'])
    for i in range(5): w.writerow([i + 1, t3['model_eig']['mean'][i], t3['model_eig']['sd'][i], t3['true_eig'][i]])

# ---------- T4
t4 = {'joint_probe_r2_posterior': S([R[s]['T4']['joint_probe_r2_posterior'] for s in SEEDS]), 'joint_probe_r2_prior': S([R[s]['T4']['joint_probe_r2_prior'] for s in SEEDS])}
rows = []
for c in [k for k in R[0]['T4'] if isinstance(R[0]['T4'][k], dict)]:
    d = {'n': R[0]['T4'][c]['n'], 'surprise_mean': S([R[s]['T4'][c]['surprise_mean'] for s in SEEDS]), 'prior_error_mean': S([R[s]['T4'][c]['prior_error_mean'] for s in SEEDS]),
         'posterior_error_mean': S([R[s]['T4'][c]['posterior_error_mean'] for s in SEEDS])}
    if R[0]['T4'][c]['surprise_share'] is not None:
        d['surprise_share'] = S([R[s]['T4'][c]['surprise_share'] for s in SEEDS])
        d['corr_surprise_vs_prior_error'] = S([R[s]['T4'][c]['corr_surprise_vs_prior_error'] for s in SEEDS])
    t4[c] = d
    for q, v in d.items():
        if isinstance(v, dict):
            for i, var in enumerate(VARS): rows.append(dict(category=c, quantity=q, variable=var, mean=v['mean'][i], sd=v['sd'][i]))
t4['springball_exact'] = SB['T4']
tech['T4_surprise'] = t4
with open(f'{OUT}/tech_T4.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4), gridspec_kw={'width_ratios': [3, 2]})
cats = [('visible_no_contact', 'visible'), ('wall_contact_visible', 'wall contact'), ('occlusion_exit', 'occlusion exit')]
x = np.arange(len(cats)); bottom = np.zeros(len(cats)); greys = ['0.1', '0.3', '0.5', '0.7', '0.9']
for i, v in enumerate(VARS):
    vals = np.array([t4[c]['surprise_mean']['mean'][i] for c, _ in cats])
    axes[0].bar(x, vals, 0.6, bottom=bottom, color=greys[i], edgecolor='0.2', lw=0.3, label=VL[i]); bottom += vals
axes[0].set_xticks(x); axes[0].set_xticklabels([l for _, l in cats], fontsize=8); axes[0].set_ylabel(r'surprise $|r_{post}-r_{prior}|$ (std units)')
axes[0].legend(fontsize=6.5, ncol=5, loc='upper left'); axes[0].text(0.99, 0.6, 'PushBall RSSM', transform=axes[0].transAxes, ha='right', fontsize=7)
ms = [0, 1, 2, 4, 8]; qs = [SB['T4'][f'missed_{m}']['rms_surprise_std_units'][0] for m in ms]; ps = [SB['T4'][f'missed_{m}']['rms_surprise_std_units'][1] for m in ms]
axes[1].plot(ms, qs, 'o-', color='0.2', ms=3, label='position'); axes[1].plot(ms, ps, 's--', color='0.6', ms=3, label='velocity')
axes[1].set_xlabel('occluded steps before obs.'); axes[1].set_ylabel('rms surprise (std units)'); axes[1].legend(fontsize=6.5, loc='upper left')
axes[1].text(0.97, 0.03, 'spring-ball (exact)', transform=axes[1].transAxes, ha='right', fontsize=7)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_tech_T4_surprise.pdf'); plt.close(fig)

# ---------- T5
Gm = np.array([R[s]['T5']['model'] for s in SEEDS]); Gr = np.array([R[s]['T5']['random_dir_abs'] for s in SEEDS]); Gt = np.array(R[0]['T5']['true'])
Gma = np.array([R[s]['T5']['model_abs'] for s in SEEDS]); Gta = np.array(R[0]['T5']['true_abs'])
gm = Gm.mean(0); gsd = Gm.std(0, ddof=1); h = T975 * gsd / np.sqrt(3); gr = Gr.mean(0); gma = Gma.mean(0); gmasd = Gma.std(0, ddof=1)
# edge: mean |response| exceeds the equal-norm random-direction |response| in every seed, and exceeds 0.02
model_edge = (Gma > Gr).all(0) & (gma > 0.02)
true_edge = Gta > 0.02
off = ~np.eye(5, dtype=bool)
tp = (model_edge & true_edge & off).sum(); fp = (model_edge & ~true_edge & off).sum(); fn = (~model_edge & true_edge & off).sum()
tech['T5_interventional_graph'] = dict(model_abs_mean=gma.round(3).tolist(), model_abs_sd=gmasd.round(3).tolist(), true_abs=Gta.round(3).tolist(), model_mean=gm.round(3).tolist(), model_seed_ci95=[(gm - h).round(3).tolist(), (gm + h).round(3).tolist()], random_direction_abs_mean=gr.round(3).tolist(),
                                       true=Gt.round(3).tolist(), model_edges=model_edge.astype(int).tolist(), true_edges=true_edge.astype(int).tolist(),
                                       offdiag_true_positive=int(tp), offdiag_false_positive=int(fp), offdiag_false_negative=int(fn),
                                       edge_rule='edge if mean |response| > 0.02 and exceeds the mean |response| to an equal-norm random latent direction in all 3 seeds (true edge: mean |response| > 0.02); samples whose original or edited state hits a wall in the step are excluded; entry [j][i] = response of readable j at t+1 to a unit-std edit of readable i at t',
                                       caveat='target-side readouts use a probe refit on one-step imagined states; the mu readout there has R^2 ~0.13, so mu-row entries are noisy')
with open(f'{OUT}/tech_T5.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['target_j', 'source_i', 'model_mean', 'model_ci_lo', 'model_ci_hi', 'model_abs_mean', 'random_dir_abs', 'true_mean', 'true_abs', 'model_edge', 'true_edge'])
    for j in range(5):
        for i in range(5): w.writerow([VARS[j], VARS[i], gm[j, i].round(4), (gm - h)[j, i].round(4), (gm + h)[j, i].round(4), gma[j, i].round(4), gr[j, i].round(4), Gt[j, i].round(4), Gta[j, i].round(4), int(model_edge[j, i]), int(true_edge[j, i])])
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.4))
for ax, M, lab in [(axes[0], Gta, 'true system (|.|)'), (axes[1], gma, 'RSSM (|.|, mean of 3 seeds)'), (axes[2], gr, 'random-direction control (|.|)')]:
    im = ax.imshow(M, cmap='Greys', vmin=0, vmax=1)
    for j in range(5):
        for i in range(5):
            ax.text(i, j, f'{M[j, i]:.2f}', ha='center', va='center', fontsize=5.5, color='white' if abs(M[j, i]) > 0.55 else 'black')
            if lab.startswith('RSSM') and model_edge[j, i] and i != j: ax.add_patch(plt.Rectangle((i - .5, j - .5), 1, 1, fill=False, lw=1.0, ec='0.0'))
    ax.set_xticks(range(5)); ax.set_xticklabels(VL); ax.set_yticks(range(5)); ax.set_yticklabels(VL); ax.set_xlabel('edited at $t$'); ax.set_title(lab, fontsize=7.5)
axes[0].set_ylabel('response at $t+1$')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_tech_T5_graph.pdf'); plt.close(fig)

# T3 figure
fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.2))
x = np.arange(5)
axes[0].bar(x - 0.2, t3['model_diag']['mean'], 0.4, yerr=t3['model_diag']['sd'], color='0.3', label='RSSM', error_kw=dict(lw=0.5, capsize=1))
axes[0].bar(x + 0.2, t3['true_diag'], 0.4, color='0.75', label='true')
axes[0].set_xticks(x); axes[0].set_xticklabels(VL); axes[0].set_ylabel('controllability (Gramian diag., std$^2$)'); axes[0].legend(fontsize=6.5)
axes[1].semilogy(np.arange(1, 6), np.maximum(t3['model_eig']['mean'], 1e-6), 'o-', color='0.2', ms=3, label='RSSM')
axes[1].semilogy(np.arange(1, 6), np.maximum(t3['true_eig'], 1e-6), 's--', color='0.6', ms=3, label='true (5th = 0)')
axes[1].set_xlabel('eigenvalue index'); axes[1].set_ylabel('Gramian eigenvalue'); axes[1].legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_tech_T3_controllability.pdf'); plt.close(fig)

# ---------- T6
t6 = R['T6']; tech['T6_no_simulator_audit'] = t6
with open(f'{OUT}/tech_T6.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['detector', 'auroc_seed0', 'auroc_seed1', 'auroc_seed2', 'auroc_mean', 'spearman_mean'])
    for k, v in t6['detectors_per_seed'].items():
        w.writerow([k] + [round(x['auroc'], 4) for x in v] + [round(np.mean([x['auroc'] for x in v]), 4), round(np.mean([x['spearman'] for x in v]), 4)])
fig, ax = plt.subplots(figsize=(3.6, 2.3))
names = ['cross_seed_disagreement', 'composition', 'mirror', 'noise_resample', 'null_action_turn']
labs = ['cross-seed\ndisagreement', 'composition', 'mirror', 'noise\nresample', 'null-action\nturn']
vals = np.array([[x['auroc'] for x in t6['detectors_per_seed'][n]] for n in names])
ax.bar(np.arange(5), vals.mean(1), 0.6, yerr=[vals.mean(1) - vals.min(1), vals.max(1) - vals.mean(1)], color='0.5', error_kw=dict(lw=0.6, capsize=2))
ax.axhline(0.5, color='0.0', lw=0.6, ls=':'); ax.set_xticks(np.arange(5)); ax.set_xticklabels(labs, fontsize=6.5); ax.set_ylim(0.4, 0.8)
ax.set_ylabel('AUROC for top-25% true error')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_tech_T6_detectors.pdf'); plt.close(fig)

tech['springball_exact'] = SB
tech['timing_s'] = R['timing_s']
res = json.load(open(f'{OUT}/results.json')); res['techniques'] = json.loads(json.dumps(tech, default=float))
json.dump(res, open(f'{OUT}/results.json', 'w'), indent=1)
print(json.dumps({k: tech['T5_interventional_graph'][k] for k in ['offdiag_true_positive', 'offdiag_false_positive', 'offdiag_false_negative', 'model_edges']}))
print('T1 pooled', t1['pooled_heldin_heldout_null_actions']); print({sp: (t1[sp]['null_actions/mu_hat_median']['mean'], t1[sp]['with_actions/mu_hat_median']['mean']) for sp in ['test','heldout']})
print('T3', t3['model_diag'], t3['model_mu_over_u_diag'])
