"""Figures for the Group C chapter (NeurIPS look: Times-like serif (TeX Gyre Termes), STIX math, >= 7 pt,
Okabe-Ito colour-blind-safe palette, vector PDF). Reads out/novel_counterfactual.json and the per-episode arrays."""
import json, sys, glob
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
# STIXGeneral (TrueType, Times-like, ships with matplotlib) avoids CFF-in-Type42 embedding problems of OTF Termes
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix',
                     'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'axes.linewidth': 0.6, 'lines.linewidth': 1.2,
                     'legend.frameon': False, 'axes.unicode_minus': False})
sys.path.insert(0, 'wmi_audit')
import torch
from wmi_audit.novel import counterfactual_lq as L, counterfactual_core as CC
# Okabe-Ito
BLUE, ORANGE, GREEN, VERM, PURPLE, SKY, YELLOW, BLACK, GREY = '#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#F0E442', '#000000', '#7F7F7F'
P = 'experiments/out/novel_counterfactual_parts'; FIG = 'paper/figures'
R = json.load(open('experiments/out/novel_counterfactual.json'))
ab = json.load(open(f'{P}/abduction.json'))
dec = [json.load(open(f'{P}/decision_s{s}.json')) for s in range(3)]
arr = [np.load(f'{P}/decision_s{s}_arrays.npz') for s in range(3)]
pva = np.load(f'{P}/pve_arrays.npz')
W2 = 6.75   # full text width (in)


def err(m, ci): return np.abs(np.array(ci, float).T - np.array(m, float))


def panel(ax, s): ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontweight='bold', fontsize=9)


# ============================================================ 1 abduction
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.9), gridspec_kw=dict(width_ratios=[1, 1.25, 1]))
Ks = [4, 8, 16]; lg = R['abduction']['lg_exact']
for j, (key, th, lab, col) in enumerate([('abducts', lambda o: 1.0, r'abducts $\mu$', GREEN), ('shrink', lambda o: 0.75, r'half ($\lambda=1/2$)', BLUE),
                                          ('fixed_mean_mu', lambda o: o['fixed_mean_mu_theory'], r'fixed $\bar\mu$', GREY), ('fixed_mu0.9', lambda o: o['fixed_mu0.9_theory'], r'fixed $\hat\mu=0.9$', VERM)]):
    ax[0].bar(np.arange(3) + (j - 1.5) * 0.2, [lg[f'K{K}'][key] for K in Ks], 0.2, color=col, label=lab)
    ax[0].plot(np.arange(3) + (j - 1.5) * 0.2, [th(lg[f'K{K}']) for K in Ks], 'k_', ms=7, mew=1.2)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([f'$K={K}$' for K in Ks]); ax[0].axhline(0, color='k', lw=0.5)
ax[0].set_ylabel('abduction score $A$'); ax[0].set_title('spring-ball oracle vs theory (ticks)'); ax[0].set_ylim(-0.7, 1.55); ax[0].legend(fontsize=6, loc='upper center', ncol=2, columnspacing=0.6, handlelength=1)
Kp = [4, 8, 12]
for key, lab, col, mk in [('true_mu', r'planted: true $\mu$', GREEN, 'o'), ('bayes_posterior_ceiling', 'Bayes filter (ceiling)', BLACK, 'D'),
                          ('half_abducts', r'planted: half-abducting', BLUE, '^'), ('population_mean_mu', r'planted: population $\bar\mu$', GREY, 's'),
                          ('shuffled_mu', r'planted: shuffled $\mu$', ORANGE, 'v')]:
    m = [ab[f'K{K}']['planted'][key]['A'] for K in Kp]; ci = [ab[f'K{K}']['planted'][key]['A_ci95'] for K in Kp]
    ax[1].errorbar(Kp, m, yerr=err(m, ci), fmt=mk + '-', color=col, ms=3, capsize=2, label=lab)
m = [ab[f'K{K}']['trained_across_seeds']['A']['mean'] for K in Kp]; ci = [ab[f'K{K}']['trained_across_seeds']['A']['ci95'] for K in Kp]
ax[1].errorbar(Kp, m, yerr=err(m, ci), fmt='s-', color=VERM, ms=3, capsize=2, label='trained RSSM (3 seeds)')
m = [ab[f'K{K}']['untrained_across_seeds']['A']['mean'] for K in Kp]
ax[1].plot(Kp, m, 'x:', color=PURPLE, ms=4, label='untrained twin')
ax[1].set_yscale('symlog', linthresh=1); ax[1].axhline(0, color='k', lw=0.5); ax[1].set_xticks(Kp); ax[1].set_xlabel('steps after the push $K$')
ax[1].set_title('PushBall: controls and models'); ax[1].legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=0.6)
K8 = ab['K8']; xs = np.arange(3); wb = 0.36
g = [K8[f's{s}_trained']['gain'] for s in range(3)]; c = [K8[f's{s}_trained']['corr_unit'] for s in range(3)]
ax[2].bar(xs - wb / 2, g, wb, color=BLUE, yerr=err(g, [K8[f's{s}_trained']['gain_ci95'] for s in range(3)]), capsize=2, label=r'gain $\mathbb{E}\hat\Delta/\mathbb{E}\Delta$ (rung 2)')
ax[2].bar(xs + wb / 2, c, wb, color=VERM, yerr=err(c, [K8[f's{s}_trained']['corr_unit_ci95'] for s in range(3)]), capsize=2, label=r'corr$(\hat\Delta,\Delta)$ (rung 3)')
ax[2].axhline(abs(K8['true_corr_with_mu']), color=GREEN, ls='--', lw=0.8); ax[2].text(2.45, 1.0, r'$|$corr$(\Delta,\mu)|$', fontsize=6, color=GREEN, ha='right', va='bottom')
ax[2].set_xticks(xs); ax[2].set_xticklabels(['seed 0', 'seed 1', 'seed 2']); ax[2].set_ylim(0, 1.15); ax[2].set_title('trained RSSM, $K=8$')
ax[2].legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=1)
for a, s in zip(ax, 'abc'): panel(a, s)
fig.tight_layout(w_pad=0.8); fig.savefig(f'{FIG}/novel_counterfactual_abduction.pdf'); plt.close(fig)

# ============================================================ 2 VoE
fig, ax = plt.subplots(1, 4, figsize=(W2, 2.55), gridspec_kw=dict(width_ratios=[0.8, 1, 1, 1]))
v = R['voe']['lg_exact']; betas = [1.0, 0.86, 0.5, 0.0]
ax[0].plot([0, 1], [0, 1], color=GREY, lw=0.8, ls='--', label=r'theory $1-\beta$')
ax[0].plot([1 - b for b in betas], [v[f'beta{b}']['lawful_over_ignoring'] for b in betas], 'o', color=BLUE, ms=4, label='oracle')
ax[0].set_xlabel(r'missing action gain $1-\beta$'); ax[0].set_ylabel(r'twin signature / action-ignoring'); ax[0].set_title('spring-ball oracle'); ax[0].legend(fontsize=6)
for j, (fam, xl) in enumerate([('inertia', r'velocity kick $\epsilon$'), ('occluder', r'hidden displacement $\epsilon$'), ('friction', r'friction step $\epsilon$')]):
    a = ax[j + 1]; Lv = R['voe'][fam]['levels']; e = [l['eps'] for l in Lv]
    a.plot(e, [l['ideal_dprime_twin'] for l in Lv], 'o-', color=BLACK, ms=3, label='ideal observer')
    a.plot(e, [l['beta086_dprime_twin'] for l in Lv], '^--', color=BLUE, ms=3, label=r'planted KF, $\beta=0.86$')
    a.plot(e, [l['beta05_dprime_twin'] for l in Lv], 'v--', color=SKY, ms=3, label=r'planted KF, $\beta=0.5$')
    a.plot(e, [l['beta0_dprime_twin'] for l in Lv], 'x:', color=GREY, ms=4, label=r'action-ignoring KF')
    m = np.array([l['trained_dprime_twin']['mean'] for l in Lv]); ci = np.array([l['trained_dprime_twin']['ci95'] for l in Lv])
    a.plot(e, m, 's-', color=VERM, ms=3, label='trained RSSM'); a.fill_between(e, ci[:, 0], ci[:, 1], color=VERM, alpha=0.2, lw=0)
    a.plot(e, [np.mean(l['untrained_dprime_twin']) for l in Lv], 'd:', color=PURPLE, ms=3, label='untrained twin')
    a.set_yscale('symlog', linthresh=0.05); a.set_xlabel(xl); a.set_title(f'PushBall: {fam} (n={R["voe"][fam]["n"]})')
ax[1].set_ylabel(r"$d'$, violation vs lawful twin"); h_, l_ = ax[1].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower center', ncol=6, fontsize=6.5, columnspacing=0.8)
for a, s in zip(ax, 'abcd'): panel(a, s)
fig.tight_layout(w_pad=0.5, rect=(0, 0.08, 1, 1)); fig.savefig(f'{FIG}/novel_counterfactual_voe.pdf'); plt.close(fig)

# ============================================================ 3 PVE
rng = np.random.default_rng(0); rows = []
for _ in range(200):
    p = dict(mu=L.TRUE['mu'] * np.exp(rng.normal(0, .4)), kap=L.TRUE['kap'] * np.exp(rng.normal(0, .4)), rho=float(np.clip(L.TRUE['rho'] + rng.normal(0, .05), -.99, .99)))
    K = L.model_gain(p); rows.append((L.regret_exact(K), L.regret_identity(K), L.one_step_mse(p)))
rows = np.array(rows); iso = R['pve']['lq_iso_error']
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.2))
ax[0].loglog(rows[:, 1], rows[:, 0], 'o', color=BLUE, ms=2.5, alpha=0.7); lim = [rows[:, 0].min() * 0.5, rows[:, 0].max() * 2]
ax[0].plot(lim, lim, color=GREY, lw=0.8, ls='--'); ax[0].set_xlabel(r'tr$(\Sigma_{\hat K}\,\delta K^\top M\,\delta K)$'); ax[0].set_ylabel(r'exact regret $J(\hat K)-J(K^\star)$')
ax[0].set_title(f'LQ identity: max error {R["pve"]["lq_identity"]["max_abs_err"]:.0e}')
ax[1].semilogy(rows[:, 2], rows[:, 0], 'o', color=GREY, ms=2.5, alpha=0.6, label='random models')
ax[1].semilogy([iso['mse_friction']], [iso['regret_friction']], '*', color=VERM, ms=9, label='planted: friction error')
ax[1].semilogy([iso['mse_nuisance']], [1e-5], 'v', color=GREEN, ms=7, label='planted: nuisance error (regret 0)')
ax[1].set_xlabel('one-step prediction MSE'); ax[1].set_ylabel('regret (nuisance plotted at $10^{-5}$)'); ax[1].set_title('equal error, different regret'); ax[1].legend(fontsize=6, loc='upper right')
for s, col in zip(range(3), [BLUE, ORANGE, GREEN]):
    reg, pv, con = pva[f's{s}_trained_reg'], pva[f's{s}_trained_pve'], pva[f's{s}_trained_con']
    ok = reg > 1e-9
    ax[2].loglog(reg[ok & ~con], pv[ok & ~con], 'o', color=col, ms=2.5, label=f'seed {s}, no contact')
    ax[2].loglog(reg[ok & con], np.abs(pv[ok & con]) + 1e-9, 'x', color=col, ms=3, alpha=0.6)
lim = [1e-5, 10]; ax[2].plot(lim, lim, color=GREY, lw=0.8, ls='--'); ax[2].set_ylim(1e-5, 1e3)
ax[2].set_xlabel('PushBall regret (simulator)'); ax[2].set_ylabel(r'$\frac{1}{2}\delta u^\top H\delta u$ (FD Hessian)'); ax[2].set_title(r'PushBall ($\times$: wall contact)')
ax[2].legend(fontsize=6, loc='upper left')
for a, s in zip(ax, 'abc'): panel(a, s)
fig.tight_layout(w_pad=0.8); fig.savefig(f'{FIG}/novel_counterfactual_pve.pdf'); plt.close(fig)

# ============================================================ 4 Shapley
sh = R['shapley']; PL = ['pos', 'vel', 'mu', 'dyn']; lab = dict(pos='position belief', vel='velocity belief', mu='friction belief', dyn='dynamics')
col = dict(pos=GREY, vel=BLUE, mu=ORANGE, dyn=VERM)
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.3), gridspec_kw=dict(width_ratios=[0.8, 1.2, 1.2]))
lqs = sh['lq']; Pl = ['mu', 'kap', 'rho']
ax[0].bar(np.arange(3) - 0.2, [lqs['regret_share'][p] for p in Pl], 0.4, color=VERM, label='Shapley share of regret')
ax[0].bar(np.arange(3) + 0.2, [lqs['mse_share'][p] for p in Pl], 0.4, color=GREY, label='share of one-step MSE')
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([r'$\mu$', r'$\kappa$', r'$\rho$ (nuisance)']); ax[0].set_title('LQ oracle (exact)'); ax[0].legend(fontsize=6); ax[0].set_ylim(0, 1.25)
for s in range(3):
    bot = 0; b2 = 0
    for p in PL:
        v = dec[s]['SH']['base']['phi'][p]; ax[1].bar(s, v, 0.6, bottom=bot, color=col[p], label=lab[p] if s == 0 else None); bot += v
        d = dec[s]['SH']['planted_x_bias']['delta_phi'][p]
        if d > 0: ax[1].bar(s + 3.6, d, 0.6, bottom=b2, color=col[p]); b2 += d
    dt = dec[s]['SH']['planted_x_bias']; ax[1].errorbar(s + 3.6, dt['delta_total'], yerr=err([dt['delta_total']], [dt['delta_total_ci95']]), fmt='none', ecolor='k', capsize=2)
    ax[1].errorbar(s, dec[s]['SH']['base']['total'], yerr=err([dec[s]['SH']['base']['total']], [dec[s]['SH']['base']['total_ci95']]), fmt='none', ecolor='k', capsize=2)
ax[1].set_xticks([0, 1, 2, 3.6, 4.6, 5.6]); ax[1].set_xticklabels(['s0', 's1', 's2', 's0', 's1', 's2'])
ax[1].set_ylabel('regret (distance units)'); ax[1].set_title(r'PushBall: split of regret $|$ planted $x$ bias $\Delta\phi$')
ax[1].legend(fontsize=6, loc='upper left'); ax[1].set_ylim(0, 0.14)
keys = ['none', 'dyn', 'vel', 'vel,mu', 'dyn,vel', 'dyn,vel,mu']; vk = ['v_none', 'v_dyn', 'v_vel', 'v_mu_vel', 'v_dyn_vel', 'v_dyn_mu_vel']
for s, c in zip(range(3), [BLUE, ORANGE, GREEN]):
    mv = [arr[s][k].mean() for k in vk]
    ci = [CC.boot_ci(lambda i, k=k: arr[s][k][i].mean(), len(arr[s][k]), np.random.default_rng(s), B=500) for k in vk]
    ax[2].errorbar(np.arange(6) + (s - 1) * 0.18, mv, yerr=err(mv, ci), fmt='o', color=c, ms=3, capsize=2, label=f'seed {s}')
ax[2].set_xticks(range(6)); ax[2].set_xticklabels(['none', '+dyn', '+vel', '+vel+$\\mu$', '+dyn+vel', '+dyn+vel+$\\mu$'], rotation=25, fontsize=6.5)
ax[2].set_ylabel('regret after correcting'); ax[2].set_title('dynamics fix helps only with belief fix'); ax[2].legend(fontsize=6)
for a, s in zip(ax, 'abc'): panel(a, s)
fig.tight_layout(w_pad=0.6); fig.savefig(f'{FIG}/novel_counterfactual_shapley.pdf'); plt.close(fig)

# ============================================================ 5 decision Jacobian
M, N = L.open_loop(20); lams = np.logspace(-1.5, 1.2, 9); sig = 3.0
g = torch.Generator().manual_seed(1); U = torch.randn(200000, 20, generator=g, dtype=torch.float64) * sig
Mt, Nt = torch.tensor(M), torch.tensor(N); s0 = torch.tensor([0.3, -0.5], dtype=torch.float64)
mc, es = [], []
for lam in lams:
    s_ = s0.clone().requires_grad_(True); Jc = torch.einsum('ni,ij,nj->n', U, Mt, U) + 2 * U @ (Nt @ s_)
    a, w = CC.mppi_mean(-Jc, U[:, :1], lam); mc.append(torch.autograd.grad(a[0], s_)[0].numpy()); es.append(float(CC.ess(w)))
mc = np.array(mc); lf = np.logspace(-2, 1.3, 100); cf = np.array([L.mppi_closed_form(M, N, l, sig) for l in lf])
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.4))
ax[0].semilogx(lf, cf[:, 0], color=BLUE, label=r'closed form, $\partial\bar a/\partial p$'); ax[0].semilogx(lf, cf[:, 1], color=ORANGE, label=r'closed form, $\partial\bar a/\partial v$')
ok = np.array(es) >= 30
ax[0].semilogx(lams[ok], mc[ok, 0], 'o', color=BLUE, ms=3); ax[0].semilogx(lams[ok], mc[ok, 1], 'o', color=ORANGE, ms=3, label=r'MC, ESS$\geq 30$')
ax[0].semilogx(lams[~ok], mc[~ok, 0], 'x', color=BLUE, ms=4); ax[0].semilogx(lams[~ok], mc[~ok, 1], 'x', color=ORANGE, ms=4, label=r'MC, ESS$<30$ (collapse)')
ax[0].axhline(-L.K0[0, 0], color=BLUE, ls=':', lw=0.8); ax[0].axhline(-L.K0[0, 1], color=ORANGE, ls=':', lw=0.8)
ax[0].set_xlabel(r'temperature $\lambda$'); ax[0].set_ylabel('decision Jacobian'); ax[0].set_title(r'LQ oracle (dotted: $-K^\star$)'); ax[0].legend(fontsize=5.8, loc='upper left', bbox_to_anchor=(0.0, 0.92))
dj = R['decision_jacobian']['across']; nm = ['x', 'y', 'u', 'w', 'mu']; tl = ['$x$', '$y$', '$u$', '$w$', r'$\mu$']
for k, (tag, c, lb) in enumerate([('pathwise', BLUE, 'vs pathwise (autograd) world'), ('fd_1e-2', ORANGE, r'vs FD world, $\epsilon=10^{-2}$'), ('fd_1e-3', GREY, r'vs FD world, $\epsilon=10^{-3}$')]):
    m = [dj[tag][n]['median_ratio']['mean'] for n in nm]; ci = [dj[tag][n]['median_ratio']['ci95'] for n in nm]
    ax[1].bar(np.arange(5) + (k - 1) * 0.27, m, 0.27, color=c, yerr=err(m, ci), capsize=1.5, label=lb)
ax[1].axhline(1, color=GREEN, ls='--', lw=0.8); ax[1].set_xticks(range(5)); ax[1].set_xticklabels(tl)
ax[1].set_ylabel(r'median $|\partial\bar a/\partial v|$: model / world'); ax[1].set_title('PushBall, 3 seeds'); ax[1].legend(fontsize=5.5, loc='upper right')
dk = [np.mean([d['DJ']['dark_fraction_mean'] for d in dec]), np.mean([d['DJ']['planted_dark']['dark_measured'] for d in dec]),
      np.mean([d['DJ']['planted_dark']['dark_predicted'] for d in dec]), np.mean([d['DJ']['untrained']['dark_fraction_mean'] for d in dec]), 59 / 64,
      1 - dj['natural_R2']['mean']]
lb = ['trained', 'planted (meas.)', 'planted (pred.)', 'untrained', 'random dir.', r'-R^2$, natural']
cs = [VERM, BLUE, SKY, PURPLE, GREY, ORANGE]
ax[2].bar(range(6), dk, color=cs)
ax[2].errorbar([0, 5], [dk[0], dk[5]], yerr=err([dk[0], dk[5]], [dj['dark_fraction']['ci95'], [1 - dj['natural_R2']['ci95'][1], 1 - dj['natural_R2']['ci95'][0]]]), fmt='none', ecolor='k', capsize=2)
ax[2].set_xticks(range(6)); ax[2].set_xticklabels(lb, fontsize=7, rotation=35, ha='right'); ax[2].set_ylabel('dark fraction'); ax[2].set_title('sensitivity outside the probe span'); ax[2].set_ylim(0, 1.05)
for a, s in zip(ax, 'abc'): panel(a, s)
fig.tight_layout(w_pad=0.6); fig.savefig(f'{FIG}/novel_counterfactual_jacobian.pdf'); plt.close(fig)

# ============================================================ 6 contrastive
ct = R['contrastive']['across']; fig, ax = plt.subplots(1, 3, figsize=(W2, 2.2))
for s, c in zip(range(3), [BLUE, ORANGE, GREEN]):
    t = dec[s]['CT']['trained']['vs_model_runner_up']
    ax[0].bar([s - 0.2, s + 0.2], [t['completeness_world_frac_gt_0p01_q256_nocontact'], t['completeness_world_frac_gt_0p01_q256_contact']], 0.38, color=[GREEN, VERM])
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['seed 0', 'seed 1', 'seed 2']); ax[0].set_ylabel(r'pairs with $|m-\sum_k$attr$_k|>0.01$')
ax[0].set_title('world-side completeness'); ax[0].bar([0], [0], color=GREEN, label='no contact on path'); ax[0].bar([0], [0], color=VERM, label='path crosses a contact'); ax[0].set_ylim(0, 0.85); ax[0].legend(fontsize=6, loc='upper left')
for s, c in zip(range(3), [BLUE, ORANGE, GREEN]):
    t = dec[s]['CT']['trained']['vs_model_runner_up']
    ax[1].errorbar([s - 0.15], [t['median_corr_right']], yerr=err([t['median_corr_right']], [t['median_corr_right_ci95']]), fmt='o', color=GREEN, capsize=2, ms=4, label='choice right' if s == 0 else None)
    ax[1].errorbar([s + 0.15], [t['median_corr_flipped']], yerr=err([t['median_corr_flipped']], [t['median_corr_flipped_ci95']]), fmt='s', color=VERM, capsize=2, ms=4, label='decided by error' if s == 0 else None)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(['seed 0', 'seed 1', 'seed 2']); ax[1].set_ylim(-0.45, 1.05); ax[1].axhline(0, color='k', lw=0.5)
ax[1].set_ylabel('median corr(attr$_{\\mathrm{model}}$, attr$_{\\mathrm{world}}$)'); ax[1].set_title('A vs model runner-up'); ax[1].legend(fontsize=6, loc='lower center', ncol=2)
ax[2].plot(range(10), ct['vs_model_runner_up']['err_by_step'], 'o-', color=VERM, ms=3, label='trained: A vs runner-up')
ax[2].plot(range(10), ct['vs_world_best']['err_by_step'], 's-', color=BLUE, ms=3, label='trained: A vs world best')
pl = np.mean([d['CT']['planted_step3_error']['vs_model_runner_up']['err_by_step'] for d in dec], 0)
ax[2].plot(range(10), pl, '^--', color=GREY, ms=3, label='planted error on step 3')
ax[2].set_xlabel('plan step $k$'); ax[2].set_ylabel(r'mean $|e_k|$'); ax[2].set_title('where the model error sits'); ax[2].legend(fontsize=6)
for a, s in zip(ax, 'abc'): panel(a, s)
fig.tight_layout(w_pad=0.6); fig.savefig(f'{FIG}/novel_counterfactual_contrastive.pdf'); plt.close(fig)
print('figures done')
