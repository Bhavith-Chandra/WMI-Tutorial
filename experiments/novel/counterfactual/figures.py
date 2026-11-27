"""Figures for the Group C chapter (sections_new/novel_counterfactual.tex). Style and semantic palette from
paper_v4/tools/style.py. Reads out/novel_counterfactual.json and the per-episode arrays in out/novel_counterfactual_parts."""
import json, sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'paper_v4'))
sys.path.insert(0, os.path.join(PAPER, 'tools'))
from style import *          # unified figure style and semantic palette
sys.path.insert(0, os.path.join(PAPER, 'code', 'wmi_audit'))
import torch
from wmi_audit.novel import counterfactual_lq as L, counterfactual_core as CC
OUT = os.path.normpath(os.path.join(HERE, '..', '..', 'out'))
P = os.path.join(OUT, 'novel_counterfactual_parts'); FIG = os.path.join(PAPER, 'figures')
for f in [os.path.join(OUT, 'novel_counterfactual.json'), f'{P}/abduction.json'] + [f'{P}/decision_s{s}.json' for s in range(3)] + \
         [f'{P}/decision_s{s}_arrays.npz' for s in range(3)] + [f'{P}/pve_arrays.npz']:
    print('  source:', f)
R = json.load(open(os.path.join(OUT, 'novel_counterfactual.json')))
ab = json.load(open(f'{P}/abduction.json'))
dec = [json.load(open(f'{P}/decision_s{s}.json')) for s in range(3)]
arr = [np.load(f'{P}/decision_s{s}_arrays.npz') for s in range(3)]
pva = np.load(f'{P}/pve_arrays.npz')
W2 = width(1.0)


def err(m, ci): return np.abs(np.array(ci, float).T - np.array(m, float))


# ============================================================ 1 abduction
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.75), gridspec_kw=dict(width_ratios=[1, 1.25, 1]))
Ks = [4, 8, 16]; lg = R['abduction']['lg_exact']
for j, (key, th, lab, col, hatch) in enumerate([('abducts', lambda o: 1.0, r'knows $\mu$', BAYES, None), ('shrink', lambda o: 0.75, r'half ($\lambda=1/2$)', PLANTED, None),
                                                 ('fixed_mean_mu', lambda o: o['fixed_mean_mu_theory'], r'fixed $\bar\mu$', TWIN, None),
                                                 ('fixed_mu0.9', lambda o: o['fixed_mu0.9_theory'], r'fixed $\hat\mu=0.9$', RANDOM, RANDOM_HATCH)]):
    ax[0].bar(np.arange(3) + (j - 1.5) * 0.2, [lg[f'K{K}'][key] for K in Ks], 0.2, color=col, hatch=hatch, edgecolor='white' if hatch else col, lw=0, label=lab)
    ax[0].plot(np.arange(3) + (j - 1.5) * 0.2, [th(lg[f'K{K}']) for K in Ks], '_', color=WORLD, ms=7, mew=1.2)
ax[0].plot([], [], '_', color=WORLD, ms=7, mew=1.2, label='theory')
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([f'$K={K}$' for K in Ks]); ax[0].axhline(0, color=WORLD, lw=0.5)
ax[0].set_ylabel(r'per-episode score $\Psi$'); panel(ax[0], 'a', 'spring-ball oracle'); ax[0].set_ylim(-0.7, 1.75); ax[0].set_yticks([-0.5, 0, 0.5, 1])
ax[0].legend(loc='upper center', ncol=3, columnspacing=0.6, handlelength=1.0)
# (b) PushBall, plotted as 1 - Psi on a log axis: 0 = perfect, 1 = no better than the population mean (Psi = 0)
Kp = [4, 8, 12]; xo = {'bayes_posterior_ceiling': -0.45, 'half_abducts': -0.15, 'population_mean_mu': 0.15, 'shuffled_mu': 0.45, 'trained': -0.3, 'untrained': 0.3}
for key, lab, col, mk, mfc in [('bayes_posterior_ceiling', 'Bayes filter (ceiling)', BAYES, 'D', None),
                               ('half_abducts', r'planted: half-shrunk', PLANTED, '^', None),
                               ('population_mean_mu', r'planted: population $\bar\mu$', PLANTED_DARK, 's', 'white'),
                               ('shuffled_mu', r'planted: shuffled $\mu$', RANDOM, 'v', None)]:
    m = np.array([ab[f'K{K}']['planted'][key]['A'] for K in Kp]); ci = np.array([ab[f'K{K}']['planted'][key]['A_ci95'] for K in Kp])
    y = 1 - m; ylo = 1 - ci[:, 1]; yhi = 1 - ci[:, 0]
    ax[1].errorbar(np.array(Kp) + xo[key], y, yerr=[y - ylo, yhi - y], fmt=mk + ('--' if col == RANDOM else '-'), color=col, mec=WORLD_MID if col == RANDOM else col,
                   mfc=mfc if mfc else (col), ms=MS, lw=0.9, label=lab, **EB)
m = np.array([ab[f'K{K}']['trained_across_seeds']['A']['mean'] for K in Kp]); ci = np.array([ab[f'K{K}']['trained_across_seeds']['A']['ci95'] for K in Kp])
ax[1].errorbar(np.array(Kp) + xo['trained'], 1 - m, yerr=[(1 - m) - (1 - ci[:, 1]), (1 - ci[:, 0]) - (1 - m)], fmt='o-', color=MODEL, ms=MS, lw=1.1, label='trained RSSM (3 seeds)', **EB)
m = np.array([ab[f'K{K}']['untrained_across_seeds']['A']['mean'] for K in Kp])
ax[1].plot(np.array(Kp) + xo['untrained'], 1 - m, 'x:', color=TWIN, ms=4.5, mew=1.0, label='untrained twin')
ax[1].set_yscale('log'); ax[1].set_ylim(3e-3, 600); ax[1].axhline(1, color=WORLD, lw=LW_REF, ls='--')
ax[1].text(12.9, 0.72, r'$\Psi=0$: no better than population mean', fontsize=7, ha='right', va='top', color=WORLD)
ax[1].text(3.4, 3.2e-2, r'planted true $\mu$: $1-\Psi=0$ exactly (off the log axis)', fontsize=7, ha='left', va='bottom', color=PLANTED_DARK)
ax[1].set_xticks(Kp); ax[1].set_xlabel('steps after the push $K$'); ax[1].set_ylabel(r'$1-\Psi$ (log; 0 = perfect)')
panel(ax[1], 'b', 'PushBall: controls and models')
ax[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=0.6)
K8 = ab['K8']; xs = np.arange(3); wb = 0.36
g = [K8[f's{s}_trained']['gain'] for s in range(3)]; c = [K8[f's{s}_trained']['corr_unit'] for s in range(3)]
ax[2].bar(xs - wb / 2, g, wb, color=MODEL, yerr=err(g, [K8[f's{s}_trained']['gain_ci95'] for s in range(3)]), error_kw=EBK, label=r'gain $\mathbb{E}\hat\Delta/\mathbb{E}\Delta$ (average effect)')
ax[2].bar(xs + wb / 2, c, wb, color=MODEL_LIGHT, yerr=err(c, [K8[f's{s}_trained']['corr_unit_ci95'] for s in range(3)]), error_kw=EBK, label=r'corr$(\hat\Delta,\Delta)$ (per-episode variation)')
ax[2].axhline(abs(K8['true_corr_with_mu']), color=WORLD, ls='--', lw=LW_REF); ax[2].text(2.55, abs(K8['true_corr_with_mu']) + 0.02, r'world: $|$corr$(\Delta,\mu)|$', fontsize=7, color=WORLD, ha='right', va='bottom')
ax[2].set_xticks(xs); ax[2].set_xticklabels(['seed 0', 'seed 1', 'seed 2']); ax[2].set_ylim(0, 1.15); panel(ax[2], 'c', 'trained RSSM, $K=8$')
ax[2].legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=1)
savefig(fig, f'{FIG}/novel_counterfactual_abduction.pdf')

# ============================================================ 2 VoE
fig, ax = plt.subplots(1, 4, figsize=(W2, 2.6), gridspec_kw=dict(width_ratios=[0.8, 1, 1, 1]))
v = R['voe']['lg_exact']; betas = [1.0, 0.86, 0.5, 0.0]
ax[0].plot([0, 1], [0, 1], color=WORLD, lw=LW_REF, ls='--', label=r'theory $1-\beta$')
ax[0].plot([1 - b for b in betas], [v[f'beta{b}']['lawful_over_ignoring'] for b in betas], 'o', color=PLANTED, ms=4, label='planted KF (exact)')
ax[0].set_xlabel(r'missing action gain $1-\beta$'); ax[0].set_ylabel(r'twin signature / action-ignoring'); panel(ax[0], 'a', 'spring-ball oracle'); ax[0].legend(loc='upper left')
for j, (fam, xl) in enumerate([('inertia', r'velocity kick $\epsilon$'), ('occluder', r'hidden displacement $\epsilon$'), ('friction', r'friction step $\epsilon$')]):
    a = ax[j + 1]; Lv = R['voe'][fam]['levels']; e = [l['eps'] for l in Lv]
    a.plot(e, [l['ideal_dprime_twin'] for l in Lv], 'D-', color=BAYES, ms=3, label='ideal observer')
    a.plot(e, [l['beta086_dprime_twin'] for l in Lv], '^--', color=PLANTED, ms=3, label=r'planted KF, $\beta=0.86$')
    a.plot(e, [l['beta05_dprime_twin'] for l in Lv], 'v--', color=PLANTED_DARK, ms=3, label=r'planted KF, $\beta=0.5$')
    a.plot(e, [l['beta0_dprime_twin'] for l in Lv], 'x:', color=WORLD_MID, ms=4, label=r'action-ignoring KF')
    m = np.array([l['trained_dprime_twin']['mean'] for l in Lv]); ci = np.array([l['trained_dprime_twin']['ci95'] for l in Lv])
    a.plot(e, m, 'o-', color=MODEL, ms=3, label='trained RSSM (95% band)'); a.fill_between(e, ci[:, 0], ci[:, 1], color=MODEL, alpha=BAND, lw=0)
    a.plot(e, [np.mean(l['untrained_dprime_twin']) for l in Lv], 's:', color=TWIN, ms=3, label='untrained twin')
    a.set_yscale('symlog', linthresh=0.05, linscale=0.5); a.set_xlabel(xl)
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    lo_, hi_ = a.get_ylim(); tk = [t for t in [-1, -0.1, 0, 0.1, 1, 10] if lo_ <= t <= hi_]
    a.yaxis.set_major_locator(FixedLocator(tk)); a.yaxis.set_major_formatter(FixedFormatter([f'{t:g}' for t in tk])); a.yaxis.set_minor_locator(NullLocator()); panel(a, 'bcd'[j], f'PushBall: {fam} ($n={R["voe"][fam]["n"]}$)')
ax[1].set_ylabel(r"$d'$, violation vs lawful twin (symlog)"); h_, l_ = ax[1].get_legend_handles_labels(); fig.legend(h_, l_, loc='outside lower center', ncol=6)
savefig(fig, f'{FIG}/novel_counterfactual_voe.pdf')

# ============================================================ 3 PVE
rng = np.random.default_rng(0); rows = []
for _ in range(200):
    p = dict(mu=L.TRUE['mu'] * np.exp(rng.normal(0, .4)), kap=L.TRUE['kap'] * np.exp(rng.normal(0, .4)), rho=float(np.clip(L.TRUE['rho'] + rng.normal(0, .05), -.99, .99)))
    K = L.model_gain(p); rows.append((L.regret_exact(K), L.regret_identity(K), L.one_step_mse(p)))
rows = np.array(rows); iso = R['pve']['lq_iso_error']
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.55))
ax[0].loglog(rows[:, 1], rows[:, 0], 'o', color=RANDOM, mec=WORLD_MID, mew=0.4, ms=3, alpha=0.8); lim = [rows[:, 0].min() * 0.5, rows[:, 0].max() * 2]
ax[0].plot(lim, lim, color=WORLD, lw=LW_REF, ls='--'); ax[0].set_xlabel(r'tr$(\Sigma_{\hat K}\,\delta K^\top M\,\delta K)$'); ax[0].set_ylabel(r'exact regret $J(\hat K)-J(K^\star)$')
panel(ax[0], 'a', f'LQ identity: max error {R["pve"]["lq_identity"]["max_abs_err"]:.0e}')
ax[1].semilogy(rows[:, 2], rows[:, 0], 'o', color=RANDOM, mec=WORLD_MID, mew=0.4, ms=3, alpha=0.8, label='random models')
ax[1].semilogy([iso['mse_friction']], [iso['regret_friction']], '*', color=PLANTED, mec=WORLD, mew=0.5, ms=10, label='planted: friction error')
ax[1].semilogy([iso['mse_nuisance']], [1e-5], 'v', color=PLANTED, mec=WORLD, mew=0.5, ms=7, label='planted: nuisance error (regret 0)')
ax[1].set_xlabel('one-step prediction MSE'); ax[1].set_ylabel('regret (nuisance plotted at $10^{-5}$)'); panel(ax[1], 'b', 'equal error, different regret')
ax[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1)
for s in range(3):
    reg, pv, con = pva[f's{s}_trained_reg'], pva[f's{s}_trained_pve'], pva[f's{s}_trained_con']
    ok = reg > 1e-9
    ax[2].loglog(reg[ok & ~con], pv[ok & ~con], SEED_MK[s], color=SEEDS[s], ms=2.6, mew=0, alpha=0.8, label=f'seed {s}, no contact')
    ax[2].loglog(reg[ok & con], np.abs(pv[ok & con]) + 1e-9, 'x', color=SHIFT, ms=3, mew=0.6, alpha=0.6, label='wall contact on path' if s == 0 else None)
lim = [1e-5, 10]; ax[2].plot(lim, lim, color=WORLD, lw=LW_REF, ls='--'); ax[2].set_ylim(1e-5, 1e3)
ax[2].set_xlabel('PushBall regret (simulator)'); ax[2].set_ylabel(r'$\frac{1}{2}\delta u^\top H\delta u$ (FD Hessian)'); panel(ax[2], 'c', 'PushBall, 3 seeds')
ax[2].legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=0.6)
savefig(fig, f'{FIG}/novel_counterfactual_pve.pdf')

# ============================================================ 4 Shapley
sh = R['shapley']; PL = ['pos', 'vel', 'mu', 'dyn']; lab = dict(pos='position belief', vel='velocity belief', mu='friction belief', dyn='dynamics')
col = dict(pos=VAR['px'], vel=VAR['qx'], mu=VAR['mu'], dyn=TWIN)
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.55), gridspec_kw=dict(width_ratios=[0.8, 1.2, 1.2]))
lqs = sh['lq']; Pl = ['mu', 'kap', 'rho']
ax[0].bar(np.arange(3) - 0.2, [lqs['regret_share'][p] for p in Pl], 0.4, color=WORLD, label='Shapley share of regret')
ax[0].bar(np.arange(3) + 0.2, [lqs['mse_share'][p] for p in Pl], 0.4, color=RANDOM, hatch=RANDOM_HATCH, edgecolor='white', lw=0, label='share of one-step MSE')
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([r'$\mu$', r'$\kappa$', r'$\rho$ (nuisance)']); panel(ax[0], 'a', 'LQ oracle (exact)'); ax[0].legend(loc='upper right'); ax[0].set_ylim(0, 1.25)
for s in range(3):
    bot = 0; b2 = 0
    for p in PL:
        v = dec[s]['SH']['base']['phi'][p]; ax[1].bar(s, v, 0.6, bottom=bot, color=col[p], label=lab[p] if s == 0 else None); bot += v
        d = dec[s]['SH']['planted_x_bias']['delta_phi'][p]
        if d > 0: ax[1].bar(s + 3.6, d, 0.6, bottom=b2, color=col[p]); b2 += d
    dt = dec[s]['SH']['planted_x_bias']; ax[1].errorbar(s + 3.6, dt['delta_total'], yerr=err([dt['delta_total']], [dt['delta_total_ci95']]), fmt='none', ecolor=WORLD, **EB)
    ax[1].errorbar(s, dec[s]['SH']['base']['total'], yerr=err([dec[s]['SH']['base']['total']], [dec[s]['SH']['base']['total_ci95']]), fmt='none', ecolor=WORLD, **EB)
ax[1].set_xticks([0, 1, 2, 3.6, 4.6, 5.6]); ax[1].set_xticklabels(['s0', 's1', 's2', 's0', 's1', 's2'])
for xc, t in [(1, 'trained model:\nsplit of regret'), (4.6, r'+ planted $p_x$ bias:' + '\n' + r'added regret $\Delta\phi$')]:
    ax[1].text(xc, 0.137, t, ha='center', va='top', fontsize=7)
ax[1].axvline(2.8, color=GRID, lw=0.8)
ax[1].set_ylabel('regret (distance units)'); panel(ax[1], 'b', 'PushBall: who causes the regret')
ax[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, columnspacing=0.6); ax[1].set_ylim(0, 0.14)
keys = ['none', 'dyn', 'vel', 'vel,mu', 'dyn,vel', 'dyn,vel,mu']; vk = ['v_none', 'v_dyn', 'v_vel', 'v_mu_vel', 'v_dyn_vel', 'v_dyn_mu_vel']
for s in range(3):
    mv = [arr[s][k].mean() for k in vk]
    ci = [CC.boot_ci(lambda i, k=k: arr[s][k][i].mean(), len(arr[s][k]), np.random.default_rng(s), B=500) for k in vk]
    ax[2].errorbar(np.arange(6) + (s - 1) * 0.18, mv, yerr=err(mv, ci), fmt=SEED_MK[s], color=SEEDS[s], ms=MS, label=f'seed {s}', **EB)
ax[2].set_xticks(range(6)); ax[2].set_xticklabels(['none', '+dyn', '+vel', '+vel+$\\mu$', '+dyn+vel', '+dyn+vel+$\\mu$'], rotation=30, ha='right', rotation_mode='anchor')
ax[2].set_ylabel('regret after correcting'); panel(ax[2], 'c', 'dynamics fix helps only with belief fix'); ax[2].legend(loc='upper right')
savefig(fig, f'{FIG}/novel_counterfactual_shapley.pdf')

# ============================================================ 5 decision Jacobian
M, N = L.open_loop(20); lams = np.logspace(-1.5, 1.2, 9); sig = 3.0
g = torch.Generator().manual_seed(1); U = torch.randn(200000, 20, generator=g, dtype=torch.float64) * sig
Mt, Nt = torch.tensor(M), torch.tensor(N); s0 = torch.tensor([0.3, -0.5], dtype=torch.float64)
mc, es = [], []
for lam in lams:
    s_ = s0.clone().requires_grad_(True); Jc = torch.einsum('ni,ij,nj->n', U, Mt, U) + 2 * U @ (Nt @ s_)
    a, w = CC.mppi_mean(-Jc, U[:, :1], lam); mc.append(torch.autograd.grad(a[0], s_)[0].numpy()); es.append(float(CC.ess(w)))
mc = np.array(mc); lf = np.logspace(-2, 1.3, 100); cf = np.array([L.mppi_closed_form(M, N, l, sig) for l in lf])
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.65), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
CP, CV = VAR['px'], VAR['qx']
ax[0].semilogx(lf, cf[:, 0], color=CP, label=r'closed form, $\partial\bar a/\partial p$'); ax[0].semilogx(lf, cf[:, 1], color=CV, label=r'closed form, $\partial\bar a/\partial v$')
ok = np.array(es) >= 30
ax[0].semilogx(lams[ok], mc[ok, 0], 'o', color=CP, ms=3); ax[0].semilogx(lams[ok], mc[ok, 1], 'o', color=CV, ms=3)
ax[0].semilogx(lams[~ok], mc[~ok, 0], 'x', color=CP, ms=4); ax[0].semilogx(lams[~ok], mc[~ok, 1], 'x', color=CV, ms=4)
ax[0].plot([], [], 'o', color=WORLD_MID, ms=3, label=r'Monte Carlo, ESS$\geq 30$'); ax[0].plot([], [], 'x', color=WORLD_MID, ms=4, label=r'Monte Carlo, ESS$<30$')
ax[0].axhline(-L.K0[0, 0], color=CP, ls=':', lw=0.8); ax[0].axhline(-L.K0[0, 1], color=CV, ls=':', lw=0.8)
ax[0].set_xlabel(r'temperature $\lambda$'); ax[0].set_ylabel('decision Jacobian'); panel(ax[0], 'a', r'LQ oracle (dotted: $-K^\star$)')
ax[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1)
dj = R['decision_jacobian']['across']; nm = ['x', 'y', 'u', 'w', 'mu']; tl = ['$x$', '$y$', '$u$', '$w$', r'$\mu$']
for k, (tag, c, lb) in enumerate([('pathwise', WORLD, 'vs pathwise (autograd) world'), ('fd_1e-2', WORLD_MID, r'vs finite-difference world, $\epsilon=10^{-2}$'),
                                  ('fd_1e-3', RANDOM, r'vs finite-difference world, $\epsilon=10^{-3}$')]):
    m = [dj[tag][n]['median_ratio']['mean'] for n in nm]; ci = [dj[tag][n]['median_ratio']['ci95'] for n in nm]
    ax[1].bar(np.arange(5) + (k - 1) * 0.27, m, 0.27, color=c, yerr=err(m, ci), error_kw=EBK, label=lb)
ax[1].axhline(1, color=WORLD, ls='--', lw=LW_REF); ax[1].set_xticks(range(5)); ax[1].set_xticklabels(tl)
ax[1].set_ylabel(r'median $|\partial\bar a/\partial v|$: model / world'); panel(ax[1], 'b', 'PushBall, 3 seeds')
ax[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1)
# (c) dark fraction: horizontal bars, category names on the y axis. Error bars only where the results file has an interval
# (trained: 95% CI; 1-R^2: 95% CI); other bars are means of three seeds with the per-seed values as dots; random direction is exact.
per = dict(trained=[d['DJ']['dark_fraction_mean'] for d in dec], pm=[d['DJ']['planted_dark']['dark_measured'] for d in dec],
           pp=[d['DJ']['planted_dark']['dark_predicted'] for d in dec], un=[d['DJ']['untrained']['dark_fraction_mean'] for d in dec])
items = [('trained model', np.mean(per['trained']), dj['dark_fraction']['ci95'], per['trained'], MODEL, None),
         (r'$1-R^2$, natural directions', 1 - dj['natural_R2']['mean'], [1 - dj['natural_R2']['ci95'][1], 1 - dj['natural_R2']['ci95'][0]], None, MODEL_LIGHT, None),
         ('planted, measured', np.mean(per['pm']), None, per['pm'], PLANTED, None),
         ('planted, predicted', np.mean(per['pp']), None, per['pp'], PLANTED, '////'),
         ('untrained twin', np.mean(per['un']), None, per['un'], TWIN, None),
         ('random direction (exact)', 59 / 64, None, None, RANDOM, RANDOM_HATCH)]
yy = np.arange(len(items))[::-1]
for y_, (lb, v_, ci, ps, c, h) in zip(yy, items):
    ax[2].barh(y_, v_, 0.62, color=c, hatch=h, edgecolor='white' if h else c, lw=0)
    if ci is not None: ax[2].errorbar(v_, y_, xerr=[[v_ - ci[0]], [ci[1] - v_]], fmt='none', ecolor=WORLD, **EB)
    if ps is not None: ax[2].plot(ps, [y_] * len(ps), '.', color=WORLD, ms=3)
    ax[2].text(1.02, y_, f'{v_:.2f}', va='center', ha='left', fontsize=7)
ax[2].set_yticks(yy); ax[2].set_yticklabels([it[0] for it in items]); ax[2].set_xlim(0, 1.13); ax[2].set_xticks([0, 0.25, 0.5, 0.75, 1])
ax[2].set_xlabel('dark fraction (bar: 95% CI; dots: seeds)'); panel(ax[2], 'c', 'sensitivity outside the probe span')
savefig(fig, f'{FIG}/novel_counterfactual_jacobian.pdf')

# ============================================================ 6 contrastive
ct = R['contrastive']['across']; fig, ax = plt.subplots(1, 3, figsize=(W2, 2.4), gridspec_kw=dict(width_ratios=[0.95, 1, 1.15]))
# (a) compact table-like dot plot: every value printed, none hidden at zero
for s in range(3):
    t = dec[s]['CT']['trained']['vs_model_runner_up']
    v0, v1 = t['completeness_world_frac_gt_0p01_q256_nocontact'], t['completeness_world_frac_gt_0p01_q256_contact']
    y_ = 2 - s
    ax[0].plot([v0, v1], [y_, y_], '-', color=GRID, lw=2, zorder=0)
    ax[0].plot(v0, y_, 'o', color=MODEL, mfc='white', mew=1.0, ms=5, label='no contact on path' if s == 0 else None)
    ax[0].plot(v1, y_, 'o', color=SHIFT, ms=5, label='path crosses a contact' if s == 0 else None)
    ax[0].text(v0 - 0.012, y_ + 0.22, f'{v0:.3f}', ha='left', va='bottom', fontsize=7, color=MODEL)
    ax[0].text(v1, y_ + 0.22, f'{v1:.2f}', ha='center', va='bottom', fontsize=7, color=SHIFT)
ax[0].set_yticks([2, 1, 0]); ax[0].set_yticklabels(['seed 0', 'seed 1', 'seed 2']); ax[0].set_ylim(-0.6, 2.75); ax[0].set_xlim(-0.05, 0.8)
ax[0].set_xlabel(r'pairs with $|m-\sum_k$attr$_k|>0.01$'); panel(ax[0], 'a', 'world-side completeness')
ax[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=1)
for s in range(3):
    t = dec[s]['CT']['trained']['vs_model_runner_up']
    ax[1].errorbar([s - 0.15], [t['median_corr_right']], yerr=err([t['median_corr_right']], [t['median_corr_right_ci95']]), fmt='o', color=MODEL, ms=MS + 0.5, label='choice right' if s == 0 else None, **EB)
    ax[1].errorbar([s + 0.15], [t['median_corr_flipped']], yerr=err([t['median_corr_flipped']], [t['median_corr_flipped_ci95']]), fmt='s', color=SHIFT, ms=MS + 0.5, label='decided by model error' if s == 0 else None, **EB)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(['seed 0', 'seed 1', 'seed 2']); ax[1].set_ylim(-0.45, 1.05); ax[1].axhline(0, color=TWIN, lw=LW_REF)
ax[1].set_ylabel('median corr(attr$_{\\mathrm{model}}$, attr$_{\\mathrm{world}}$)'); panel(ax[1], 'b', 'plan A vs model runner-up')
ax[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=1)
ax[2].plot(range(10), ct['vs_model_runner_up']['err_by_step'], 'o-', color=MODEL, ms=3, label='trained: A vs runner-up')
ax[2].plot(range(10), ct['vs_world_best']['err_by_step'], 's--', color=MODEL_LIGHT, ms=3, label='trained: A vs world best')
pl = np.mean([d['CT']['planted_step3_error']['vs_model_runner_up']['err_by_step'] for d in dec], 0)
ax[2].plot(range(10), pl, '^-', color=PLANTED, ms=3, label='planted error on step 3')
ax[2].set_xlabel('plan step $k$'); ax[2].set_ylabel(r'mean $|e_k|$'); panel(ax[2], 'c', 'where the model error sits'); ax[2].legend(loc='upper right')
savefig(fig, f'{FIG}/novel_counterfactual_contrastive.pdf')
print('figures done')
