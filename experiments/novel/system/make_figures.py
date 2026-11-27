import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'paper_v4'))
sys.path.insert(0, os.path.join(PAPER, 'tools'))
from style import *          # unified figure style and semantic palette (paper_v4/tools/style.py)
from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
P = os.path.normpath(os.path.join(HERE, '..', '..', 'out', 'novel_system_parts')); FIG = os.path.join(PAPER, 'figures')
for f in ['realization_raw.npz', 'realization.json', 'frequency.json', 'conservation.json', 'oracle.json']: print('  source:', os.path.join(P, f))
rz = np.load(f'{P}/realization_raw.npz'); RJ = json.load(open(f'{P}/realization.json'))
FJ = json.load(open(f'{P}/frequency.json')); CJ = json.load(open(f'{P}/conservation.json'))
DT = 0.1

# ---------------- Figure 1: realization ----------------
fig, ax = plt.subplots(1, 3, figsize=(width(1.0), 2.6))
# (a) Hankel singular values
for s in range(3):
    sv = [RJ['models'][f'trained_s{s}|test'][f'hsv{i}'] for i in range(1, 7)]
    v = np.array([x[0] for x in sv]); lo = np.array([x[1] for x in sv]); hi = np.array([x[2] for x in sv])
    ax[0].errorbar(np.arange(1, 7) + 0.08 * (s - 1), v, yerr=[v - lo, hi - v], fmt=SEED_MK[s] + '-', ms=3, color=SEEDS[s], lw=0.9, label=f'model, seed {s}', **EB)
svu = np.array([RJ['models']['untrained_s0|test'][f'hsv{i}'][0] for i in range(1, 7)])
ax[0].plot(np.arange(1, 7), svu, 'v:', ms=3, color=TWIN, lw=0.9, label='untrained twin')
w = RJ['simulators']['world|test']; svw = [1, 1, w['hsv3'][0], w['hsv3'][0], 1e-12, 1e-12]
ax[0].plot(np.arange(1, 5), svw[:4], 'D-', ms=3, color=WORLD, lw=1.0, label='world')
ax[0].set_yscale('log'); ax[0].set_ylim(5e-4, 1.5); ax[0].set_xlabel('index $i$'); ax[0].set_ylabel(r'$\sigma_i/\sigma_1$ (Hankel)')
panel(ax[0], 'a', 'imagined order'); ax[0].legend(loc='lower left')
# (b) per-axis gain vs world: pooled density (hexbin, 3 seeds) and each seed's median with its interquartile range
gx = np.concatenate([np.exp(rz[f'trained_s{s}|test|log_x_over_true']) for s in range(3)])
gy = np.concatenate([np.exp(rz[f'trained_s{s}|test|log_y_over_true']) for s in range(3)])
hb = ax[1].hexbin(gx, gy, gridsize=22, extent=(0.5, 1.5, 0.5, 1.5), cmap='Blues', mincnt=1, linewidths=0.2, edgecolors='white')
for s in range(3):
    lx = np.exp(rz[f'trained_s{s}|test|log_x_over_true']); ly = np.exp(rz[f'trained_s{s}|test|log_y_over_true'])
    mx, my = np.median(lx), np.median(ly); qx = np.percentile(lx, [25, 75]); qy = np.percentile(ly, [25, 75])
    ax[1].errorbar(mx, my, xerr=[[mx - qx[0]], [qx[1] - mx]], yerr=[[my - qy[0]], [qy[1] - my]], fmt=SEED_MK[s], color=SEEDS[s] if s != 1 else MODEL_DARK,
                   mec='white', mew=0.5, ms=MS + 1, **EB)
ax[1].plot([0.5, 1.5], [0.5, 1.5], color=TWIN, lw=LW_REF, ls='--'); ax[1].plot([1], [1], 'D', color=WORLD, ms=4.5, mec='white', mew=0.5)
ax[1].text(1.03, 0.97, 'world', fontsize=7, va='top', color=WORLD)
cb = fig.colorbar(hb, ax=ax[1], fraction=0.045, pad=0.02, ticks=[1, 5, 10]); cb.ax.tick_params(labelsize=7); cb.outline.set_linewidth(0.4)
ax[1].set_xlim(0.5, 1.5); ax[1].set_ylim(0.5, 1.5); ax[1].set_aspect('equal')
ax[1].set_xlabel(r'$x$-push response / world'); ax[1].set_ylabel(r'$y$-push response / world'); panel(ax[1], 'b', 'per-axis gain (shade: episodes)')
# (c) free vs forced friction
for s in range(3):
    for sp, filled in (('test', True), ('heldout', False)):
        S_ = RJ['models'][f'trained_s{s}|{sp}']
        ax[2].errorbar(S_['mu_free'][0], S_['mu_forced'][0], xerr=[[S_['mu_free'][0] - S_['mu_free'][1]], [S_['mu_free'][2] - S_['mu_free'][0]]],
                       yerr=[[S_['mu_forced'][0] - S_['mu_forced'][1]], [S_['mu_forced'][2] - S_['mu_forced'][0]]], fmt=SEED_MK[s], ms=MS + 0.5, color=SEEDS[s],
                       mfc=SEEDS[s] if filled else 'white', **EB)
for sp, filled in (('test', True), ('heldout', False)):
    m = RJ['simulators'][f'world|{sp}']['mu_true'][0]; ax[2].plot(m, m, '*', color=WORLD, ms=7, mfc=WORLD if filled else 'white', mew=0.8)
ax[2].plot([0, 3.5], [0, 3.5], color=TWIN, lw=LW_REF, ls='--')
ax[2].set_xlim(0, 3.3); ax[2].set_ylim(0, 3.3); ax[2].set_xlabel(r'$\hat\mu_{\rm free}$ (coasting pole)'); ax[2].set_ylabel(r'$\hat\mu_{\rm forced}$ (push pole)')
panel(ax[2], 'c', 'free vs forced friction')
ax[2].legend(handles=[Line2D([], [], marker='o', ls='', color=MODEL, label='in range (filled)'), Line2D([], [], marker='o', ls='', color=MODEL, mfc='white', label='held out (open)'),
                      Line2D([], [], marker='*', ls='', color=WORLD, ms=7, label='world')], loc='lower right')
savefig(fig, f'{FIG}/novel_system_realization.pdf')

# ---------------- Figure 2: frequency response ----------------
om = np.array(FJ['omegas']); phi = np.array(FJ['phi_ar1_normalised'])
fig, ax = plt.subplots(1, 3, figsize=(width(1.0), 2.5))
def curve(name, key):
    d = FJ['models'][name]; v = np.array([d[str(w)][key][0] for w in om]); lo = np.array([d[str(w)][key][1] for w in om]); hi = np.array([d[str(w)][key][2] for w in om])
    return v, lo, hi
for s in range(3):
    for j, key in enumerate(['gain_ratio', 'phase_err']):
        v, lo, hi = curve(f'trained_s{s}', key)
        ax[j].plot(om, v, SEED_MK[s] + '-', color=SEEDS[s], ms=3, lw=1.0, label=f'model, seed {s} (AR(1) pushes)'); ax[j].fill_between(om, lo, hi, color=SEEDS[s], alpha=BAND * 0.8, lw=0)
if 'white_s0' in FJ['models']:
    for j, key in enumerate(['gain_ratio', 'phase_err']):
        v, lo, hi = curve('white_s0', key); ax[j].plot(om, v, 'D--', color=ALT, ms=3, lw=1.0, label='retrained on white-noise pushes'); ax[j].fill_between(om, lo, hi, color=ALT, alpha=BAND, lw=0)
refline(ax[0], y=1); refline(ax[1], y=0)
for a in ax:
    a.set_xscale('log'); a.set_xlabel(r'$\omega$ (rad/step)')
    a.xaxis.set_major_locator(FixedLocator([0.15, 0.3, 0.6, 1.0, 3.0])); a.xaxis.set_major_formatter(FixedFormatter(['0.15', '0.3', '0.6', '1', '3']))
    a.xaxis.set_minor_formatter(NullFormatter())
ax[0].set_ylabel(r'$|\hat H_{\rm model}/\hat H_{\rm world}|$'); panel(ax[0], 'a', 'gain ratio (world = 1)')
ax[1].set_ylabel('phase error (rad)'); panel(ax[1], 'b', 'phase error (world = 0)')
for s in range(3):
    v, lo, hi = curve(f'trained_s{s}', 'log_err'); ax[2].plot(om, v, SEED_MK[s] + '-', color=SEEDS[s], ms=3, lw=1.0)
if 'white_s0' in FJ['models']:
    v, lo, hi = curve('white_s0', 'log_err'); ax[2].plot(om, v, 'D--', color=ALT, ms=3, lw=1.0)
ax2 = ax[2].twinx(); ax2.plot(om, phi, color=WORLD_MID, lw=1.0, ls=':'); ax2.set_yscale('log')
ax2.set_ylabel(r'push spectrum $\Phi_a(\omega)/\Phi_a(0)$, dotted', color=WORLD_MID)
ax2.spines['right'].set_visible(True); ax2.spines['right'].set_color(WORLD_MID); ax2.tick_params(axis='y', colors=WORLD_MID, labelsize=7)
ax[2].set_ylabel(r'$|\log(\hat H_{\rm model}/\hat H_{\rm world})|$'); panel(ax[2], 'c', 'error vs excitation')
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncol=4)
savefig(fig, f'{FIG}/novel_system_frequency.pdf')

# ---------------- Figure 3: conservation ----------------
H = [1, 3, 5, 10, 15, 20, 25, 30, 35]
fig, ax = plt.subplots(1, 2, figsize=(width(0.8), 2.6))
def hc(d):
    v = np.array([d[f'ratio_k{h}'][0] for h in H]); lo = np.array([d[f'ratio_k{h}'][1] for h in H]); hi = np.array([d[f'ratio_k{h}'][2] for h in H]); return v, lo, hi
v, lo, hi = hc(CJ['simulators']['world']); ax[0].plot(H, v, 'D-', color=WORLD, ms=3, lw=1.0, label='world')
v, lo, hi = hc(CJ['simulators']['stops_after_16']); ax[0].plot(H, v, 'x--', color=PLANTED, ms=4, lw=1.0, label='planted: stops at 16')
for s in range(3):
    v, lo, hi = hc(CJ['models'][f'trained_s{s}']); ax[0].plot(H, v, SEED_MK[s] + '-', color=SEEDS[s], ms=3, lw=1.0, label=f'model, seed {s} (span 16)'); ax[0].fill_between(H, lo, hi, color=SEEDS[s], alpha=BAND * 0.8, lw=0)
if 'span40_s0' in CJ['models']:
    v, lo, hi = hc(CJ['models']['span40_s0']); ax[0].plot(H, v, 'D--', color=ALT, ms=3, lw=1.0, label='span-40 retrain'); ax[0].fill_between(H, lo, hi, color=ALT, alpha=BAND, lw=0)
ax[0].axvspan(16, 36, color=GRID, alpha=0.6, lw=0)
ax[0].text(26, ax[0].get_ylim()[1], 'beyond training span', fontsize=7, color=WORLD_MID, ha='center', va='top')
ax[0].set_xlabel('imagined step $k$'); ax[0].set_ylabel(r'median $|v_{k+1}|/|v_k|$'); panel(ax[0], 'a', 'dissipation by horizon')
# (b) least-dissipated energy decay per window (pooled velocity map)
wins = ['w1_10', 'w10_20', 'w20_30', 'w30_40']; xs = np.arange(4)
def wc(d):
    e = np.array([d['pooled'][w].get('eig2', [np.nan])[0] for w in wins])
    ci = np.array([d['pooled'][w].get('eig2_max_ci', [np.nan, np.nan]) for w in wins]); return e, ci
for k_, (nm, col, mk, src) in enumerate([('world', WORLD, 'D', 'simulators'), ('trained_s0', SEEDS[0], SEED_MK[0], 'models'), ('trained_s1', SEEDS[1], SEED_MK[1], 'models'),
                                         ('trained_s2', SEEDS[2], SEED_MK[2], 'models'), ('span40_s0', ALT, 'D', 'models')]):
    if nm not in CJ[src]: continue
    e, ci = wc(CJ[src][nm]); ax[1].errorbar(xs + 0.07 * (k_ - 2), e, yerr=[e - ci[:, 0], ci[:, 1] - e], fmt=mk + ('--' if nm == 'span40_s0' else '-'), color=col, ms=3, lw=0.9, **EB)
refline(ax[1], y=1, color=TWIN); ax[1].set_xticks(xs); ax[1].set_xticklabels(['1-9', '10-19', '20-29', '30-39'])
ax[1].set_xlabel('window of imagined steps'); ax[1].set_ylabel(r'$\max|\lambda(\hat A_{\rm vel})|^2$'); panel(ax[1], 'b', 'least-dissipated mode')
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncol=3)
savefig(fig, f'{FIG}/novel_system_conservation.pdf')
print('figures written')

# ---------------- Figure 4: oracle checks and controls for all three methods ----------------
sys.path.insert(0, os.path.join(PAPER, 'code', 'wmi_audit'))
from wmi_audit import oracle as O
from wmi_audit.novel import system_realization as R, system_frequency as Fr, system_conservation as Cn
OJ = json.load(open(f'{P}/oracle.json')); h = O.H_STEP; Bv = O.B_of(); Cv = O.C_OBS
figdata = {}
fig, ax = plt.subplots(2, 3, figsize=(width(1.0), 4.8))
# (a) Ho-Kalman poles vs true poles, spring-ball, three frictions (oracle: grey ramp)
th = np.linspace(0, np.pi / 2, 100); a = ax[0, 0]
a.plot(np.cos(th), np.sin(th), color=TWIN, lw=0.5, ls=':')
cols = {0.5: RAMP[0], 1.0: RAMP[1], 2.0: RAMP[2]}; figdata['poles'] = {}
for mu_m, c in cols.items():
    A = O.A_of(mu_m); lt = np.linalg.eigvals(A); lh = R.poles(R.markov_lti(A, Bv, Cv, 24), 2)
    a.plot(lt.real, lt.imag, 'o', mfc='none', color=c, ms=7, mew=1.0, label=rf'true, $\mu={mu_m:g}$'); a.plot(lh.real, lh.imag, 'x', color=MODEL, ms=5, mew=1.0)
    figdata['poles'][str(mu_m)] = dict(true=[str(x) for x in lt], ho_kalman=[str(x) for x in lh])
a.plot([], [], 'x', color=MODEL, ms=5, label='Ho--Kalman on $G_k$')
a.set_xlim(0.85, 1.0); a.set_ylim(-0.11, 0.11); a.axhline(0, color=TWIN, lw=0.4)
a.set_xlabel(r'Re $\lambda$'); a.set_ylabel(r'Im $\lambda$'); panel(a, 'a', 'realization: poles (oracle)'); a.legend(loc='lower left')
# (b) realization controls on PushBall: recovered / planted ratios (horizontal bars, labels readable)
a = ax[0, 1]; S = RJ['simulators']
labels = ['world, forced', 'world, free', '2-physics, forced', '2-physics, free', 'half friction, forced', 'lesion (3 seeds)']
vals = [S['world|test']['mu_forced_over_true'][0], S['world|test']['mu_free_over_true'][0],
        S['planted_two_physics|test']['mu_forced_over_true'][0], S['planted_two_physics|test']['mu_free_over_true'][0],
        S['planted_wrong_friction|test']['mu_forced_over_true'][0], RJ['across_seeds']['lesion_ratio|test'][0]]
targets = [1, 1, 2, 1, 0.5, 0.8]
yy = np.arange(6)[::-1]
a.barh(yy, vals, 0.62, color=[WORLD, WORLD, PLANTED, PLANTED, PLANTED, PLANTED], hatch=[None, None, None, None, None, '////'], edgecolor='white', lw=0)
a.scatter(targets, yy, marker='|', s=160, color=SHIFT, linewidths=1.6, zorder=3, label='planted value')
a.set_yticks(yy); a.set_yticklabels(labels); a.set_xlabel(r'recovered $\hat\mu/\mu$ or gain ratio')
panel(a, 'b', 'realization: controls'); a.legend(loc='lower right'); a.set_xlim(0, 2.3)
figdata['realization_controls'] = dict(zip([l.replace('\n', ' ') for l in labels], vals))
# (c) frequency response: exact |H| and estimator, spring-ball mu=1 and mu=2
a = ax[0, 2]; w = np.logspace(np.log10(0.05), np.log10(3.1), 200)
for mu_m, c in [(1.0, RAMP[1]), (2.0, RAMP[2])]:
    A = O.A_of(mu_m); Hx = np.array([abs(Fr.frf_lti_exact(A, Bv, Cv, x) * (1 - np.exp(-1j * x))) for x in w])
    a.plot(w, Hx, color=c, lw=1.1, label=rf'exact, $\mu={mu_m:g}$')
    fv = np.diff(np.concatenate([[0], R.markov_lti(A, Bv, Cv, 800)[:, 0, 0]]))
    pts = [0.1, 0.2, 0.3, 0.6, 1.0, 2.0, 3.0]; est = [abs(Fr.frf_window_lti(fv, x, 0.3, 400, 300)) for x in pts]
    a.plot(pts, est, 'o', mfc='none', color=MODEL, ms=4.5, mew=0.9)
    figdata.setdefault('frf_oracle', {})[str(mu_m)] = dict(omega=pts, estimator=est)
a.plot([], [], 'o', mfc='none', color=MODEL, ms=4.5, label='estimator (long window)')
a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel(r'$\omega$ (rad/step)'); a.set_ylabel(r'$|H(e^{i\omega})|$ (displacement)')
panel(a, 'c', 'frequency: estimator (oracle)'); a.legend(loc='lower left')
# (d) Ljung prediction, exact: FIR(4) relative error under AR(1) vs white input
a = ax[1, 0]; g0 = Fr.pushball_velocity_markov(1.3, 300) / 0.01; ww = np.linspace(0.05, np.pi, 150)
for rho, c, ls, lab in [(0.9, WORLD, '-', 'AR(1) input, $\\rho=0.9$'), (0.0, WORLD_MID, '--', 'white input')]:
    thc = Fr.fir_limit_fit(g0, 4, rho)
    rel = [abs(Fr.frf_lti_dtft(thc, x) / Fr.frf_lti_dtft(g0, x) - 1) for x in ww]; a.plot(ww, rel, color=c, ls=ls, lw=1.1, label=lab)
    tt = OJ['m2_ljung'][str(rho)]['theta_time_domain']; pts = [0.15, 0.3, 1.0, 2.2, 3.0]
    a.plot(pts, [abs(Fr.frf_lti_dtft(np.array(tt), x) / Fr.frf_lti_dtft(g0, x) - 1) for x in pts], 'o', mfc='none', color=MODEL, ms=4.5, mew=0.9)
a.plot([], [], 'o', mfc='none', color=MODEL, ms=4.5, label='least squares, $N=2\\times10^5$')
a2 = a.twinx(); a2.plot(ww, Fr.ar1_spectrum(ww, 0.9), color=TWIN, ls=':', lw=1.0); a2.set_yscale('log')
a2.set_ylabel(r'$\Phi_a/\Phi_a(0)$, AR(1) (dotted)', color=WORLD_MID); a2.spines['right'].set_visible(True); a2.spines['right'].set_color(WORLD_MID)
a2.tick_params(axis='y', colors=WORLD_MID, labelsize=7)
a.set_yscale('log'); a.yaxis.set_minor_formatter(NullFormatter()); a.set_xlabel(r'$\omega$ (rad/step)'); a.set_ylabel(r'$|G_\theta/G_0-1|$ (FIR(4) fit)')
panel(a, 'd', 'frequency: Ljung prediction (oracle)'); a.legend(loc='center right')
# (e) conservation oracle: |lambda|^2 and smallest singular value of L_A vs model friction
a = ax[1, 1]; mus = np.linspace(0, 1.5, 31); e2 = []; msv = []
for m_ in mus:
    A = O.A_of(m_); e2.append(np.abs(np.linalg.eigvals(A)).max() ** 2); msv.append(Cn.conserved_quadratics(A)[1][0])
a.plot(mus, 1 - mus * h, color=RANDOM, lw=3.0, label=r'theory $1-\hat\mu h$')
a.plot(mus, e2, color=WORLD, lw=1.1, label=r'measured $|\lambda|^2$')
a.plot(mus, msv, color=MODEL, lw=1.1, ls='--', label=r'smallest s.v. of $\mathcal{L}_A$')
a.plot([0], [msv[0]], 'o', color=MODEL, ms=4); a.annotate('one conserved form\n(shadow energy)', (0, 0.0), xytext=(0.3, 0.2), fontsize=7, arrowprops=dict(arrowstyle='->', lw=0.5))
a.set_xlabel(r'model friction $\hat\mu$'); panel(a, 'e', 'conservation: oracle'); a.set_ylim(-0.05, 1.25); a.legend(loc='upper right')
figdata['conservation_oracle'] = dict(mu=mus.tolist(), eig2=e2, min_sv=msv)
# (f) conservation controls on PushBall
a = ax[1, 2]; Hh = [1, 3, 5, 10, 15, 20, 25, 30, 35]
for nm, c, mk, ls, lab in [('world', WORLD, 'D', '-', 'world'), ('undamped', PLANTED, 's', '-', 'undamped (planted)'), ('half_friction', PLANTED_DARK, '^', '--', 'half friction (planted)'),
                           ('stops_after_16', PLANTED_LIGHT, 'x', '-.', 'stops at 16 (planted)')]:
    v = [CJ['simulators'][nm][f'ratio_k{k}'][0] for k in Hh]; a.plot(Hh, v, mk + ls, color=c, ms=3.5, lw=1.0, label=lab)
for s in range(3):
    v = [CJ['models'][f'untrained_s{s}'][f'ratio_k{k}'][0] for k in Hh]; a.plot(Hh, v, 'v:', color=TWIN, ms=3, lw=0.9, label='untrained twins' if s == 0 else None)
a.set_xlabel('imagined step $k$'); a.set_ylabel(r'median $|v_{k+1}|/|v_k|$'); panel(a, 'f', 'conservation: controls'); a.set_ylim(0.3, 1.05); a.legend(loc='lower right')
savefig(fig, f'{FIG}/novel_system_oracle.pdf')
json.dump(figdata, open(f'{P}/figdata_oracle.json', 'w'), indent=1, default=float)
print('oracle figure written')
