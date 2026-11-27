"""Figures for sections_new/novel_system.tex (paper style: paper_v4/tools/style.py)."""
import sys, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
# NeurIPS-look style (coordinator instruction): Times-like serif + STIX math, vector PDF, text >= 7 pt,
# Okabe-Ito colour-blind-safe palette. Replace by tools/figs_v5 style when the design agent publishes it.
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Liberation Serif'],
                     'mathtext.fontset': 'stix', 'axes.formatter.use_mathtext': True, 'font.size': 8, 'axes.labelsize': 8,
                     'axes.titlesize': 8.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'axes.linewidth': 0.6,
                     'lines.linewidth': 1.2, 'legend.frameon': False, 'axes.unicode_minus': False})
ENC, HEAD, ORANGE = '#0072B2', '#CC79A7', '#E69F00'      # seeds 0, 1, 2
TRUE = '#000000'; IMG = '#D55E00'; GREY = '#7F7F7F'; SKY = '#56B4E9'; GREEN = '#009E73'
import numpy as np
P = 'experiments/out/novel_system_parts'; FIG = 'paper/figures'
SEEDC = [ENC, HEAD, ORANGE]
rz = np.load(f'{P}/realization_raw.npz'); RJ = json.load(open(f'{P}/realization.json'))
FJ = json.load(open(f'{P}/frequency.json')); CJ = json.load(open(f'{P}/conservation.json'))
DT = 0.1

# ---------------- Figure 1: realization ----------------
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
K = 12; k = np.arange(1, K + 1)
mu = rz['trained_s0|test|mu_true']
# (a) Hankel singular values
for s in range(3):
    sv = [RJ['models'][f'trained_s{s}|test'][f'hsv{i}'] for i in range(1, 7)]
    v = np.array([x[0] for x in sv]); lo = np.array([x[1] for x in sv]); hi = np.array([x[2] for x in sv])
    ax[0].errorbar(np.arange(1, 7) + 0.08 * (s - 1), v, yerr=[v - lo, hi - v], fmt='o-', ms=2.5, color=SEEDC[s], lw=0.8, label=f'seed {s}')
svu = np.array([RJ['models']['untrained_s0|test'][f'hsv{i}'][0] for i in range(1, 7)])
ax[0].plot(np.arange(1, 7), svu, 's:', ms=2.5, color=GREY, lw=0.8, label='untrained')
w = RJ['simulators']['world|test']; svw = [1, 1, w['hsv3'][0], w['hsv3'][0], 1e-12, 1e-12]
ax[0].plot(np.arange(1, 5), svw[:4], 'D-', ms=3, color=TRUE, lw=1.0, label='world')
ax[0].set_yscale('log'); ax[0].set_ylim(5e-4, 1.5); ax[0].set_xlabel('index $i$'); ax[0].set_ylabel(r'$\sigma_i/\sigma_1$ (Hankel)')
ax[0].set_title('(a) imagined order', fontsize=8.5); ax[0].legend(loc='lower left', fontsize=7)
# (b) first-step gain and per-axis gain vs world
for s in range(3):
    lx = rz[f'trained_s{s}|test|log_x_over_true']; ly = rz[f'trained_s{s}|test|log_y_over_true']
    ax[1].scatter(np.exp(lx), np.exp(ly), s=3, color=SEEDC[s], alpha=0.5, lw=0)
ax[1].plot([0.5, 1.5], [0.5, 1.5], color=GREY, lw=0.6, ls='--'); ax[1].plot([1], [1], 'D', color=TRUE, ms=4)
ax[1].set_xlim(0.5, 1.5); ax[1].set_ylim(0.5, 1.5)
ax[1].set_xlabel(r'$x$-push response / world'); ax[1].set_ylabel(r'$y$-push response / world'); ax[1].set_title('(b) per-axis gain', fontsize=8.5)
# (c) free vs forced friction
for s in range(3):
    for sp, mk in (('test', 'o'), ('heldout', '^')):
        S = RJ['models'][f'trained_s{s}|{sp}']
        ax[2].errorbar(S['mu_free'][0], S['mu_forced'][0], xerr=[[S['mu_free'][0] - S['mu_free'][1]], [S['mu_free'][2] - S['mu_free'][0]]],
                       yerr=[[S['mu_forced'][0] - S['mu_forced'][1]], [S['mu_forced'][2] - S['mu_forced'][0]]], fmt=mk, ms=3.5, color=SEEDC[s], lw=0.7)
for sp, mk in (('test', 'o'), ('heldout', '^')):
    m = RJ['simulators'][f'world|{sp}']['mu_true'][0]; ax[2].plot(m, m, mk, color=TRUE, ms=5, mfc='none')
ax[2].plot([0, 3.5], [0, 3.5], color=GREY, lw=0.6, ls='--')
ax[2].set_xlim(0, 3.3); ax[2].set_ylim(0, 3.3); ax[2].set_xlabel(r'$\hat\mu_{\rm free}$ (coasting pole)'); ax[2].set_ylabel(r'$\hat\mu_{\rm forced}$ (push pole)')
ax[2].set_title('(c) free vs forced', fontsize=8.5)
ax[2].text(0.15, 3.0, r'$\circ$ in range, $\triangle$ held out;' + '\nopen = world', fontsize=7)
fig.tight_layout(); fig.savefig(f'{FIG}/novel_system_realization.pdf'); plt.close(fig)

# ---------------- Figure 2: frequency response ----------------
om = np.array(FJ['omegas']); phi = np.array(FJ['phi_ar1_normalised'])
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
def curve(name, key):
    d = FJ['models'][name]; v = np.array([d[str(w)][key][0] for w in om]); lo = np.array([d[str(w)][key][1] for w in om]); hi = np.array([d[str(w)][key][2] for w in om])
    return v, lo, hi
for s in range(3):
    for j, key in enumerate(['gain_ratio', 'phase_err']):
        v, lo, hi = curve(f'trained_s{s}', key)
        ax[j].plot(om, v, 'o-', color=SEEDC[s], ms=2.5, lw=0.9, label=f'AR(1) seed {s}'); ax[j].fill_between(om, lo, hi, color=SEEDC[s], alpha=0.15, lw=0)
if 'white_s0' in FJ['models']:
    for j, key in enumerate(['gain_ratio', 'phase_err']):
        v, lo, hi = curve('white_s0', key); ax[j].plot(om, v, 's--', color=IMG, ms=2.5, lw=0.9, label='white-noise seed'); ax[j].fill_between(om, lo, hi, color=IMG, alpha=0.15, lw=0)
ax[0].axhline(1, color=TRUE, lw=0.8); ax[1].axhline(0, color=TRUE, lw=0.8)
from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
for a in ax:
    a.set_xscale('log'); a.set_xlabel(r'$\omega$ (rad/step)')
    a.xaxis.set_major_locator(FixedLocator([0.15, 0.3, 0.6, 1.0, 3.0])); a.xaxis.set_major_formatter(FixedFormatter(['0.15', '0.3', '0.6', '1', '3']))
    a.xaxis.set_minor_formatter(NullFormatter())
ax[0].set_ylabel(r'$|\hat H_{\rm model}/\hat H_{\rm world}|$'); ax[0].set_title('(a) gain ratio', fontsize=8.5); ax[0].legend(fontsize=7, loc='lower left')
ax[1].set_ylabel('phase error (rad)'); ax[1].set_title('(b) phase error', fontsize=8.5)
for s in range(3):
    v, lo, hi = curve(f'trained_s{s}', 'log_err'); ax[2].plot(om, v, 'o-', color=SEEDC[s], ms=2.5, lw=0.9)
if 'white_s0' in FJ['models']:
    v, lo, hi = curve('white_s0', 'log_err'); ax[2].plot(om, v, 's--', color=IMG, ms=2.5, lw=0.9)
ax2 = ax[2].twinx(); ax2.plot(om, phi, color=GREY, lw=0.8, ls=':'); ax2.set_yscale('log'); ax2.set_ylabel(r'$\Phi_a(\omega)/\Phi_a(0)$ (AR(1), dotted)', fontsize=7, color=GREY)
ax2.spines['right'].set_visible(True); ax2.tick_params(labelsize=7)
ax[2].set_ylabel(r'$|\log(\hat H_{\rm model}/\hat H_{\rm world})|$'); ax[2].set_title('(c) error vs excitation', fontsize=8.5)
fig.tight_layout(); fig.savefig(f'{FIG}/novel_system_frequency.pdf'); plt.close(fig)

# ---------------- Figure 3: conservation ----------------
H = [1, 3, 5, 10, 15, 20, 25, 30, 35]
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.5))
def hc(d):
    v = np.array([d[f'ratio_k{h}'][0] for h in H]); lo = np.array([d[f'ratio_k{h}'][1] for h in H]); hi = np.array([d[f'ratio_k{h}'][2] for h in H]); return v, lo, hi
v, lo, hi = hc(CJ['simulators']['world']); ax[0].plot(H, v, 'D-', color=TRUE, ms=3, lw=1.0, label='world')
v, lo, hi = hc(CJ['simulators']['stops_after_16']); ax[0].plot(H, v, 'x:', color=GREY, ms=3, lw=0.8, label='planted: stops at 16')
for s in range(3):
    v, lo, hi = hc(CJ['models'][f'trained_s{s}']); ax[0].plot(H, v, 'o-', color=SEEDC[s], ms=2.5, lw=0.9, label=f'seed {s} (span 16)'); ax[0].fill_between(H, lo, hi, color=SEEDC[s], alpha=0.15, lw=0)
if 'span40_s0' in CJ['models']:
    v, lo, hi = hc(CJ['models']['span40_s0']); ax[0].plot(H, v, 's--', color=IMG, ms=2.5, lw=0.9, label='span-40 retrain'); ax[0].fill_between(H, lo, hi, color=IMG, alpha=0.15, lw=0)
ax[0].axvspan(16, 36, color=GREY, alpha=0.07, lw=0)
ax[0].set_xlabel('imagined step $k$'); ax[0].set_ylabel(r'median $|v_{k+1}|/|v_k|$'); ax[0].set_title('(a) dissipation by horizon', fontsize=8.5); ax[0].legend(fontsize=7, loc='lower right')
# (b) least-dissipated energy decay per window (pooled velocity map)
wins = ['w1_10', 'w10_20', 'w20_30', 'w30_40']; xs = np.arange(4)
def wc(d):
    e = np.array([d['pooled'][w].get('eig2', [np.nan])[0] for w in wins])
    ci = np.array([d['pooled'][w].get('eig2_max_ci', [np.nan, np.nan]) for w in wins]); return e, ci
for nm, col, mk, src in [('world', TRUE, 'D', 'simulators'), ('trained_s0', SEEDC[0], 'o', 'models'), ('trained_s1', SEEDC[1], 'o', 'models'),
                         ('trained_s2', SEEDC[2], 'o', 'models'), ('span40_s0', IMG, 's', 'models')]:
    if nm not in CJ[src]: continue
    e, ci = wc(CJ[src][nm]); ax[1].errorbar(xs + 0.06 * (len(nm) % 5 - 2), e, yerr=[e - ci[:, 0], ci[:, 1] - e], fmt=mk + '-', color=col, ms=3, lw=0.8)
ax[1].axhline(1, color=GREY, lw=0.6, ls='--'); ax[1].set_xticks(xs); ax[1].set_xticklabels(['1-9', '10-19', '20-29', '30-39'])
ax[1].set_xlabel('window of imagined steps'); ax[1].set_ylabel(r'$\max|\lambda(\hat A_{\rm vel})|^2$'); ax[1].set_title('(b) least-dissipated mode', fontsize=8.5)
fig.tight_layout(); fig.savefig(f'{FIG}/novel_system_conservation.pdf'); plt.close(fig)
print('figures written')

# ---------------- Figure 4: oracle checks and controls for all three methods ----------------
sys.path.insert(0, 'wmi_audit')
from wmi_audit import oracle as O
from wmi_audit.novel import system_realization as R, system_frequency as Fr, system_conservation as Cn
OJ = json.load(open(f'{P}/oracle.json')); h = O.H_STEP; Bv = O.B_of(); Cv = O.C_OBS
figdata = {}
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.6))
# (a) Ho-Kalman poles vs true poles, spring-ball, three frictions + the 5-D junk-mode model
th = np.linspace(0, np.pi / 2, 100); a = ax[0, 0]
a.plot(np.cos(th), np.sin(th), color=GREY, lw=0.5, ls=':')
cols = {0.5: ENC, 1.0: ORANGE, 2.0: HEAD}; figdata['poles'] = {}
for mu_m, c in cols.items():
    A = O.A_of(mu_m); lt = np.linalg.eigvals(A); lh = R.poles(R.markov_lti(A, Bv, Cv, 24), 2)
    a.plot(lt.real, lt.imag, 'o', mfc='none', color=c, ms=7, label=rf'true, $\mu={mu_m:g}$'); a.plot(lh.real, lh.imag, 'x', color=c, ms=5)
    figdata['poles'][str(mu_m)] = dict(true=[str(x) for x in lt], ho_kalman=[str(x) for x in lh])
a.plot([], [], 'kx', ms=5, label='Ho--Kalman on $G_k$')
a.set_xlim(0.85, 1.0); a.set_ylim(-0.11, 0.11); a.axhline(0, color=GREY, lw=0.4)
a.set_xlabel(r'Re $\lambda$'); a.set_ylabel(r'Im $\lambda$'); a.set_title('(a) Realization: poles (oracle)'); a.legend(fontsize=7, loc='lower left')
# (b) realization controls on PushBall: recovered / planted ratios
a = ax[0, 1]; S = RJ['simulators']
labels = ['world, forced', 'world, free', '2-physics, forced', '2-physics, free', 'half fric., forced', 'lesion (3 seeds)']
vals = [S['world|test']['mu_forced_over_true'][0], S['world|test']['mu_free_over_true'][0],
        S['planted_two_physics|test']['mu_forced_over_true'][0], S['planted_two_physics|test']['mu_free_over_true'][0],
        S['planted_wrong_friction|test']['mu_forced_over_true'][0], RJ['across_seeds']['lesion_ratio|test'][0]]
targets = [1, 1, 2, 1, 0.5, 0.8]
a.bar(range(6), vals, color=[GREY, GREY, SKY, SKY, GREEN, IMG], width=0.6)
a.scatter(range(6), targets, marker='_', s=250, color='k', zorder=3, label='planted value')
a.set_xticks(range(6)); a.set_xticklabels(labels, fontsize=7, rotation=40, ha='right', rotation_mode='anchor'); a.set_ylabel(r'recovered $\hat\mu/\mu$ or gain ratio')
a.set_title('(b) Realization: controls (PushBall)'); a.legend(fontsize=7, loc='upper right')
figdata['realization_controls'] = dict(zip([l.replace('\n', ' ') for l in labels], vals))
# (c) frequency response: exact |H| and estimator, spring-ball mu=1 and mu=2
a = ax[0, 2]; w = np.logspace(np.log10(0.05), np.log10(3.1), 200)
for mu_m, c in [(1.0, ORANGE), (2.0, HEAD)]:
    A = O.A_of(mu_m); Hx = np.array([abs(Fr.frf_lti_exact(A, Bv, Cv, x) * (1 - np.exp(-1j * x))) for x in w])
    a.plot(w, Hx, color=c, lw=1.0, label=rf'exact, $\mu={mu_m:g}$')
    fv = np.diff(np.concatenate([[0], R.markov_lti(A, Bv, Cv, 800)[:, 0, 0]]))
    pts = [0.1, 0.2, 0.3, 0.6, 1.0, 2.0, 3.0]; est = [abs(Fr.frf_window_lti(fv, x, 0.3, 400, 300)) for x in pts]
    a.plot(pts, est, 'o', mfc='none', color=c, ms=4)
    figdata.setdefault('frf_oracle', {})[str(mu_m)] = dict(omega=pts, estimator=est)
a.plot([], [], 'ko', mfc='none', ms=4, label='estimator (long window)')
a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel(r'$\omega$ (rad/step)'); a.set_ylabel(r'$|H(e^{i\omega})|$ (displacement)')
a.set_title('(c) Frequency: estimator vs theory'); a.legend(fontsize=7, loc='lower left')
# (d) Ljung prediction, exact: FIR(4) relative error under AR(1) vs white input
a = ax[1, 0]; g0 = Fr.pushball_velocity_markov(1.3, 300) / 0.01; ww = np.linspace(0.05, np.pi, 150)
for rho, c, lab in [(0.9, ENC, 'AR(1) input, $\\rho=0.9$'), (0.0, IMG, 'white input')]:
    thc = Fr.fir_limit_fit(g0, 4, rho)
    rel = [abs(Fr.frf_lti_dtft(thc, x) / Fr.frf_lti_dtft(g0, x) - 1) for x in ww]; a.plot(ww, rel, color=c, label=lab)
    tt = OJ['m2_ljung'][str(rho)]['theta_time_domain']; pts = [0.15, 0.3, 1.0, 2.2, 3.0]
    a.plot(pts, [abs(Fr.frf_lti_dtft(np.array(tt), x) / Fr.frf_lti_dtft(g0, x) - 1) for x in pts], 'o', mfc='none', color=c, ms=4)
a.plot([], [], 'ko', mfc='none', ms=4, label='least squares, $N=2\\times10^5$')
a2 = a.twinx(); a2.plot(ww, Fr.ar1_spectrum(ww, 0.9), color=GREY, ls=':', lw=0.8); a2.set_yscale('log')
a2.set_ylabel(r'$\Phi_a/\Phi_a(0)$, AR(1) (dotted)', fontsize=7, color=GREY); a2.spines['right'].set_visible(True); a2.tick_params(labelsize=7)
a.set_yscale('log'); a.yaxis.set_minor_formatter(NullFormatter()); a.set_xlabel(r'$\omega$ (rad/step)'); a.set_ylabel(r'$|G_\theta/G_0-1|$ (FIR(4) fit)')
a.set_title('(d) Frequency: Ljung prediction (oracle)'); a.legend(fontsize=7, loc='lower right')
# (e) conservation oracle: |lambda|^2 and smallest singular value of L_A vs model friction
a = ax[1, 1]; mus = np.linspace(0, 1.5, 31); e2 = []; msv = []
for m_ in mus:
    A = O.A_of(m_); e2.append(np.abs(np.linalg.eigvals(A)).max() ** 2); msv.append(Cn.conserved_quadratics(A)[1][0])
a.plot(mus, 1 - mus * h, color=GREY, lw=2.5, alpha=0.5, label=r'theory $1-\hat\mu h$')
a.plot(mus, e2, color=ENC, lw=1.0, label=r'measured $|\lambda|^2$')
a.plot(mus, msv, color=IMG, lw=1.0, label=r'smallest s.v. of $\mathcal{L}_A$')
a.plot([0], [msv[0]], 'o', color=IMG, ms=4); a.annotate('one conserved form\n(shadow energy)', (0, 0.0), xytext=(0.3, 0.2), fontsize=7, arrowprops=dict(arrowstyle='->', lw=0.5))
a.set_xlabel(r'model friction $\hat\mu$'); a.set_title('(e) Conservation: oracle'); a.set_ylim(-0.05, 1.25); a.legend(fontsize=7, loc='upper right')
figdata['conservation_oracle'] = dict(mu=mus.tolist(), eig2=e2, min_sv=msv)
# (f) conservation controls on PushBall
a = ax[1, 2]; Hh = [1, 3, 5, 10, 15, 20, 25, 30, 35]
for nm, c, mk, lab in [('world', TRUE, 'D', 'world'), ('undamped', SKY, 's', 'planted: undamped'), ('half_friction', GREEN, '^', 'planted: half friction'),
                       ('stops_after_16', IMG, 'x', 'planted: stops at 16')]:
    v = [CJ['simulators'][nm][f'ratio_k{k}'][0] for k in Hh]; a.plot(Hh, v, mk + '-', color=c, ms=3.5, lw=0.9, label=lab)
for s in range(3):
    v = [CJ['models'][f'untrained_s{s}'][f'ratio_k{k}'][0] for k in Hh]; a.plot(Hh, v, 'o:', color=GREY, ms=2.5, lw=0.8, label='untrained (gated after)' if s == 0 else None)
a.set_xlabel('imagined step $k$'); a.set_ylabel(r'median $|v_{k+1}|/|v_k|$'); a.set_title('(f) Conservation: controls (PushBall)'); a.legend(fontsize=7, loc='lower right')
fig.tight_layout(); fig.savefig(f'{FIG}/novel_system_oracle.pdf'); plt.close(fig)
json.dump(figdata, open(f'{P}/figdata_oracle.json', 'w'), indent=1, default=float)
print('oracle figure written')
