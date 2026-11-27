"""Figures for sections_new/novel_observer.tex, from out/novel_observer.json only (NeurIPS look: Times-like serif
(STIXGeneral), STIX mathtext, >= 7 pt text, Okabe-Ito colour-blind-safe palette, vector PDF).
  novel_observer_suff_identity.pdf   oracle check of the sufficiency identity (closed form) + PushBall check
  novel_observer_sufficiency.pdf     PushBall result with controls, training and held-out friction ranges
  novel_observer_innov_oracle.pdf    innovation identity and knowledge/use split (closed form) + PushBall controls
  novel_observer_innovation.pdf      PushBall excess ratio by stratum + orthogonality protocols
  novel_observer_gain_lag.pdf        (what did not work) same-step vs cumulative friction gain"""
import json, glob
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for f in glob.glob('/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf'):
    fm.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'axes.formatter.use_mathtext': True, 'font.size': 8, 'axes.labelsize': 8,
                     'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'axes.linewidth': 0.6,
                     'lines.linewidth': 1.2, 'legend.frameon': False, 'axes.unicode_minus': True})
# Okabe-Ito
BLUE, ORANGE, GREEN, PURPLE, SKY, VERM, GREY = '#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00', '#7F7F7F'

J = json.load(open('experiments/out/novel_observer.json'))
FIG = 'paper/figures'
V = ['$p_x$', '$p_y$', '$q_x$', '$q_y$', r'$\mu$']
S = J['sets']
EB = dict(lw=0.7, capsize=1.8)


def err(d):
    m = np.array(d['mean']); return m, np.vstack([m - np.array(d['ci'][0]), np.array(d['ci'][1]) - m])


def save(fig, name):
    fig.savefig(f'{FIG}/{name}', bbox_inches='tight'); plt.close(fig)


def fig_suff_identity():
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.5))
    ax = axs[0]; lg = {k: v for k, v in J['lg'].items() if not k.startswith('_')}
    mk = dict(zip(lg, 'osD^vP*X'))
    for nm, v in lg.items():
        for j, col in [(0, BLUE), (1, VERM)]:
            ax.scatter(v['identity_pred'][j], v['r2_true'][j], marker=mk[nm], s=16, facecolor='none', edgecolor=col, lw=0.8)
    ax.plot([0.3, 1.0], [0.3, 1.0], color=GREY, lw=0.6, ls='--', zorder=0)
    rb = lg['exact Kalman']['bayes_r2']
    for j, col in [(0, BLUE), (1, VERM)]:
        ax.axhline(rb[j], color=col, lw=0.5, ls=':')
    ax.text(0.31, rb[1] + 0.015, r'ceiling $R^2_B$ (velocity)', fontsize=7, color=VERM)
    ax.set_xlabel(r'$R^2_B-(1-S)\,\mathrm{Var}(m)/\mathrm{Var}(v)$'); ax.set_ylabel(r'measured $R^2(v\mid z)$')
    ax.set_title('(a) spring-ball, closed form, 8 models', loc='left')
    ax.scatter([], [], marker='o', facecolor='none', edgecolor=BLUE, label='position')
    ax.scatter([], [], marker='o', facecolor='none', edgecolor=VERM, label='velocity')
    ax.legend(loc='lower right')
    ax = axs[1]
    for sname, col, lab in [('test_unflagged', BLUE, 'training range'), ('heldout_unflagged', GREEN, r'held-out $\mu$'),
                            ('test_all', VERM, 'failed-observer episodes kept')]:
        xs, ys = [], []
        for kind in ('base_trained', 'aux_trained', 'base_untrained'):
            xs += list(np.ravel(S[sname][kind]['m1_identity_pred']['per_seed'])); ys += list(np.ravel(S[sname][kind]['m1_r2_true']['per_seed']))
        xs, ys = np.array(xs), np.array(ys)
        ax.scatter(xs, ys - xs, s=10, color=col, alpha=0.85, lw=0, label=lab)
    ax.axhline(0, color=GREY, lw=0.6, ls='--')
    ax.set_xlabel('identity prediction'); ax.set_ylabel('measured $-$ predicted')
    ax.set_title('(b) PushBall, 3 models $\\times$ 3 seeds $\\times$ 5 variables', loc='left'); ax.legend(loc='center right')
    fig.tight_layout(); save(fig, 'novel_observer_suff_identity.pdf')


def fig_sufficiency():
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.4), sharey=True)
    for ax, sname, title in [(axs[0], 'test_unflagged', r'(a) training range, $\mu\in[0.5,2]$'),
                             (axs[1], 'heldout_unflagged', r'(b) held-out, $\mu\in[2.5,3.5]$')]:
        T = S[sname]; x = np.arange(5); wd = 0.2
        rb, e = err(T['base_trained']['m1_bayes_r2'])
        ax.bar(x - 1.5 * wd, rb, wd, color=GREEN, label=r'ideal observer $R^2_B$')
        for off, kind, col, lab in [(-0.5, 'base_trained', BLUE, 'trained model, $S$'), (0.5, 'aux_trained', ORANGE, 'friction head (planted), $S$'),
                                    (1.5, 'base_untrained', GREY, 'untrained twin, $S$')]:
            m, e = err(T[kind]['m1_sufficiency'])
            ax.bar(x + off * wd, np.maximum(m, 0), wd, yerr=e, color=col, label=lab, error_kw=EB)
        ax.set_xticks(x); ax.set_xticklabels(V); ax.set_ylim(0, 1.05); ax.set_title(title, loc='left')
    axs[0].set_ylabel('$R^2$')
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(); save(fig, 'novel_observer_sufficiency.pdf')


def fig_innov_oracle():
    fig, axs = plt.subplots(1, 2, figsize=(5.8, 2.6), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax = axs[0]
    names = [('exact Kalman', 'exact\nKalman'), ('wrong friction (mu=2)', r'$\hat\mu=2$'), ('gain x3', r'gain$\times3$'),
             ('gain x0.3', r'gain$\times0.3$'), ('assumes 100x obs noise', '100$\\times$\nnoise')]
    for i, (k, _) in enumerate(names):
        o = J['lg'][k]['innovation']; Xo, Xr = o['own']['excess_ratio'], o['refit']['excess_ratio']
        ax.bar(i, 1, 0.6, color=GREY, alpha=0.35, label='world noise (= 1)' if i == 0 else None)
        ax.bar(i, Xr - 1, 0.6, bottom=1, color=BLUE, label='not in state (knowledge)' if i == 0 else None)
        ax.bar(i, Xo - Xr, 0.6, bottom=Xr, color=ORANGE, label='in state, unused (use)' if i == 0 else None)
        rhs = o['own']['identity_rhs'] / o['bayes_innov_var']
        ax.plot([i - 0.33, i + 0.33], [rhs, rhs], color='k', lw=0.9, label=r'$1+\mathbb{E}(\hat o^B-\hat o)^2/\mathbb{E}e^2$' if i == 0 else None)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([n[1] for n in names]); ax.set_ylabel(r'excess ratio $\mathsf{X}$')
    ax.set_title('(a) spring-ball, closed form', loc='left'); ax.legend(loc='upper left')
    ax = axs[1]
    T = S['test_unflagged']; pl = T['planted_innovation']; plh = S['heldout_unflagged']['planted_innovation']
    ug = J['extra_controls']['planted_use_gap']
    rows = [('planted $\\hat o^B+\\delta$, $p_x$', pl, 0), ('planted $\\hat o^B+\\delta$, $p_y$', pl, 1),
            ('same, held-out $\\mu$, $p_x$', plh, 0), ('same, held-out $\\mu$, $p_y$', plh, 1)]
    y = np.arange(len(rows))[::-1] + 2
    for yy, (lab, d, j) in zip(y, rows):
        ax.errorbar(d['measured'][j], yy, xerr=[[d['measured'][j] - d['ci'][0][j]], [d['ci'][1][j] - d['measured'][j]]],
                    fmt='o', color=GREEN, ms=3.5, **EB)
    ax.axvline(2, color=GREEN, lw=0.6, ls=':')
    b = np.mean([ug[s]['point'][0] for s in ug]); a = np.mean([ug[s]['point'][4] for s in ug])
    br = np.mean([ug[s]['point'][2] for s in ug]); ar = np.mean([ug[s]['point'][6] for s in ug])
    ax.annotate('', xy=(a, 1), xytext=(b, 1), arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1))
    ax.plot([br, ar], [0.4, 0.4], color=BLUE, marker='s', ms=3)
    ax.text(a + 0.08, 1, f'own {a - b:+.2f}', fontsize=7, va='center', color=ORANGE)
    ax.text(ar + 0.08, 0.4, f'refit {abs(ar - br) if abs(ar - br) < 0.005 else ar - br:+.2f}', fontsize=7, va='center', color=BLUE)
    ax.set_yticks(list(y) + [0.7]); ax.set_yticklabels([r[0] for r in rows] + ['planted decoder\ndistortion ($p_x$)'])
    ax.set_xlabel(r'$\mathsf{X}$ (dotted: expected 2)'); ax.set_xlim(1.7, 6.2); ax.set_ylim(0, 6)
    ax.set_title('(b) PushBall planted controls', loc='left')
    fig.tight_layout(); save(fig, 'novel_observer_innov_oracle.pdf')


def fig_innovation():
    fig, axs = plt.subplots(1, 2, figsize=(5.8, 2.7), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axs[0]; strata = ['clear', 'visible', 'first_visible']; x = np.arange(3); wd = 0.19
    for off, kind, met, col, lab, sname in [(-1.5, 'base_trained', 'own', BLUE, 'trained, own', 'test_unflagged'),
                                            (-0.5, 'base_trained', 'refit', SKY, 'trained, refit', 'test_unflagged'),
                                            (0.5, 'base_trained', 'own', VERM, r'trained, own, held-out $\mu$', 'heldout_unflagged'),
                                            (1.5, 'aux_trained', 'own', ORANGE, 'friction head, own', 'test_unflagged')]:
        ms, es = [], []
        for st in strata:
            m, e = err(S[sname][kind][f'm3_X_{met}_{st}']); ms.append(m[0]); es.append(e[:, 0])
        ax.bar(x + off * wd, ms, wd, yerr=np.array(es).T, color=col, label=lab, error_kw=EB)
    ax.axhline(1, color=GREEN, lw=0.8, ls='--', label='ideal observer (= 1)')
    ax.set_yscale('log'); ax.set_ylim(0.8, 900); ax.set_xticks(x); ax.set_xticklabels(['clear', 'visible', 'first visible\nafter occlusion'])
    ax.set_ylabel(r'excess ratio $\mathsf{X}$ ($p_x$)'); ax.legend(loc='upper left')
    ax.set_title('(a) excess error by stratum', loc='left')
    ax = axs[1]; K = J['conflict']['key_cells']
    order = [('track2_protocol: raw window, visible t>=8, unflagged', 'raw window'),
             ('recommended: T1 features, clear stratum, unflagged', 'residual lags etc.'),
             ('track1_protocol_leakfree: T1 features, vis-vis contact-free, all600', 'same, contact-free,\nall 600 episodes'),
             ('leak only: (o_t - o_{t-1}), vis-vis contact-free, all600', r'$o_t-o_{t-1}$ (leak)'),
             ('leak: T1 + (o_t - o_{t-1}), vis-vis contact-free, all600', 'residual lags + leak')]
    y = np.arange(len(order))[::-1]; first_b = True
    for yy, (k, lab) in zip(y, order):
        c = K[k]
        ax.errorbar(c['mean_model'], yy + 0.13, xerr=[[c['mean_model'] - c['hier_ci_model'][0]], [c['hier_ci_model'][1] - c['mean_model']]],
                    fmt='o', ms=3.5, color=BLUE, label='model residual' if yy == y[0] else None, **EB)
        if 'all600' in k: continue
        mb = c['mean_bayes']
        ax.errorbar(mb, yy - 0.13, xerr=[[mb - c['hier_ci_bayes'][0]], [c['hier_ci_bayes'][1] - mb]], fmt='s', ms=3.5, color=ORANGE,
                    label='ideal-observer innovation (null)' if first_b else None, **EB); first_b = False
    ax.axvline(0, color=GREY, lw=0.5); ax.set_xscale('symlog', linthresh=0.01); ax.set_xlim(-0.02, 0.6)
    ax.set_yticks(y); ax.set_yticklabels([o[1] for o in order])
    ax.set_xlabel('held-out $R^2$ from the past'); ax.legend(loc='lower right')
    ax.set_title('(b) orthogonality protocols', loc='left')
    fig.tight_layout(); save(fig, 'novel_observer_innovation.pdf')


def fig_gain_lag():
    L = J['extra_controls']['lagged_mu_gain']; ks = [0, 1, 2, 4, 8]
    fig, ax = plt.subplots(1, 1, figsize=(3.3, 2.3))
    for kind, col, lab, mk in [('aux_trained', ORANGE, 'friction head (planted)', 'o'), ('base_trained', BLUE, 'trained', 's'),
                               ('base_untrained', GREY, 'untrained twin', '^')]:
        m = np.array([L[kind][str(k)]['mean'] for k in ks]); lo = [L[kind][str(k)]['hier_ci'][0] for k in ks]; hi = [L[kind][str(k)]['hier_ci'][1] for k in ks]
        ax.errorbar(ks, m, yerr=[m - lo, np.array(hi) - m], color=col, marker=mk, ms=3.5, label=lab, **EB)
    ax.plot(ks, [L['bayes_filter'][str(k)] for k in ks], color=GREEN, marker='D', ms=3, label='ideal observer')
    ax.axhline(0, color=GREY, lw=0.5)
    ax.set_xlabel('lag $k$ (steps after the evidence)'); ax.set_ylabel(r'cumulative friction gain ratio')
    ax.legend(loc='center right'); ax.set_xticks(ks)
    fig.tight_layout(); save(fig, 'novel_observer_gain_lag.pdf')


if __name__ == '__main__':
    fig_suff_identity(); fig_sufficiency(); fig_innov_oracle(); fig_innovation(); fig_gain_lag()
