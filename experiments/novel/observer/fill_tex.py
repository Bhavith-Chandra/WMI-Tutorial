"""Fill the numeric tokens and tables of sections_new/novel_observer.tex from out/novel_observer.json (run once
after make_json.py; tokens are @@NAME@@)."""
import json
J = json.load(open('experiments/out/novel_observer.json'))
P = 'paper/sections_new/novel_observer.tex'
S = J['sets']; TU, HU, TA = S['test_unflagged'], S['heldout_unflagged'], S['test_all']


def ci(d, j, nd=3):
    f = f'{{:.{nd}f}}'
    return f"{f.format(d['mean'][j])}\\,{{\\tiny[{f.format(d['ci'][0][j])},\\,{f.format(d['ci'][1][j])}]}}"


def ci_t(d, j, nd=3):    # text form
    f = f'{{:.{nd}f}}'
    return f"${f.format(d['mean'][j])}$ $[{f.format(d['ci'][0][j])},{f.format(d['ci'][1][j])}]$"


def m(d, j, nd=3):
    return f"{d['mean'][j]:.{nd}f}"


kc = J['knn_ceiling_on_bayes_belief']
rows = [
    (r'ideal observer $R^2_B$', [ci(TU['base_trained']['m1_bayes_r2'], j) for j in range(5)]),
    (r'$S$, trained', [ci(TU['base_trained']['m1_sufficiency'], j) for j in range(5)]),
    (r'$S$, friction head (planted)', [ci(TU['aux_trained']['m1_sufficiency'], j) for j in range(5)]),
    (r'$S$, untrained twin', [ci(TU['base_untrained']['m1_sufficiency'], j) for j in range(5)]),
    (r'$R^2(v\mid z)$ measured / identity, trained', [f"{m(TU['base_trained']['m1_r2_true'], j)} / {m(TU['base_trained']['m1_identity_pred'], j)}" for j in range(5)]),
    (r'$\iota$, trained', ['--', '--'] + [ci(TU['base_trained']['m1_info_fraction'], j, 2) for j in (2, 3, 4)]),
    (r'$\iota$, friction head', ['--', '--'] + [ci(TU['aux_trained']['m1_info_fraction'], j, 2) for j in (2, 3, 4)]),
    (r'$S_{k\mathrm{NN}}$, trained (estimator ceiling)', [f"{m(TU['base_trained']['m1_sufficiency_knn'], j)} ({kc['test_unflagged'][j]:.3f})" for j in range(5)]),
    (r'$S$ occluded, trained / twin', [f"{m(TU['base_trained']['m1_sufficiency_occluded'], j)} / {m(TU['base_untrained']['m1_sufficiency_occluded'], j)}" for j in range(5)]),
    (r'\emph{held-out $\mu$:} $R^2_B$', [ci(HU['base_trained']['m1_bayes_r2'], j) for j in range(5)]),
    (r'\quad $S$, trained', [ci(HU['base_trained']['m1_sufficiency'], j) for j in range(5)]),
    (r'\quad $S$, friction head', [ci(HU['aux_trained']['m1_sufficiency'], j) for j in range(5)]),
    (r'\quad $S$, untrained twin', [ci(HU['base_untrained']['m1_sufficiency'], j) for j in range(5)]),
    (r'\emph{flagged kept:} $R^2_B$', [ci(TA['base_trained']['m1_bayes_r2'], j) for j in range(5)]),
    (r'\quad $S$, trained', [ci(TA['base_trained']['m1_sufficiency'], j) for j in range(5)]),
]
tab_pb = (r"""\begin{table}[!htbp]
\centering\scriptsize
\caption{Belief sufficiency on PushBall. Main rows: 550 unflagged test episodes, $t\ge8$, three seeds; mean and 95\% hierarchical-bootstrap interval (seeds, then episodes). Probes are affine ridge, cross-fitted over two halves of the episodes. The $k$NN row gives in parentheses the same estimator applied to the ideal observer's own belief. Held-out rows: 564 unflagged episodes with $\mu\in[2.5,3.5]$, observer run with that prior. Last rows: all 600 test episodes, including the 50 the truth-free flag marks as observer failures.}
\label{tab:obs-pb}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccc}
\toprule
 & $p_x$ & $p_y$ & $q_x$ & $q_y$ & $\mu$\\
\midrule
""" + '\n'.join(f"{a} & " + ' & '.join(b) + r' \\' + ('\n\\midrule' if a.startswith(r'$S$ occluded') or a.startswith(r'\quad $S$, untrained') else '') for a, b in rows)
          + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

irows = []
for setn, lab in [('test_unflagged', 'training range'), ('heldout_unflagged', r'held-out $\mu$')]:
    for kind, kl in [('base_trained', 'trained'), ('aux_trained', 'friction head'), ('base_untrained', 'untrained twin')]:
        k = S[setn][kind]
        cells = []
        for st in ('clear', 'visible', 'first_visible'):
            o, r = k[f'm3_X_own_{st}'], k[f'm3_X_refit_{st}']
            nd = 0 if o['mean'][0] > 500 else (1 if o['mean'][0] > 20 else 2)
            cells.append(f"{o['mean'][0]:.{nd}f}, {o['mean'][1]:.{nd}f} / {r['mean'][0]:.2f}, {r['mean'][1]:.2f}")
        irows.append(f"{lab} & {kl} & " + ' & '.join(cells) + r' \\')
    irows.append(r'\midrule')
pl = TU['planted_innovation']; plh = HU['planted_innovation']
tab_innov = (r"""\begin{table}[!htbp]
\centering\scriptsize
\caption{Excess innovation ratio $\mathsf X$ on PushBall, own prediction / refitted readout, for ($p_x$, $p_y$); three-seed means (intervals in \texttt{novel\_observer.json}). ``Clear'': previous observation visible and the observer's prediction at least 0.08 from the occluder centre (fixed by the past). ``Visible'' and ``first visible after occlusion'' select on time-$t$ events and are descriptive. Planted predictor (Bayes $+\,\delta$, expected 2): """
             + f"{pl['measured'][0]:.2f}, {pl['measured'][1]:.2f} (training range), {plh['measured'][0]:.2f}, {plh['measured'][1]:.2f} (held-out)."
             + r"""}
\label{tab:obs-innov}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llccc}
\toprule
friction range & model & clear & visible & first visible after occlusion\\
\midrule
""" + '\n'.join(irows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

K = J['conflict']['key_cells']
crow = [('track2_protocol: raw window, visible t>=8, unflagged', 'raw window of 8 steps', 'visible, $t\\ge8$', '550'),
        ('recommended: T1 features, clear stratum, unflagged', 'residual lags, velocity, actions, walls', 'clear', '550'),
        ('recommended+window: T1+T2, clear stratum, unflagged', 'the two families together', 'clear', '550'),
        ('track1_protocol_leakfree: T1 features, vis-vis contact-free, all600', 'residual lags, velocity, actions, walls', 'visible pair, no contact', '600'),
        ('leak only: (o_t - o_{t-1}), vis-vis contact-free, all600', '$o_t-o_{t-1}$ (contains $o_t$)', 'visible pair, no contact', '600'),
        ('leak: T1 + (o_t - o_{t-1}), vis-vis contact-free, all600', 'residual lags etc.\\ $+\\,(o_t-o_{t-1})$', 'visible pair, no contact', '600')]
fmt = lambda a, lo, hi: f"{a:.3f}\\,{{\\tiny[{lo:.3f},\\,{hi:.3f}]}}".replace('-', '$-$')
crows = '\n'.join(f"{f} & {s} & {n} & {fmt(K[k]['mean_model'], *K[k]['hier_ci_model'])} & {fmt(K[k]['mean_bayes'], *K[k]['hier_ci_bayes'])} \\\\" for k, f, s, n in crow)
tab_conf = (r"""\begin{table}[!htbp]
\centering\scriptsize
\caption{Simulator-free orthogonality on PushBall: held-out $R^2$ (5-fold, folds by episode) of the trained model's one-step residual (mean over $p_x,p_y$), and of the ideal observer's innovation under the identical protocol (must be $\le0$). Three seeds; hierarchical-bootstrap intervals. Rows on all 600 episodes include the 50 failed-observer episodes, which make the observer's own innovation predictable. The full grid (5 selections $\times$ 5 feature sets $\times$ 2 fold types $\times$ 2 episode sets) is in \texttt{novel\_observer\_conflict.csv}.}
\label{tab:obs-conflict}
\begin{tabular}{lllcc}
\toprule
features of the past & rows & episodes & model residual & observer innovation\\
\midrule
""" + crows + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

L = J['extra_controls']['lagged_mu_gain']
lg = lambda kind, k: L[kind][str(k)]
fl = lambda x: f"{x:.2f}"
tok = {
    '@@IDERR@@': f"{max(TU[k]['m1_identity_max_abs_err'] for k in ('base_trained', 'aux_trained', 'base_untrained')):.3f}",
    '@@HELDOUT_SUFF@@': (f"On the held-out friction range the observer still reads friction at $R^2_B={m(HU['base_trained']['m1_bayes_r2'], 4)}$, "
                         f"but no model keeps any of it: $S_\\mu={m(HU['base_trained']['m1_sufficiency'], 4)}$ for the trained models and "
                         f"{m(HU['aux_trained']['m1_sufficiency'], 4)} for the friction-head models. Their head was trained only on $\\mu\\in[0.5,2]$ and extrapolates badly "
                         f"(its $R^2$ for the posterior mean is below $-13$ on the held-out range), so the planted control holds friction only where it was planted. "
                         f"Velocity sufficiency falls modestly ($S={m(HU['base_trained']['m1_sufficiency'], 2)}$ and {m(HU['base_trained']['m1_sufficiency'], 3)}; twin "
                         f"{m(HU['base_untrained']['m1_sufficiency'], 2)} and {m(HU['base_untrained']['m1_sufficiency'], 3)}), and the identity holds to "
                         f"{max(HU[k]['m1_identity_max_abs_err'] for k in ('base_trained', 'aux_trained', 'base_untrained')):.3f}."),
    '@@ALL_R2B_MU@@': ci_t(TA['base_trained']['m1_bayes_r2'], 4),
    '@@ALL_S_MU@@': ci_t(TA['base_trained']['m1_sufficiency'], 4),
    '@@HELDOUT_INNOV@@': (f"On the held-out friction range the excess grows to {m(HU['base_trained']['m3_X_own_clear'], 0, 2)} and {m(HU['base_trained']['m3_X_own_clear'], 1, 2)} on clear steps, "
                          f"and to {m(HU['base_trained']['m3_X_own_first_visible'], 0, 0)} and {m(HU['base_trained']['m3_X_own_first_visible'], 1, 0)} on the first visible step after an occlusion. "
                          f"Here a refitted readout recovers part of it ($\\mathsf X_{{\\text{{refit}}}}={m(HU['base_trained']['m3_X_refit_clear'], 0, 2)}$ and {m(HU['base_trained']['m3_X_refit_clear'], 1, 2)} on clear steps). "
                          f"Out of distribution, part of the excess is in the state but unused by the decoder. (The refit is fitted on held-out-range episodes, so it measures what the state holds, not what the model does.) "
                          f"Including the 50 flagged test episodes gives $\\mathsf X={m(TA['base_trained']['m3_X_own_clear'], 0, 2)}$ and {m(TA['base_trained']['m3_X_own_clear'], 1, 2)}, below the theoretical floor of 1: "
                          f"a failed observer makes the model look better than ideal, which is a second reason to remove those episodes."),
    '@@LAG_AUX@@': f"{fl(lg('aux_trained', 1)['mean'])} at $k=1$, {fl(lg('aux_trained', 2)['mean'])} at $k=2$ and {fl(lg('aux_trained', 4)['mean'])} $[{fl(lg('aux_trained', 4)['hier_ci'][0])},{fl(lg('aux_trained', 4)['hier_ci'][1])}]$ at $k=4$",
    '@@LAG_BASE@@': f"{fl(lg('base_trained', 4)['mean'])} $[{fl(lg('base_trained', 4)['hier_ci'][0])},{fl(lg('base_trained', 4)['hier_ci'][1])}]$ at $k=4$",
    '@@LAG_TWIN@@': f"${fl(lg('base_untrained', 4)['mean'])}$ $[{fl(lg('base_untrained', 4)['hier_ci'][0])},{fl(lg('base_untrained', 4)['hier_ci'][1])}]$",
    '@@LAG_BAYES@@': f"{min(L['bayes_filter'].values()):.2f}--{max(L['bayes_filter'].values()):.2f} for $k=0,\\dots,8$",
    '@@TAB_PB@@': tab_pb, '@@TAB_INNOV@@': tab_innov, '@@TAB_CONFLICT@@': tab_conf,
}
s = open(P).read()
for k, v in tok.items():
    assert k in s, k
    s = s.replace(k, v)
assert '@@' not in s
open(P, 'w').write(s)
print('filled', list(tok))
