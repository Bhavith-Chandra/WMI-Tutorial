"""Case-study figures: Case A rollouts after joint edits (fig:caseA-rollouts) and Case B probes and heads (fig:caseB).
Reads experiments/out/caseA_seed*.pkl and caseB_seed*.pkl; writes figures/cases/*.pdf."""
import os, sys, pickle, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
CODE = os.path.normpath(os.path.join(HERE, '..', '..', 'experiments', 'code')); sys.path.insert(0, CODE)
import numpy as np
from style import *
OUT = os.path.normpath(os.path.join(HERE, '..', '..', 'experiments', 'out')); FIG = os.path.join(HERE, '..', 'figures', 'cases')
def load(prefix):
    fs = sorted(glob.glob(f'{OUT}/{prefix}_seed*.pkl'), key=lambda f: int(f.split('seed')[-1].split('.')[0]))
    for f in fs: print('  source:', f)
    return [pickle.load(open(f, 'rb')) for f in fs]
RA = load('caseA'); RB = load('caseB')
# ---- rollouts after joint edits (seed 0) ----
tr = RA[0]['A1']['pos_x+0.1']['_traj']
err = np.linalg.norm(tr['pred'] - tr['true'], axis=-1).mean(1); nocol = ~tr['cols'].any(1)
cand = np.where(nocol)[0]; order = cand[np.argsort(err[cand])]
e = order[int(0.5 * (len(order) - 1))]
fig, axes = plt.subplots(1, 2, figsize=(width(0.75), 3.0))
for row, (name, L, lab) in enumerate([('pos_x+0.1', 'a', 'position edit'), ('vel_u+0.3', 'b', 'velocity edit')]):
    t = RA[0]['A1'][name]['_traj']; ax = axes[row]; s0 = t['s0'][e, :2]
    oh, mh = t['obs_hist'][e], t['mask_hist'][e]; vis = mh < .5
    P = [np.r_[[s0], t['true'][e]], np.r_[[s0], t['pred'][e]], t['true_edit'][e], t['pred_edit'][e]]
    allp = np.concatenate(P + [oh[vis][-6:]]); lo = allp.min(0); hi = allp.max(0); cen = (lo + hi) / 2; half = max((hi - lo).max() / 2 + 0.03, 0.12)
    ax.axvspan(0.45, 0.55, color=GRID, lw=0, zorder=0)
    if cen[0] - half < 0.5 < cen[0] + half: ax.text(0.5, cen[1] + half * 0.92, 'occluder', ha='center', va='top', fontsize=7, color=WORLD_MID)
    for wv in (0, 1): ax.axvline(wv, color=TWIN, lw=2.2); ax.axhline(wv, color=TWIN, lw=2.2)
    ax.plot(oh[vis, 0], oh[vis, 1], 'o', color=TWIN, ms=2.2, mec='none', label='observed history')
    for arr, col, ls, lw, a_, l in [(P[0], WORLD, '-', 1.0, 0.45, 'world, no edit'), (P[1], MODEL, '--', 1.0, 0.45, 'model, no edit'),
                                    (P[2], WORLD, '-', 1.5, 1.0, 'world after edit'), (P[3], MODEL, '--', 1.5, 1.0, 'model after edit')]:
        ax.plot(arr[:, 0], arr[:, 1], color=col, ls=ls, lw=lw, alpha=a_, label=l)
    ax.plot(*s0, 'o', color='k', ms=3.5)
    ax.set_xlim(cen[0] - half, cen[0] + half); ax.set_ylim(cen[1] - half, cen[1] + half); ax.set_aspect('equal')
    sg = '-' if (row == 0 and t['s0'][e, 0] + 0.1 > 1.0) else '+'
    panel(ax, L, lab + (f' $p_x{sg}0.1$' if row == 0 else ' $q_x+0.3$'))
    ax.set_xlabel('$p_x$'); ax.set_ylabel('$p_y$')
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, loc='outside lower center')
savefig(fig, f'{FIG}/fig_caseA_rollouts.pdf')
# ---- Case B probes + heads ----
import tfm
VV = ['x', 'y', 'u', 'w', 'mu']; KEY = dict(zip(VV, VARS))
fig = plt.figure(figsize=(width(0.88), 2.7)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1, 1, 1.25])
L = np.arange(tfm.NL + 1)
for c, (reg, P_, lab) in enumerate([('visible_pair', 'a', 'visible steps'), ('occluded', 'b', 'occluded steps')]):
    ax = fig.add_subplot(gs[:, c]); ends = {}
    for var in VV:
        j = VV.index(var); col = VAR[KEY[var]]
        m = np.array([[r['B1_layer_probes'][f'trained/layer{l}/{reg}'][j] for l in L] for r in RB]).mean(0)
        u = np.array([[r['B1_layer_probes'][f'untrained/layer{l}/{reg}'][j] for l in L] for r in RB]).mean(0)
        ax.plot(L, m, color=col, marker='o', ms=3); ax.plot(L, u, color=col, ls=':', lw=0.8)
        ends[var] = m[-1]
    ys = sorted(ends.items(), key=lambda kv: kv[1]); prev = -1
    for var, yv in ys:
        yv = max(yv, prev + 0.095); prev = yv; ax.text(L[-1] + 0.12, yv, VARLAB[KEY[var]], color=VAR[KEY[var]], fontsize=7.5, va='center')
    ax.set_xticks(L); ax.set_xticklabels(['embed.', 'layer 1', 'layer 2']); ax.set_ylim(-0.05, 1.05); ax.set_xlim(-0.15, 2.6)
    panel(ax, P_, lab)
    if c == 0: ax.set_ylabel('probe $R^2$ (dotted: untrained twin)')
hd = [f'L{l}H{h}' for l in range(tfm.NL) for h in range(tfm.NH)]
att = np.array([[r['B2_attention']['trained'][k]['occluded_query_att_to_last_visible'] for k in hd] for r in RB])
abl = np.array([[r['B3_heads']['ablation'][k]['mean_d_err_occluded'] for k in hd] for r in RB])
o = np.argsort(-att, 1); att_r = np.take_along_axis(att, o, 1); abl_r = np.take_along_axis(abl, o, 1); x = np.arange(len(hd)) + 1
ax1 = fig.add_subplot(gs[0, 2]); ax1.bar(x, att_r.mean(0), 0.6, yerr=att_r.std(0), color=ALT, error_kw=EBK)
ub = np.mean([r['B2_attention']['trained']['uniform_baseline_occluded_queries'] for r in RB]); ax1.axhline(ub, color=TWIN, ls=':', lw=LW_REF)
ax1.set_ylabel('attention to\nlast visible'); ax1.set_xticks(x); ax1.set_xticklabels([]); panel(ax1, 'c', 'all eight heads, ranked')
ax2 = fig.add_subplot(gs[1, 2]); ax2.bar(x, abl_r.mean(0), 0.6, yerr=abl_r.std(0), color=ALT, error_kw=EBK)
ax2.set_ylabel('error increase\nwhen ablated'); ax2.set_xticks(x); ax2.set_xlabel('head rank')
savefig(fig, f'{FIG}/fig_caseB_probes_heads.pdf')
print('ok')
