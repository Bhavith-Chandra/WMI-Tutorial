"""Lever: (a,b) the action-counterfactual 'fan' computed from the trained Case-A model (seed 0 checkpoint) and the
simulator, from two test starts; (c) counterfactual correlation and ratio by horizon (per-seed results)."""
from _common import *
sys.path.insert(0, CODE)
import torch; torch.set_num_threads(2)
import common as C
import analysis as A
from train import load_data
print('fig_lever')
src(f'{EXP}/data.npz'); src(f'{EXP}/model_trained_s0.pt')
data = load_data(); te = data['test']; m = A.load_models(0)['trained']
T0 = A.T0; Hte = A.filt(m, te)
def wall_dist(p): return np.minimum(np.minimum(p[..., 0], 1 - p[..., 0]), np.minimum(p[..., 1], 1 - p[..., 1]))
wd = wall_dist(te['states'][:, T0, :2]); vis = te['mask'][:, T0] == 0
i_open = int(np.where((wd > 0.3) & vis)[0][0]); i_wall = int(np.where((wd < 0.08) & (wd > 0.03) & vis)[0][0])
print('  starts (test episode, t0=24):', i_open, i_wall)
rng = np.random.default_rng(4000)     # same generator family as case_a.py; eight sequences from the action prior
alt = np.stack([C.gen_actions(rng, 1, 8)[0] for _ in range(8)])          # (8,8,2)
fig = plt.figure(figsize=(width(1.0), 2.75))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.9, 0.9])
for j, (i, title) in enumerate([(i_open, 'open table'), (i_wall, 'near a wall')]):
    ax = fig.add_subplot(gs[j]); ax.set_aspect('equal')
    h0 = np.repeat(Hte[i:i + 1, T0], 8, 0); s0 = np.repeat(te['states'][i:i + 1, T0], 8, 0)
    P = A.decode_rollout(m, h0, alt); Tt, _ = C.rollout_np(s0, alt)
    hist = te['obs'][i, T0 - 6:T0 + 1]; hm = te['mask'][i, T0 - 6:T0 + 1] == 0
    ax.plot(hist[hm, 0], hist[hm, 1], 'o', ms=2, color=TWIN, mec='none', zorder=1)
    for q in range(8):
        ax.plot(np.r_[s0[q, 0], Tt[q, :, 0]], np.r_[s0[q, 1], Tt[q, :, 1]], '-', color=WORLD, lw=0.9, alpha=0.85)
        ax.plot(np.r_[s0[q, 0], P[q, :, 0]], np.r_[s0[q, 1], P[q, :, 1]], '--', color=MODEL, lw=0.9, alpha=0.95)
    ax.plot(*s0[0, :2], 'o', ms=3.5, color='k', zorder=5)
    c = s0[0, :2]; r = 0.36
    lo = np.clip(c - r, -0.04, 1.04 - 2 * r); hi = lo + 2 * r
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    for v in [0, 1]:
        if c[0] - r < v < c[0] + r: ax.axvline(v, color=TWIN, lw=2.2)
        if c[1] - r < v < c[1] + r: ax.axhline(v, color=TWIN, lw=2.2)
    ax.set_xlabel('$p_x$'); ax.set_ylabel('$p_y$' if j == 0 else '')
    panel(ax, 'ab'[j], title)
# (c, d) per-seed counterfactual correlation and ratio by horizon
k = np.arange(1, 9)
import pickle
P3 = [pickle.load(open(src(f'{EXP}/caseA_seed{s}.pkl'), 'rb'))['A2'] for s in range(3)]
R = rows(f'{EXP}/caseA_action_cf.csv')
tf = [r for r in R if r['model'] == 'transformer' and r['group'] == 'all']
for j, (q, qtf, title, yl) in enumerate([('corr_by_k', 'corr', 'correlation, model vs world', (0.76, 1.02)),
                                          ('sensitivity_ratio_by_k', 'sensitivity_ratio', 'ratio, model / world', (0.84, 1.34))]):
    ax = fig.add_subplot(gs[2 + j])
    for g, ls, lab in [('all', '-', 'Case A, all starts'), ('near_wall(<0.15)', '--', 'Case A, near wall'), ('open_table(>0.3)', ':', 'Case A, open table')]:
        v = np.array([p[g][q] for p in P3]); mu_ = v.mean(0)
        ax.plot(k, mu_, ls, color=MODEL, lw=1.1, label=lab)
        if g == 'all': ax.fill_between(k, v.min(0), v.max(0), color=MODEL, alpha=BAND, lw=0)
    ax.plot(k, [float(r[qtf]) for r in tf], '-', color=ALT, lw=1.0, marker='^', ms=2.8, label='Case B, all starts')
    refline(ax, y=1, color=WORLD, ls='--')
    ax.set_xlabel('imagined step $k$'); ax.set_ylim(*yl); ax.set_xticks([1, 2, 4, 6, 8])
    panel(ax, 'cd'[j], title)
    if j == 0:
        ax.text(8, 1.0, 'world', fontsize=7, ha='right', va='bottom', color=WORLD)
        hl, ll = ax.get_legend_handles_labels()
H = [Line2D([], [], color=WORLD, lw=1, label='world (simulator)'), Line2D([], [], color=MODEL, ls='--', lw=1, label='model (imagined)'),
     Line2D([], [], color=TWIN, marker='o', ls='', ms=2.5, label='observed history'), Line2D([], [], color=TWIN, lw=2.2, label='wall')]
fig.legend(handles=H + hl, loc='outside lower center', ncol=4, columnspacing=1.0, handlelength=1.8)
save(fig, 'fig_lever.pdf')
