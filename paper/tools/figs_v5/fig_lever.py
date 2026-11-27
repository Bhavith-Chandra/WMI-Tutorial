"""Lever: (a,b) the action-counterfactual 'fan' computed from the trained Case-A model (seed 0 checkpoint) and the
simulator, from two test starts; (c) counterfactual correlation and ratio by horizon (per-seed results)."""
from _common import *
sys.path.insert(0, 'experiments/code')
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
fig = plt.figure(figsize=(6.9, 2.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.55], wspace=0.32)
for j, (i, title) in enumerate([(i_open, '(a) open table'), (i_wall, '(b) near a wall')]):
    ax = fig.add_subplot(gs[j]); ax.set_aspect('equal')
    h0 = np.repeat(Hte[i:i + 1, T0], 8, 0); s0 = np.repeat(te['states'][i:i + 1, T0], 8, 0)
    P = A.decode_rollout(m, h0, alt); Tt, _ = C.rollout_np(s0, alt)
    hist = te['obs'][i, T0 - 6:T0 + 1]; hm = te['mask'][i, T0 - 6:T0 + 1] == 0
    ax.plot(hist[hm, 0], hist[hm, 1], 'o', ms=2, color='0.55', mec='none', zorder=1)
    for q in range(8):
        ax.plot(np.r_[s0[q, 0], Tt[q, :, 0]], np.r_[s0[q, 1], Tt[q, :, 1]], '-', color=TRUE, lw=0.9, alpha=0.85)
        ax.plot(np.r_[s0[q, 0], P[q, :, 0]], np.r_[s0[q, 1], P[q, :, 1]], '--', color=IMG, lw=0.9, alpha=0.9)
    ax.plot(*s0[0, :2], 'o', ms=3.5, color='k', zorder=5)
    c = s0[0, :2]; r = 0.36
    lo = np.clip(c - r, -0.04, 1.04 - 2 * r); hi = lo + 2 * r
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    for lim, setter in [(0, None), (1, None)]: pass
    for v in [0, 1]:
        if c[0] - r < v < c[0] + r: ax.axvline(v, color='k', lw=1.4)
        if c[1] - r < v < c[1] + r: ax.axhline(v, color='k', lw=1.4)
    ax.set_xlabel('$p_x$'); ax.set_ylabel('$p_y$' if j == 0 else ''); ax.tick_params(labelsize=7)
    ax.set_title(title, loc='left')
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=TRUE, lw=1, label='world (simulator)'), Line2D([], [], color=IMG, ls='--', lw=1, label='model (imagined, decoded)'),
                    Line2D([], [], color='0.55', marker='o', ls='', ms=2.5, label='observed history'), Line2D([], [], color='k', lw=1.4, label='wall')],
           loc='lower left', bbox_to_anchor=(0.03, -0.08), ncol=2, fontsize=7, columnspacing=1.0)
# (c) per-seed counterfactual correlation and ratio by horizon
ax = fig.add_subplot(gs[2]); k = np.arange(1, 9)
import pickle
P3 = [pickle.load(open(src(f'{EXP}/caseA_seed{s}.pkl'), 'rb'))['A2'] for s in range(3)]
for g, ls, lab in [('all', '-', 'all starts'), ('near_wall(<0.15)', '--', 'near wall'), ('open_table(>0.3)', ':', 'open table')]:
    for q, c in [('corr_by_k', ENC), ('sensitivity_ratio_by_k', ORANGE)]:
        v = np.array([p[g][q] for p in P3]); mu_ = v.mean(0)
        ax.plot(k, mu_, ls, color=c, lw=1.0)
        if g == 'all': ax.fill_between(k, v.min(0), v.max(0), color=c, alpha=0.2, lw=0)
R = rows(f'{EXP}/caseA_action_cf.csv')
tf = [r for r in R if r['model'] == 'transformer' and r['group'] == 'all']
ax.plot(k, [float(r['corr']) for r in tf], '-', color=ENC, lw=0.8, marker='^', ms=2.2, alpha=0.7)
ax.plot(k, [float(r['sensitivity_ratio']) for r in tf], '-', color=ORANGE, lw=0.8, marker='^', ms=2.2, alpha=0.7)
ax.axhline(1, color='0.5', lw=0.6, ls=(0, (1, 2)))
ax.set_xlabel('imagined step $k$'); ax.set_ylim(0.76, 1.34); ax.set_ylabel('correlation / ratio'); ax.set_xticks([1, 2, 4, 6, 8])
ax.set_title('(c) counterfactual agreement', loc='left')
ax.legend(handles=[Line2D([], [], color=ENC, label='correlation'), Line2D([], [], color=ORANGE, label='ratio'),
                   Line2D([], [], color='0.3', ls='-', label='Case A, all'), Line2D([], [], color='0.3', ls='--', label='Case A, near wall'),
                   Line2D([], [], color='0.3', ls=':', label='Case A, open table'), Line2D([], [], color='0.3', marker='^', ms=2.5, label='Case B, all')],
          fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0), ncol=1, handlelength=1.8)
save(fig, 'fig_lever.pdf')
