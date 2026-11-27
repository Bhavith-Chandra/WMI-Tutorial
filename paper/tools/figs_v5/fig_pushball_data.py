"""PushBall environment from the generated data (data.npz): sample episodes, friction ranges, one time series."""
from _common import *
from matplotlib.patches import Rectangle
print('fig_pushball_data')
z = np.load(src(f'{EXP}/data.npz'))
S, O, M, Cc = z['test_states'], z['test_obs'], z['test_mask'], z['test_cols']
OCC = (0.45, 0.55)
# episodes for panel (a): first test episodes that cross the occluder for >=3 steps and have >=1 wall contact
occ_len = M.sum(1)
def longest_run(m):
    best = cur = 0
    for v in m: cur = cur + 1 if v else 0; best = max(best, cur)
    return best
cand = [i for i in range(len(S)) if longest_run(M[i]) >= 5 and Cc[i].sum() >= 2]
pick = cand[:3]; print('  episodes (test split):', pick)
fig = plt.figure(figsize=(width(1.0), 2.45))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.5])
ax = fig.add_subplot(gs[0]); ax.set_aspect('equal')
ax.add_patch(Rectangle((OCC[0], 0), OCC[1]-OCC[0], 1, color=GRID, lw=0, zorder=0))
ax.text(0.5, 0.03, 'occluder', ha='center', va='bottom', fontsize=7, color='0.3', rotation=90, zorder=5,
        bbox=dict(fc=GRID, ec='none', pad=0.5))
cols = [WORLD, WORLD_MID, '#A6A6A6']; mks = ['o', 's', '^']   # three world episodes: greys, distinct markers
for c, mkk, i in zip(cols, mks, pick):
    x, y = S[i, :, 0], S[i, :, 1]; vis = M[i] == 0
    ax.plot(x, y, '-', color=c, lw=0.8, alpha=0.9)
    ax.plot(O[i, vis, 0], O[i, vis, 1], mkk, ms=1.8, color=c, mec='none')
    ax.plot(x[~vis], y[~vis], 'x', ms=2.6, mew=0.7, color=c)
    ax.plot(x[0], y[0], '*', ms=5, color=c, mec='k', mew=0.4)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
ax.set_xlabel('$p_x$'); ax.set_ylabel('$p_y$')
for s in ['top', 'right']: ax.spines[s].set_visible(True)
panel(ax, 'a', 'three test episodes')
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color='0.3', marker='o', ls='', ms=2.2, label='observed'),
                   Line2D([], [], color='0.3', marker='x', ls='', ms=3, label='hidden (true)'),
                   Line2D([], [], color='0.3', marker='*', ls='', ms=5, mec='k', label='start')],
          loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, handletextpad=0.2, columnspacing=0.6)
# (b) friction ranges
ax = fig.add_subplot(gs[1])
bins = np.linspace(0.4, 3.6, 33)
for split, c, lab, kw in [('train', TWIN, 'train (4000)', dict(histtype='stepfilled', alpha=0.55)),
                          ('test', WORLD, 'test (600)', dict(histtype='step', lw=1.0)),
                          ('heldout', SHIFT, 'held-out (600)', dict(histtype='stepfilled', alpha=0.35, hatch='////', ec=SHIFT, lw=0.8))]:
    mu = z[f'{split}_states'][:, 0, 4]
    ax.hist(mu, bins=bins, density=True, color=c, label=lab, **kw)
ax.set_xlabel('friction $\\mu$ (1/s), one per episode'); ax.set_ylabel('density')
panel(ax, 'b', 'friction: training vs held-out'); ax.legend(loc='upper left'); ax.set_ylim(0, 1.85)
ax.set_xlim(0.4, 3.6)
# (c) time series of one episode
ax = fig.add_subplot(gs[2]); i = pick[0]; t = np.arange(S.shape[1])
occ = M[i] > 0
for tt in np.where(occ)[0]: ax.axvspan(tt - 0.5, tt + 0.5, color=GRID, lw=0)
ax.plot(t, S[i, :, 0], '-', color=WORLD, lw=1.0, label='$p_x$ (true)')
ax.plot(t[~occ], O[i, ~occ, 0], 'o', ms=1.8, color=WORLD, mec='none', label='$p_x$ observed')
ax2 = ax.twinx(); ax2.spines['right'].set_visible(True)
ax2.plot(t, S[i, :, 2], '-', color=WORLD_MID, lw=0.9, alpha=0.8, label='$q_x$ (true, right axis)')
ax2.plot(t, z['test_actions'][i, :, 0] * 0.1, ':', color=TWIN, lw=0.9, label='force $a_x h$ (right axis)')
for tt in np.where(Cc[i])[0]: ax.axvline(tt, color=SHIFT, lw=0.7, ls='--')
ax.set_xlabel('time step $t$'); ax.set_ylabel('position $p_x$'); ax2.set_ylabel('velocity $q_x$ (1/s)')
ax.set_xlim(0, 63); ax.set_ylim(-0.02, 1.02)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2 + [Line2D([], [], color=SHIFT, ls='--', lw=0.7)], l1 + l2 + ['wall contact'], loc='upper center',
          bbox_to_anchor=(0.5, -0.2), ncol=3, columnspacing=0.8)
panel(ax, 'c', 'first episode of (a); shaded: occluded')
print(f'  occluded fraction of test steps: {M.mean():.3f}; episodes with any occlusion: {(occ_len>0).mean():.3f}; steps with wall contact: {Cc.mean():.3f}')
save(fig, 'fig_pushball_data.pdf')
