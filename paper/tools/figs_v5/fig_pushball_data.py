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
fig = plt.figure(figsize=(6.9, 2.35))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.5], wspace=0.42)
ax = fig.add_subplot(gs[0]); ax.set_aspect('equal')
ax.add_patch(Rectangle((OCC[0], 0), OCC[1]-OCC[0], 1, color='0.85', lw=0, zorder=0))
ax.text(0.5, 0.03, 'occluder', ha='center', va='bottom', fontsize=7, color='0.3', rotation=90, zorder=5,
        bbox=dict(fc='0.85', ec='none', pad=0.5))
cols = [ENC, ORANGE, HEAD]
for c, i in zip(cols, pick):
    x, y = S[i, :, 0], S[i, :, 1]; vis = M[i] == 0
    ax.plot(x, y, '-', color=c, lw=0.8, alpha=0.9)
    ax.plot(O[i, vis, 0], O[i, vis, 1], 'o', ms=1.6, color=c, mec='none')
    ax.plot(x[~vis], y[~vis], 'x', ms=2.6, mew=0.7, color=c)
    ax.plot(x[0], y[0], 's', ms=3.2, color=c, mec='k', mew=0.4)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
ax.set_xlabel('$p_x$'); ax.set_ylabel('$p_y$')
for s in ['top', 'right']: ax.spines[s].set_visible(True)
ax.set_title('(a) three test episodes', loc='left')
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color='0.3', marker='o', ls='', ms=2.2, label='observed'),
                   Line2D([], [], color='0.3', marker='x', ls='', ms=3, label='hidden (true)'),
                   Line2D([], [], color='0.3', marker='s', ls='', ms=3, mec='k', label='start')],
          loc='upper center', bbox_to_anchor=(0.5, -0.27), ncol=3, fontsize=7, handletextpad=0.2, columnspacing=0.6)
# (b) friction ranges
ax = fig.add_subplot(gs[1])
bins = np.linspace(0.4, 3.6, 33)
for split, c, lab in [('train', ENC, 'train (4000)'), ('test', SKY, 'test (600)'), ('heldout', IMG, 'held-out (600)')]:
    mu = z[f'{split}_states'][:, 0, 4]
    ax.hist(mu, bins=bins, density=True, histtype='stepfilled' if split != 'test' else 'step', alpha=0.45 if split != 'test' else 1,
            color=c, lw=1.0, label=lab)
ax.set_xlabel('friction $\\mu$ (1/s), one per episode'); ax.set_ylabel('density')
ax.set_title('(b) friction: training vs held-out', loc='left'); ax.legend(loc='upper right', fontsize=7)
ax.set_xlim(0.4, 3.6)
# (c) time series of one episode
ax = fig.add_subplot(gs[2]); i = pick[0]; t = np.arange(S.shape[1])
occ = M[i] > 0
for tt in np.where(occ)[0]: ax.axvspan(tt - 0.5, tt + 0.5, color='0.88', lw=0)
ax.plot(t, S[i, :, 0], '-', color=ENC, lw=1.0, label='$p_x$ (true)')
ax.plot(t[~occ], O[i, ~occ, 0], 'o', ms=1.8, color=ENC, mec='none', label='$p_x$ observed')
ax2 = ax.twinx(); ax2.spines['right'].set_visible(True)
ax2.plot(t, S[i, :, 2], '-', color=IMG, lw=1.0, label='$q_x$ (true)')
ax2.plot(t, z['test_actions'][i, :, 0] * 0.1, ':', color='0.35', lw=0.8, label='force $a_x h$')
for tt in np.where(Cc[i])[0]: ax.axvline(tt, color=TRUE, lw=0.7, ls='--')
ax.set_xlabel('time step $t$'); ax.set_ylabel('position $p_x$', color=ENC); ax2.set_ylabel('velocity $q_x$ (1/s)', color=IMG)
ax.set_xlim(0, 63); ax.set_ylim(-0.02, 1.02)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2 + [Line2D([], [], color=TRUE, ls='--', lw=0.7)], l1 + l2 + ['wall contact'], loc='upper center',
          bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=7, columnspacing=0.8)
ax.set_title(f'(c) the blue episode of (a); grey: occluded steps', loc='left')
print(f'  occluded fraction of test steps: {M.mean():.3f}; episodes with any occlusion: {(occ_len>0).mean():.3f}; steps with wall contact: {Cc.mean():.3f}')
save(fig, 'fig_pushball_data.pdf')
