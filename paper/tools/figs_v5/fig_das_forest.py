"""Rollout interchange in Case A: margin over the null and random controls for every alignment fit
(three seeds x four restarts), velocity and friction (rev3_das_restarts.csv)."""
from _common import *
print('fig_das_forest')
R = rows(f'{EXP}/rev3_das_restarts.csv')
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.1), sharey=True, gridspec_kw=dict(wspace=0.1))
cols = [ENC, ORANGE, HEAD]
panels = [('vel', 'delta_iia_k0', '(a) velocity, first predicted step'), ('vel', 'delta_iia_k1', '(b) velocity, next step'),
          ('mu', 'summary', '(c) friction, mean over horizons')]
for ax, (v, c_, title) in zip(axes, panels):
    rr = [r for r in R if r['variable'] == v]
    vals = np.array([float(r[c_]) for r in rr]); y = np.arange(len(rr))[::-1]
    for (r, yy, val) in zip(rr, y, vals):
        ax.plot(val, yy, 'o', color=cols[int(r['seed'])], ms=3.6, mec='white', mew=0.3)
    m = vals.mean(); sd = vals.std(ddof=1); lo, hi = m - sd, m + sd   # the text reports [0.33, 0.44] = mean +- 1 s.d. over 12 fits
    ax.axvspan(lo, hi, color='0.85', lw=0, zorder=0); ax.axvline(m, color='k', lw=0.9)
    ax.axvline(0, color='0.4', lw=0.6, ls=':')
    ax.set_title(title, loc='left'); ax.set_xlabel('margin over null / random')
    print(f'  {v}/{c_}: mean {m:.4f}, +-1 s.d. over 12 fits [{lo:.4f}, {hi:.4f}], range [{vals.min():.3f}, {vals.max():.3f}]')
    if v == 'mu': ax.set_xlim(-0.004, 0.012)
axes[0].set_yticks(np.arange(12)[::-1]); axes[0].set_yticklabels([f's{r["seed"]} r{r["restart"]}' for r in R if r['variable'] == 'vel'], fontsize=7)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
fig.legend(handles=[Line2D([], [], marker='o', ls='', color=cols[s], label=f'seed {s}') for s in range(3)] +
           [Line2D([], [], color='k', lw=0.9, label='mean of 12 fits'), Patch(color='0.85', label='$\\pm1$ s.d. over fits')],
           loc='upper center', bbox_to_anchor=(0.5, 1.1), ncol=5, fontsize=7)
save(fig, 'fig_das_forest.pdf')
