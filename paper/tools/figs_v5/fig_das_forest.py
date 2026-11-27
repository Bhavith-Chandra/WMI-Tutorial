"""Rollout interchange in Case A: margin over the null and random controls for every alignment fit
(three seeds x four restarts), velocity and friction (rev3_das_restarts.csv)."""
from _common import *
print('fig_das_forest')
R = rows(f'{EXP}/rev3_das_restarts.csv')
fig, axes = plt.subplots(1, 3, figsize=(width(1.0), 2.45), sharey=True)
panels = [('vel', 'delta_iia_k0', 'velocity, first predicted step'), ('vel', 'delta_iia_k1', 'velocity, next step'),
          ('mu', 'summary', 'friction, mean over horizons')]
for ax, L, (v, c_, title) in zip(axes, 'abc', panels):
    rr = [r for r in R if r['variable'] == v]
    vals = np.array([float(r[c_]) for r in rr]); y = np.arange(len(rr))[::-1]
    for (r, yy, val) in zip(rr, y, vals):
        s = int(r['seed']); ax.plot(val, yy, SEED_MK[s], color=SEEDS[s], ms=MS, mec='white', mew=0.3)
    m = vals.mean(); sd = vals.std(ddof=1); lo, hi = m - sd, m + sd   # the text reports [0.33, 0.44] = mean +- 1 s.d. over 12 fits
    ax.axvspan(lo, hi, color=GRID, lw=0, zorder=0); ax.axvline(m, color=WORLD, lw=0.9)
    ax.axvline(0, color=TWIN, lw=LW_REF, ls=':')
    panel(ax, L, title); ax.set_xlabel('margin over null / random')
    print(f'  {v}/{c_}: mean {m:.4f}, +-1 s.d. over 12 fits [{lo:.4f}, {hi:.4f}], range [{vals.min():.3f}, {vals.max():.3f}]')
    if v == 'mu': ax.set_xlim(-0.004, 0.012); ax.set_xticks([0, 0.004, 0.008, 0.012])
    elif c_ == 'delta_iia_k0': ax.set_xticks([0, 0.2, 0.4])
    else: ax.set_xticks([0, 0.1, 0.2, 0.3])
axes[0].set_yticks(np.arange(12)[::-1]); axes[0].set_yticklabels([f's{r["seed"]} r{r["restart"]}' for r in R if r['variable'] == 'vel'])
fig.legend(handles=[Line2D([], [], marker=SEED_MK[s], ls='', color=SEEDS[s], label=f'seed {s}') for s in range(3)] +
           [Line2D([], [], color=WORLD, lw=0.9, label='mean of 12 fits'), Patch(color=GRID, label='$\\pm1$ s.d. over fits')],
           loc='outside lower center', ncol=5)
save(fig, 'fig_das_forest.pdf')
