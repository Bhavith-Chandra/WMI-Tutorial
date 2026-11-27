"""Joint edits in Case A: agreement and slope of the model's response with the world's, per variable,
one step and averaged over 1-16 steps, against random edits of equal norm (rev1_edits.csv)."""
from _common import *
print('fig_edits')
R = rows(f'{EXP}/rev1_edits.csv')
get = lambda v, d, m: next(r for r in R if r['variable'] == v and r['direction_horizon'] == d and r['metric'] == m)
V = [('x', '$p_x$'), ('y', '$p_y$'), ('u', '$q_x$'), ('w', '$q_y$'), ('mu', '$\\mu$')]
fig, axes = plt.subplots(1, 2, figsize=(width(1.0), 2.3), sharey=True)
for ax, L, met, title, xl in [(axes[0], 'a', 'slope', 'slope: fraction of the true effect reproduced', (-0.12, 1.12)),
                              (axes[1], 'b', 'agreement', 'agreement (1 = perfect, 0 = no change)', (-0.35, 1.05))]:
    for j, (v, lab) in enumerate(V):
        y = len(V) - 1 - j
        for d, off, c, mk, nm in [('probe/k1', 0.2, MODEL, 'o', 'joint edit, $k{=}1$'), ('probe/k1to16', 0.0, MODEL_DARK, 's', 'joint edit, mean over $k{=}1$–$16$'),
                                  ('random/k1', -0.2, RANDOM, 'D', 'random edit, $k{=}1$')]:
            r = get(v, d, met); mu_ = float(r['mean']); lo, hi = lit(r['seed_ci95'])
            if mu_ < xl[0]:
                ax.annotate(f'{mu_:.1f}', xy=(xl[0], y + off), xytext=(xl[0] + 0.12, y + off), fontsize=7, va='center', color=WORLD_MID,
                            arrowprops=dict(arrowstyle='->', lw=0.6, color=WORLD_MID))
                continue
            ax.plot([max(lo, xl[0]), min(hi, xl[1])], [y + off] * 2, '-', color=c if c != RANDOM else WORLD_MID, lw=0.8, alpha=0.8)
            ax.plot(mu_, y + off, mk, color=c, ms=MS, mec=WORLD_MID if c == RANDOM else 'white', mew=0.4, label=nm if j == 0 else None)
    ax.axvline(0, color=TWIN, lw=LW_REF); ax.axvline(1, color=WORLD, lw=LW_REF, ls='--')
    ax.set_xlim(*xl); ax.set_ylim(-0.6, len(V) - 0.4); panel(ax, L, title)
    ax.set_yticks(range(len(V))); ax.set_yticklabels([l for _, l in V][::-1])
    for yy in np.arange(len(V) - 1) + 0.5: ax.axhline(yy, color=GRID, lw=0.6, zorder=0)
    ax.set_xlabel('mean over three seeds; bars: 95% seed interval')
axes[0].text(0.985, -0.42, 'world', color=WORLD, fontsize=7, ha='right', va='center')
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncol=3)
save(fig, 'fig_edits.pdf')
