"""Joint edits in Case A: agreement and slope of the model's response with the world's, per variable,
one step and averaged over 1-16 steps, against random edits of equal norm (rev1_edits.csv)."""
from _common import *
print('fig_edits')
R = rows(f'{EXP}/rev1_edits.csv')
get = lambda v, d, m: next(r for r in R if r['variable'] == v and r['direction_horizon'] == d and r['metric'] == m)
V = [('x', '$p_x$'), ('y', '$p_y$'), ('u', '$q_x$'), ('w', '$q_y$'), ('mu', '$\\mu$')]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.0), sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, met, title, xl in [(axes[0], 'slope', '(a) slope: fraction of the true effect reproduced', (-0.12, 1.12)),
                           (axes[1], 'agreement', '(b) agreement (1 = perfect, 0 = no change)', (-0.35, 1.05))]:
    for j, (v, lab) in enumerate(V):
        y = len(V) - 1 - j
        for d, off, c, mk, nm in [('probe/k1', 0.2, ENC, 'o', 'joint edit, $k{=}1$'), ('probe/k1to16', 0.0, IMG, 's', 'joint edit, mean over $k{=}1$–$16$'),
                                  ('random/k1', -0.2, GREY, 'D', 'random edit, $k{=}1$')]:
            r = get(v, d, met); mu_ = float(r['mean']); lo, hi = lit(r['seed_ci95']); b = lit(r['boot_ci95'])
            clipped = mu_ < xl[0]
            if clipped:
                ax.annotate(f'{mu_:.1f}', xy=(xl[0], y + off), xytext=(xl[0] + 0.12, y + off), fontsize=7, va='center', color=c,
                            arrowprops=dict(arrowstyle='->', lw=0.6, color=c))
                continue
            ax.plot([max(lo, xl[0]), min(hi, xl[1])], [y + off] * 2, '-', color=c, lw=0.9, alpha=0.6)
            ax.plot(mu_, y + off, mk, color=c, ms=3.4, mec='white', mew=0.3, label=nm if j == 0 else None)
    ax.axvline(0, color='0.4', lw=0.6); ax.axvline(1, color=TRUE, lw=0.8, ls='--')
    ax.set_xlim(*xl); ax.set_ylim(-0.6, len(V) - 0.4); ax.set_title(title, loc='left')
    ax.set_yticks(range(len(V))); ax.set_yticklabels([l for _, l in V][::-1])
    for yy in np.arange(len(V) - 1) + 0.5: ax.axhline(yy, color='0.92', lw=0.6, zorder=0)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 1.1), ncol=3, fontsize=7)
axes[0].text(0.985, -0.42, 'world', color=TRUE, fontsize=7, ha='right', va='center')
fig.supxlabel('mean over three seeds; bars: 95% seed interval', fontsize=7, y=-0.06)
save(fig, 'fig_edits.pdf')
