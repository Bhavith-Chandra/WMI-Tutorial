"""Step 6 positive control: each instrument on the original model and two planted variants (v5_B1_planted.csv)."""
from _common import *
print('fig_planted')
K = {(r['model'], r['key']): r for r in rows(f'{AUD}/v5_B1_planted.csv')}
rows(f'{AUD}/v5_B1_verdicts.csv')
MODELS = [('original', 'original'), ('mu_input', 'friction as input'), ('vel_obs', 'velocity observed')]
def g(m, k):
    r = K[(m, k)]; return float(r['mean']), float(r['seed_ci95_lo']), float(r['seed_ci95_hi']), np.array(lit(r['per_seed']))
fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.15), gridspec_kw=dict(wspace=0.55))
x = np.arange(3)
def dots(ax, xs, key, c, mk, lab, off=0.0):
    for i, (m, _) in enumerate(MODELS):
        mu_, lo, hi, ps = g(m, key)
        ax.plot([xs[i] + off] * 2, [lo, hi], '-', color=c, lw=0.9, alpha=0.7)
        ax.plot(xs[i] + off, mu_, mk, color=c, ms=4, mec='white', mew=0.3, label=lab if i == 0 else None)
        ax.plot(np.full(3, xs[i] + off + 0.08), ps, '.', color=c, ms=2, alpha=0.6)
def fmt(ax, title):
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in MODELS], rotation=28, ha='right', fontsize=7); ax.set_title(title, loc='left', fontsize=7.8)
ax = axes[0]; dots(ax, x, 'rep_k8_r2_trained', ENC, 'o', 'trained', -0.12); dots(ax, x, 'rep_k8_r2_twin', GREY, 's', 'untrained twin', 0.12)
fmt(ax, '(a) probe $R^2$, imagined'); ax.set_ylabel('$R^2$ for $\\mu$, $k{=}8$')
ax = axes[1]; dots(ax, x, 'beh_slope', IMG, 'D', 'slope'); ax.axhline(0, color='0.5', lw=0.6); ax.axhline(1, color=TRUE, lw=0.7, ls='--')
fmt(ax, '(b) belief-diff slope'); ax.set_ylabel('slope of $\\hat\\mu$ on $\\mu$')
ax = axes[2]; dots(ax, x, 'graph_k4_u_mu_model', HEAD, 'o', 'edit $\\mu$', -0.12); dots(ax, x, 'graph_k4_u_mu_random', GREY, 's', 'random edit', 0.12)
ax.axhline(float(K[('original', 'graph_k4_u_mu_true_abs')]['mean']), color=TRUE, lw=0.7, ls='--', label='world')
fmt(ax, '(c) graph $q\\leftarrow\\mu$, 4 steps'); ax.set_ylabel('response (std units)')
ax = axes[3]; dots(ax, x, 'dec_changed_edit', ORANGE, 'o', 'edit $\\mu$', -0.12); dots(ax, x, 'dec_changed_random', GREY, 's', 'random edit', 0.12)
ax.axhline(float(K[('original', 'dec_true_planner_changed')]['mean']), color=TRUE, lw=0.7, ls='--', label='true planner')
fmt(ax, '(d) decision relevance'); ax.set_ylabel('fraction of plans changed'); ax.set_ylim(0, 1)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker='o', ls='', color='0.25', label='trained model / friction edit (colour by panel)'),
                    Line2D([], [], marker='s', ls='', color=GREY, label='untrained twin / random edit'),
                    Line2D([], [], ls='--', color=TRUE, label='world / true planner')], loc='upper center', bbox_to_anchor=(0.5, 1.1), ncol=3, fontsize=7)
save(fig, 'fig_planted.pdf')
