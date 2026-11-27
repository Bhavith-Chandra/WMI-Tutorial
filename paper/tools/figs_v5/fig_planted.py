"""Step 6 positive control: each instrument on the original model and two planted variants (v5_B1_planted.csv).
Colour of the instrument reading: blue on the original trained model, orange on the planted variants; controls grey."""
from _common import *
print('fig_planted')
K = {(r['model'], r['key']): r for r in rows(f'{AUD}/v5_B1_planted.csv')}
rows(f'{AUD}/v5_B1_verdicts.csv')
MODELS = [('original', 'original'), ('mu_input', 'friction as input'), ('vel_obs', 'velocity observed')]
MCOL = {'original': MODEL, 'mu_input': PLANTED, 'vel_obs': PLANTED}
def g(m, k):
    r = K[(m, k)]; return float(r['mean']), float(r['seed_ci95_lo']), float(r['seed_ci95_hi']), np.array(lit(r['per_seed']))
fig, axes = plt.subplots(1, 4, figsize=(width(1.0), 2.5))
x = np.arange(3)
def dots(ax, key, mk, off=0.0, ctrl=None):
    for i, (m, _) in enumerate(MODELS):
        mu_, lo, hi, ps = g(m, key)
        c = ctrl if ctrl else MCOL[m]
        ax.errorbar(x[i] + off, mu_, yerr=[[mu_ - lo], [hi - mu_]], fmt=mk, color=c, mec=WORLD_MID if c == RANDOM else c, ms=MS + 0.3, **EB)
        ax.plot(np.full(3, x[i] + off + 0.07), ps, '.', color=c if c != RANDOM else WORLD_MID, ms=2, alpha=0.7)
def fmt(ax, L, title):
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in MODELS], rotation=25, ha='right', rotation_mode='anchor'); panel(ax, L, title)
    ax.set_xlim(-0.5, 2.5)
ax = axes[0]; dots(ax, 'rep_k8_r2_trained', 'o', -0.12); dots(ax, 'rep_k8_r2_twin', 's', 0.12, ctrl=TWIN)
fmt(ax, 'a', 'probe $R^2$, imagined'); ax.set_ylabel('$R^2$ for $\\mu$, $k{=}8$')
ax = axes[1]; dots(ax, 'beh_slope', 'D'); ax.axhline(0, color=TWIN, lw=LW_REF); refline(ax, y=1)
fmt(ax, 'b', 'belief-diff slope'); ax.set_ylabel('slope of $\\hat\\mu$ on $\\mu$')
ax = axes[2]; dots(ax, 'graph_k4_u_mu_model', 'o', -0.12); dots(ax, 'graph_k4_u_mu_random', 'D', 0.12, ctrl=RANDOM)
refline(ax, y=float(K[('original', 'graph_k4_u_mu_true_abs')]['mean']))
fmt(ax, 'c', 'graph $q\\leftarrow\\mu$, 4 steps'); ax.set_ylabel('response (std units)')
ax = axes[3]; dots(ax, 'dec_changed_edit', 'o', -0.12); dots(ax, 'dec_changed_random', 'D', 0.12, ctrl=RANDOM)
refline(ax, y=float(K[('original', 'dec_true_planner_changed')]['mean']))
fmt(ax, 'd', 'decision relevance'); ax.set_ylabel('fraction of plans changed'); ax.set_ylim(0, 1)
fig.legend(handles=[Line2D([], [], marker='o', ls='', color=MODEL, label='original trained model'),
                    Line2D([], [], marker='o', ls='', color=PLANTED, label='planted variant'),
                    Line2D([], [], marker='s', ls='', color=TWIN, label='untrained twin'),
                    Line2D([], [], marker='D', ls='', color=RANDOM, mec=WORLD_MID, label='random edit'),
                    Line2D([], [], ls='--', color=WORLD, lw=LW_REF, label='world / true planner')], loc='outside lower center', ncol=5)
save(fig, 'fig_planted.pdf')
