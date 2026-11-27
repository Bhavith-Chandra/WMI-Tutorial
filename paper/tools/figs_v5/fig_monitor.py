"""Trust in Case A: attacks on the visible observations that maximize the position probe's error minus lambda times
the residual. (a) probe error and residual vs lambda; (b) a residual monitor against attacks that also
reward low residuals (weight lambda); (c) how much damage those hiding attacks still do."""
from _common import *
print('fig_monitor')
S = rows(f'{EXP}/rev1_stealth_adv.csv')
fig, axes = plt.subplots(1, 3, figsize=(width(1.0), 2.35))
lams = [0.0, 1.0, 10.0, 100.0]; xl = np.arange(4)
EPS = [('0.01', '-', 'o'), ('0.02', '--', 's')]
ax = axes[0]; cl = next(r for r in S if r['setting'] == 'clean')
for c_, nm, col in [('probe_err', 'probe error', SHIFT), ('resid_next', 'next-step residual', MODEL)]:
    for eps, ls, mk in EPS:
        y = [float(next(r for r in S if r['setting'] == f'eps={eps}/lambda={l}')[c_]) for l in lams]
        ax.plot(xl, y, ls, marker=mk, ms=3, color=col, lw=1.1)
    ax.axhline(float(cl[c_]), color=col, lw=LW_REF, ls=':')
ax.text(3.05, float(cl['probe_err']) - 0.0012, 'clean', fontsize=7, color=WORLD_MID, ha='right', va='top')
ax.set_xticks(xl); ax.set_xticklabels(['0', '1', '10', '100']); ax.set_xlabel('hiding weight $\\omega$')
ax.set_ylabel('error / residual'); panel(ax, 'a', 'damage and residuals')
for ax, L, (cols, title, yl) in zip(axes[1:], 'bc', [((('auroc_resid_next', 'next-step residual', MODEL), ('auroc_resid_window', 'window residual', MODEL_LIGHT)), 'monitor AUROC', 'AUROC'),
                                                    ((('frac_probe_err_gt_2x_clean', 'probe error $>2\\times$ clean', SHIFT),), 'episodes still damaged', 'fraction of episodes')]):
    for c_, nm, col in cols:
        for eps, ls, mk in EPS:
            y = [float(next(r for r in S if r['setting'] == f'eps={eps}/lambda={l}')[c_]) for l in lams]
            ax.plot(xl, y, ls, marker=mk, ms=3, color=col, lw=1.1)
    ax.set_xticks(xl); ax.set_xticklabels(['0', '1', '10', '100']); ax.set_xlabel('hiding weight $\\omega$'); ax.set_ylabel(yl)
    ax.set_ylim(0, 1.02); panel(ax, L, title)
refline(axes[1], y=0.5, color=TWIN, ls=':'); axes[1].text(3, 0.52, 'chance', fontsize=7, color=WORLD_MID, ha='right')
fig.legend(handles=[Line2D([], [], color=SHIFT, label='probe error / damaged episodes'), Line2D([], [], color=MODEL, label='next-step residual'),
                    Line2D([], [], color=MODEL_LIGHT, label='window residual'), Line2D([], [], color=WORLD_MID, ls='-', marker='o', ms=3, label='$\\epsilon=0.01$'),
                    Line2D([], [], color=WORLD_MID, ls='--', marker='s', ms=3, label='$\\epsilon=0.02$')], loc='outside lower center', ncol=5)
save(fig, 'fig_monitor.pdf')
