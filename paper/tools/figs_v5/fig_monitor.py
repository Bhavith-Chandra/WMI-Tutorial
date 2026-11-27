"""Trust in Case A: attacks on the visible observations that maximize the position probe's error minus lambda times
the residual. (a) probe error and residual vs lambda; (b) a residual monitor against attacks that also
reward low residuals (weight lambda); (c) how much damage those hiding attacks still do."""
from _common import *
print('fig_monitor')
S = rows(f'{EXP}/rev1_stealth_adv.csv')
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.1), gridspec_kw=dict(wspace=0.45))
lams = [0.0, 1.0, 10.0, 100.0]; xl = np.arange(4)
ax = axes[0]; cl = next(r for r in S if r['setting'] == 'clean')
for c_, nm, col in [('probe_err', 'probe error', IMG), ('resid_next', 'next-step residual', ENC)]:
    for eps, ls in [('0.01', '-'), ('0.02', '--')]:
        y = [float(next(r for r in S if r['setting'] == f'eps={eps}/lambda={l}')[c_]) for l in lams]
        ax.plot(xl, y, ls, marker='o', ms=2.6, color=col, lw=1.0, label=f'{nm}, $\\epsilon{{=}}{eps}$')
    ax.axhline(float(cl[c_]), color=col, lw=0.7, ls=':')
ax.text(3.05, float(cl['probe_err']) - 0.0012, 'clean', fontsize=7, color='0.35', ha='right', va='top')
ax.set_xticks(xl); ax.set_xticklabels(['0', '1', '10', '100']); ax.set_xlabel('hiding weight $\\omega$')
ax.set_ylabel('error / residual'); ax.set_title('(a) damage and residuals', loc='left')
for ax, (cols, title, yl) in zip(axes[1:], [((('auroc_resid_next', 'next-step residual', ENC), ('auroc_resid_window', 'window residual', HEAD)), '(b) monitor AUROC vs hiding weight', 'AUROC'),
                                            ((('frac_probe_err_gt_2x_clean', 'probe error $>2\\times$ clean', IMG),), '(c) episodes still damaged', 'fraction of episodes')]):
    for c_, nm, col in cols:
        for eps, ls in [('0.01', '-'), ('0.02', '--')]:
            y = [float(next(r for r in S if r['setting'] == f'eps={eps}/lambda={l}')[c_]) for l in lams]
            ax.plot(xl, y, ls, marker='o', ms=2.6, color=col, lw=1.0, label=f'{nm}, $\\epsilon{{=}}{eps}$')
    ax.set_xticks(xl); ax.set_xticklabels(['0', '1', '10', '100']); ax.set_xlabel('hiding weight $\\omega$'); ax.set_ylabel(yl)
    ax.set_ylim(0, 1.02); ax.set_title(title, loc='left')
axes[1].axhline(0.5, color='0.5', lw=0.6, ls=':'); axes[1].text(3, 0.52, 'chance', fontsize=7, color='0.4', ha='right')
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=IMG, label='probe error / damaged episodes'), Line2D([], [], color=ENC, label='next-step residual'),
                    Line2D([], [], color=HEAD, label='window residual'), Line2D([], [], color='0.3', ls='-', marker='o', ms=2.6, label='$\\epsilon=0.01$'),
                    Line2D([], [], color='0.3', ls='--', marker='o', ms=2.6, label='$\\epsilon=0.02$')], loc='upper center', bbox_to_anchor=(0.5, 1.1), ncol=5, fontsize=7)
save(fig, 'fig_monitor.pdf')
