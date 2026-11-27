"""Guarantees relative to the model (Case A, tau = 0.02): per-step miss rate of the decoded one-step prediction on
logged and executed trajectories, and the union bound against the observed probability of any miss (v5_C6_guarantee.csv)."""
from _common import *
print('fig_guarantee')
C6 = {r['key']: r for r in rows(f'{AUD}/v5_C6_guarantee.csv')}
sets = [('logged_test_all600', 'logged test trajectories', GREY, 's', '--'), ('sigma=1.0/executed_chosen_plan', 'executed plans, training force', ENC, 'o', '-'),
        ('sigma=3.0/executed_chosen_plan', 'executed plans, $3\\times$ force', IMG, '^', '-')]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.05), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.32))
ax = axes[0]; t = np.arange(1, 11)
for key, lab, c, mk, ls in sets:
    r = C6[f'C6/{key}/per_step_miss']; m = np.array(lit(r['mean'])); lo = np.array(lit(r['seed_ci95_lo'])); hi = np.array(lit(r['seed_ci95_hi']))
    ax.plot(t, m, ls, marker=mk, ms=2.8, color=c, lw=1.0, label=lab); ax.fill_between(t, lo, hi, color=c, alpha=0.13, lw=0)
ax.axhline(0.1, color='0.4', lw=0.6, ls=':'); ax.text(1.0, 0.09, '$1/H$', fontsize=7, va='top', color='0.35')
ax.set_xlabel('step of the ten-step plan'); ax.set_ylabel('miss rate, error $>\\tau{=}0.02$'); ax.set_ylim(0, 0.62); ax.set_xticks([1, 4, 7, 10])
ax.set_title('(a) per-step miss rate', loc='left'); ax.legend(fontsize=7, loc='upper left')
ax = axes[1]; x = np.arange(3); w = 0.36
for j, (q, lab, c) in enumerate([('union_bound', 'union bound', '0.6'), ('empirical_any_miss', 'observed: any miss', ORANGE)]):
    for i, (key, _, _, _, _) in enumerate(sets):
        r = C6[f'C6/{key}/{q}']; m = float(r['mean']); lo, hi = float(r['seed_ci95_lo']), float(r['seed_ci95_hi'])
        ax.bar(i + (j - 0.5) * w, m, w * 0.92, color=c, label=lab if i == 0 else None, yerr=[[m - lo], [hi - m]], error_kw=dict(lw=0.6, capsize=1.4))
        ax.text(i + (j - 0.5) * w, max(hi, 1.0) + 0.08, f'{m:.2f}', ha='center', fontsize=7)
ax.axhline(1, color='k', lw=0.7); ax.text(-0.45, 2.2, 'bound $>1$: vacuous', fontsize=7, ha='left', va='bottom')
ax.set_xticks(x); ax.set_xticklabels(['logged', 'executed, $1\\times$', 'executed, $3\\times$'], fontsize=7)
ax.set_ylabel('probability over 10 steps'); ax.set_ylim(0, 5.0); ax.set_title('(b) union bound vs observed', loc='left'); ax.legend(fontsize=7, loc='upper left')
save(fig, 'fig_guarantee.pdf')
