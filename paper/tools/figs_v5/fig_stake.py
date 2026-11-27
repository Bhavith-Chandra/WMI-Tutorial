"""Stake in Case A: (a) exploitability gap, selection-induced optimism, the exchangeable-error null and regret,
at the training force and three times it; (b) decision relevance of edits; (c) where chosen plans go."""
from _common import *
print('fig_stake')
B = {r['key']: r for r in rows(f'{AUD}/v5_B5_omega.csv')}
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.2), gridspec_kw=dict(width_ratios=[1.45, 1.25, 0.8], wspace=0.42))
ax = axes[0]
Q = [('xgap', '$\\mathrm{XGap}$', IMG), ('omega_mean', '$\\Omega$', ORANGE), ('exchangeable_null_xgap', 'null XGap', GREY), ('regret', 'regret', ENC)]
w = 0.2
for j, (q, lab, c) in enumerate(Q):
    for i, sg in enumerate(['1.0', '3.0']):
        r = B[f'B5/sigma={sg}/{q}']; m = float(r['mean']); lo, hi = float(r['seed_ci95_lo']), float(r['seed_ci95_hi']); ps = lit(r['per_seed'])
        xx = i + (j - 1.5) * w
        ax.bar(xx, m, w * 0.9, color=c, alpha=0.85 if q != 'exchangeable_null_xgap' else 0.45, label=lab if i == 0 else None,
               yerr=[[m - lo], [hi - m]], error_kw=dict(lw=0.6, capsize=1.4))
        ax.plot([xx] * 3, ps, '.', color='k', ms=1.8)
ax.set_xticks([0, 1]); ax.set_xticklabels(['training force', '$3\\times$ training force']); ax.set_ylabel('final distance to goal')
ax.set_title('(a) optimism of the chosen plan', loc='left'); ax.legend(fontsize=7, loc='upper left', ncol=2)
ax.set_ylim(0, 0.3)
ax = axes[1]
D = rows(f'{EXP}/caseA_decision_relevance.csv'); gd = lambda e, q: next(r for r in D if r['edit'] == e and r['quantity'] == q)
E = [('velocity_u+0.3', '$q_x{+}0.3$'), ('position_x+0.1', '$p_x{+}0.1$'), ('friction_mu+0.4', '$\\mu{+}0.4$')]
for j, (q, lab, c, mk) in enumerate([('frac_plan_changed_edit', 'edit', ORANGE, 'o'), ('frac_plan_changed_random', 'random edit, same norm', GREY, 's'),
                                     ('frac_true_planner_changed', 'true planner after edit', TRUE, '^')]):
    for i, (e, _) in enumerate(E):
        r = gd(e, q); m = float(r['mean']); lo, hi = lit(r['seed_ci95'])
        xx = i + (j - 1) * 0.22
        ax.plot([xx, xx], [lo, hi], '-', color=c, lw=0.9, alpha=0.7); ax.plot(xx, m, mk, color=c, ms=4, mec='white', mew=0.3, label=lab if i == 0 else None)
ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in E]); ax.set_ylim(0, 1); ax.set_ylabel('fraction of plans changed')
ax.set_title('(b) decision relevance', loc='left'); ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, columnspacing=0.6)
ax = axes[2]
P = {(r['action_scale'], r['quantity']): r for r in rows(f'{EXP}/caseA_planner.csv')}
for i, (q, lab, c) in enumerate([('wall_contact_frac_chosen', 'chosen', IMG), ('wall_contact_frac_random', 'random', GREY)]):
    for k_, sg in enumerate(['sigma=1.0', 'sigma=3.0']):
        r = P[(sg, q)]; m = float(r['mean']); lo, hi = lit(r['seed_ci95'])
        ax.bar(k_ + (i - 0.5) * 0.36, m, 0.33, color=c, alpha=0.85, yerr=[[m - lo], [hi - m]], error_kw=dict(lw=0.6, capsize=1.4), label=lab if k_ == 0 else None)
ax.set_xticks([0, 1]); ax.set_xticklabels(['$1\\times$', '$3\\times$']); ax.set_xlabel('candidate force'); ax.set_ylim(0, 1)
ax.set_ylabel('plans that hit a wall'); ax.set_title('(c) where plans go', loc='left'); ax.legend(fontsize=7, loc='upper left')
save(fig, 'fig_stake.pdf')
