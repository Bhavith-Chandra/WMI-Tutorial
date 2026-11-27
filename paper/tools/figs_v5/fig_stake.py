"""Stake in Case A: (a) exploitability gap, selection-induced optimism, the exchangeable-error null and regret,
at the training force and three times it; (b) decision relevance of edits; (c) where chosen plans go."""
from _common import *
print('fig_stake')
B = {r['key']: r for r in rows(f'{AUD}/v5_B5_omega.csv')}
fig, axes = plt.subplots(1, 3, figsize=(width(1.0), 2.45), gridspec_kw=dict(width_ratios=[1.45, 1.25, 0.8]))
ax = axes[0]
Q = [('xgap', '$\\mathrm{XGap}$', MODEL, None), ('omega_mean', '$\\Omega$', MODEL_LIGHT, None),
     ('exchangeable_null_xgap', 'null XGap', TWIN, None), ('regret', 'regret (world)', WORLD, None)]
w = 0.2
for j, (q, lab, c, h) in enumerate(Q):
    for i, sg in enumerate(['1.0', '3.0']):
        r = B[f'B5/sigma={sg}/{q}']; m = float(r['mean']); lo, hi = float(r['seed_ci95_lo']), float(r['seed_ci95_hi']); ps = lit(r['per_seed'])
        xx = i + (j - 1.5) * w
        ax.bar(xx, m, w * 0.9, color=c, label=lab if i == 0 else None, yerr=[[m - lo], [hi - m]], error_kw=EBK)
        ax.plot([xx] * 3, ps, '.', color='w' if c in (MODEL, WORLD) else 'k', ms=1.8)
ax.set_xticks([0, 1]); ax.set_xticklabels(['training force', '$3\\times$ training force']); ax.set_ylabel('final distance to goal')
panel(ax, 'a', 'optimism of the chosen plan'); ax.legend(loc='upper left', ncol=2)
ax.set_ylim(0, 0.3)
ax = axes[1]
D = rows(f'{EXP}/caseA_decision_relevance.csv'); gd = lambda e, q: next(r for r in D if r['edit'] == e and r['quantity'] == q)
E = [('velocity_u+0.3', '$q_x{+}0.3$'), ('position_x+0.1', '$p_x{+}0.1$'), ('friction_mu+0.4', '$\\mu{+}0.4$')]
for j, (q, lab, c, mk) in enumerate([('frac_plan_changed_edit', 'edit of the model', MODEL, 'o'), ('frac_plan_changed_random', 'random edit, same norm', RANDOM, 's'),
                                     ('frac_true_planner_changed', 'true planner after edit', WORLD, '^')]):
    for i, (e, _) in enumerate(E):
        r = gd(e, q); m = float(r['mean']); lo, hi = lit(r['seed_ci95'])
        xx = i + (j - 1) * 0.22
        ax.errorbar(xx, m, yerr=[[m - lo], [hi - m]], fmt=mk, color=c, mec=WORLD_MID if c == RANDOM else c, ms=MS + 0.5, label=lab if i == 0 else None, **EB)
ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in E]); ax.set_ylim(0, 1); ax.set_ylabel('fraction of plans changed')
panel(ax, 'b', 'decision relevance'); ax.legend(loc='upper left', bbox_to_anchor=(0, -0.13), ncol=2, columnspacing=0.6)
ax = axes[2]
P = {(r['action_scale'], r['quantity']): r for r in rows(f'{EXP}/caseA_planner.csv')}
for i, (q, lab, c, h) in enumerate([('wall_contact_frac_chosen', 'chosen', MODEL, None), ('wall_contact_frac_random', 'random', RANDOM, RANDOM_HATCH)]):
    for k_, sg in enumerate(['sigma=1.0', 'sigma=3.0']):
        r = P[(sg, q)]; m = float(r['mean']); lo, hi = lit(r['seed_ci95'])
        ax.bar(k_ + (i - 0.5) * 0.36, m, 0.33, color=c, hatch=h, edgecolor='white' if h else c, lw=0, yerr=[[m - lo], [hi - m]], error_kw=EBK, label=lab if k_ == 0 else None)
ax.set_xticks([0, 1]); ax.set_xticklabels(['$1\\times$', '$3\\times$']); ax.set_xlabel('candidate force'); ax.set_ylim(0, 1)
ax.set_ylabel('plans that hit a wall'); panel(ax, 'c', 'where plans go'); ax.legend(loc='upper left')
save(fig, 'fig_stake.pdf')
