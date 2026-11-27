"""What each technique costs and needs, as measured on PushBall (v5_cost_table.csv): wall-clock per run (log scale)
and a requirement matrix (filled: needed; half: needed only for a comparison or validation; empty: not needed)."""
from _common import *
print('fig_costs')
R = rows(f'{AUD}/v5_cost_table.csv')
CORNER = {'Probes': 'R', 'Transfer': 'R', 'Surprise': 'R', 'Representation corner': 'R', 'Belief diff': 'B', 'Logged-push': 'B', 'Metamorphic': 'B',
          'Exploitation': 'B', 'WM-relative': 'B', 'Behaviour corner': 'B', 'Cross-seed': 'B', 'Controllability': 'I', 'Gramian': 'I',
          'Interventional': 'I', 'Joint edits': 'I', 'DAS': 'I', 'Decision': 'I', 'Encoding': '-', 'Training': '-'}
GROUPS = [('R', 'representation'), ('I', 'intervention'), ('B', 'behaviour'), ('-', 'shared / reference')]
def corner(t): return next(v for k, v in CORNER.items() if t.startswith(k))
def level(s):
    s = s.strip().lower()
    if s.startswith('yes') and 'or real' not in s: return 1.0
    if s.startswith('no') and not s.startswith('no if') and not s.startswith('no for'): return 0.0
    if s in ('-', ''): return np.nan
    return 0.5
names = [r['technique'].replace('(B1 intervention corner)', '(B1)').replace(', one restart (fit)', ' fit, one restart') for r in R]
mean = np.array([max(float(r['wallclock_s_mean_per_run']), 0.05) for r in R])
mx = np.array([float(r['wallclock_s_max']) if r['wallclock_s_max'] else np.nan for r in R])
req = np.array([[level(r[k]) for k in ['needs_simulator', 'needs_ground_truth_labels', 'needs_real_executions', 'needs_retraining']] for r in R])
# rows grouped by evidence corner (as in Table 3), most expensive first within a group; one gap row between groups
order, ypos, gy, y0 = [], [], [], 0.0
for g, _ in GROUPS:
    idx = [i for i in np.argsort(mean)[::-1] if corner(R[i]['technique']) == g]
    gy.append((y0, y0 + len(idx) - 1))
    for i in idx: order.append(i); ypos.append(y0); y0 += 1
    y0 += 1.1
ypos = np.array(ypos)
fig, axes = plt.subplots(1, 2, figsize=(width(1.0), 4.1), sharey=True, gridspec_kw=dict(width_ratios=[2.3, 1]))
ax = axes[0]
for yy, i in zip(ypos, order):
    c = MODEL if corner(R[i]['technique']) != '-' else TWIN
    ax.barh(yy, mean[i], 0.68, color=c)
    if not np.isnan(mx[i]) and mx[i] > mean[i] * 1.05: ax.plot([mean[i], mx[i]], [yy, yy], '-', color=WORLD_MID, lw=0.7); ax.plot(mx[i], yy, '|', color=WORLD_MID, ms=4)
    lab = '<0.1 s' if float(R[i]['wallclock_s_mean_per_run']) < 0.1 else f'{mean[i]:.0f} s' if mean[i] >= 10 else f'{mean[i]:.1f} s'
    ax.text(0.042, yy, lab, va='center', ha='left', fontsize=7, color='w' if mean[i] > 0.4 else 'k')
ax.set_xscale('log'); ax.set_xlim(0.04, 600); ax.set_yticks(ypos); ax.set_yticklabels([names[i] for i in order]); ax.invert_yaxis()
for (g, lab), (a_, b_) in zip(GROUPS, gy):
    ax.text(0.043, a_ - 0.95, lab, ha='left', va='center', fontsize=7, style='italic', color=WORLD_MID)
ax.set_xlabel('wall-clock per run (s, two CPU threads); whisker: slowest run'); panel(ax, 'a', 'cost on PushBall, grouped by evidence corner')
ax = axes[1]
for yy, i in zip(ypos, order):
    for j in range(4):
        v = req[i, j]
        if np.isnan(v): ax.text(j, yy, '–', ha='center', va='center', fontsize=7); continue
        ax.scatter(j, yy, s=26, facecolors='w', edgecolors=WORLD, linewidths=0.6, zorder=2)
        if v == 1: ax.scatter(j, yy, s=26, color=WORLD, zorder=3)
        elif v == 0.5: ax.scatter(j, yy, s=26, color=WORLD, marker=matplotlib.markers.MarkerStyle('o', fillstyle='left'), zorder=3, linewidths=0)
ax.set_xticks(range(4)); ax.set_xticklabels(['simulator', 'labels', 'real exec.', 'retraining'], rotation=35, ha='right', rotation_mode='anchor')
ax.set_xlim(-0.6, 3.6); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
panel(ax, 'b', 'needs')
for k_, yy in enumerate(ypos):
    if k_ % 2 == 0: axes[1].axhspan(yy - 0.5, yy + 0.5, color='0.96', zorder=0)

save(fig, 'fig_costs.pdf')
