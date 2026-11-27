"""What each technique costs and needs, as measured on PushBall (v5_cost_table.csv): wall-clock per run (log scale)
and a requirement matrix (filled: needed; half: needed only for a comparison or validation; empty: not needed)."""
from _common import *
print('fig_costs')
R = rows(f'{AUD}/v5_cost_table.csv')
CORNER = {'Probes': 'R', 'Transfer': 'R', 'Surprise': 'R', 'Representation corner': 'R', 'Belief diff': 'B', 'Logged-push': 'B', 'Metamorphic': 'B',
          'Exploitation': 'B', 'WM-relative': 'B', 'Behaviour corner': 'B', 'Cross-seed': 'B', 'Controllability': 'I', 'Gramian': 'I',
          'Interventional': 'I', 'Joint edits': 'I', 'DAS': 'I', 'Decision': 'I', 'Encoding': '-', 'Training': '-'}
CC = {'R': ENC, 'I': IMG, 'B': TRUE, '-': GREY}   # corner colours as in the triangulation figure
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
order = np.argsort(mean)[::-1]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.6), sharey=True, gridspec_kw=dict(width_ratios=[2.3, 1], wspace=0.04))
ax = axes[0]; y = np.arange(len(R))
for yy, i in zip(y, order):
    c = CC[corner(R[i]['technique'])]
    ax.barh(yy, mean[i], 0.68, color=c, alpha=0.85 if corner(R[i]['technique']) != '-' else 0.45)
    if not np.isnan(mx[i]) and mx[i] > mean[i] * 1.05: ax.plot([mean[i], mx[i]], [yy, yy], '-', color='0.25', lw=0.7); ax.plot(mx[i], yy, '|', color='0.25', ms=4)
    lab = '<0.1 s' if float(R[i]['wallclock_s_mean_per_run']) < 0.1 else f'{mean[i]:.0f} s' if mean[i] >= 10 else f'{mean[i]:.1f} s'
    ax.text(0.042, yy, lab, va='center', ha='left', fontsize=7, color='w' if mean[i] > 0.4 else 'k')
ax.set_xscale('log'); ax.set_xlim(0.04, 600); ax.set_yticks(y); ax.set_yticklabels([names[i] for i in order], fontsize=7); ax.invert_yaxis()
ax.set_xlabel('wall-clock per run (s, two CPU threads)'); ax.set_title('(a) cost on PushBall', loc='left')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=CC[k], label=l) for k, l in [('R', 'representation'), ('I', 'intervention'), ('B', 'behaviour'), ('-', 'shared / reference')]],
          fontsize=7, loc='lower right', title='corner', title_fontsize=7)
ax = axes[1]
for yy, i in zip(y, order):
    for j in range(4):
        v = req[i, j]
        if np.isnan(v): ax.text(j, yy, '–', ha='center', va='center', fontsize=7); continue
        ax.scatter(j, yy, s=26, facecolors='w', edgecolors='0.2', linewidths=0.6, zorder=2)
        if v == 1: ax.scatter(j, yy, s=26, color='0.2', zorder=3)
        elif v == 0.5: ax.scatter(j, yy, s=26, color='0.2', marker=matplotlib.markers.MarkerStyle('o', fillstyle='left'), zorder=3, linewidths=0)
ax.set_xticks(range(4)); ax.set_xticklabels(['simulator', 'labels', 'real exec.', 'retraining'], rotation=35, ha='right', fontsize=7)
ax.set_xlim(-0.6, 3.6); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
ax.set_title('(b) needs', loc='left')
for yy in y[::2]: axes[1].axhspan(yy - 0.5, yy + 0.5, color='0.96', zorder=0)
save(fig, 'fig_costs.pdf')
