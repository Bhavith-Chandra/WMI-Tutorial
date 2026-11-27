"""Training curves of both case-study models and one-step error against baselines."""
from _common import *
print('fig_training')
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.15), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.32))
ax = axes[0]
for pref, c, lab in [('train_log', ENC, 'recurrent (Case A)'), ('tfm_train_log', HEAD, 'transformer (Case B)')]:
    for s in range(3):
        R = rows(f'{EXP}/{pref}_{s}.csv')
        it = np.array([float(r['iter']) for r in R]); va = np.array([float(r['val_mse']) for r in R]); trn = np.array([float(r['train_mse']) for r in R])
        ax.plot(it, va, '-', color=c, lw=1.0, alpha=0.9, label=f'{lab}, validation' if s == 0 else None)
        ax.plot(it, trn, ':', color=c, lw=0.8, alpha=0.7, label=f'{lab}, training' if s == 0 else None)
ax.set_yscale('log'); ax.set_xlabel('training iteration'); ax.set_ylabel('next-observation MSE')
ax.set_title('(a) training curves, three seeds each', loc='left'); ax.legend(fontsize=7, loc='upper right', ncol=1)
ax = axes[1]
K = kv(f'{EXP}/caseB_summary.csv', key='quantity')
mods = [('rssm', 'recurrent (A)', ENC), ('transformer', 'transformer (B)', HEAD), ('persistence', 'persistence', GREY)]
regs = [('visible_query', 'visible'), ('occluded_query', 'occluded'), ('all', 'all steps')]
w = 0.26; x = np.arange(3)
for j, (m, lab, c) in enumerate(mods):
    mean = np.array([float(K[f'one_step_rmse/{m}/{r}']['mean']) for r, _ in regs])
    ci = np.array([lit(K[f'one_step_rmse/{m}/{r}']['seed_ci95']) for r, _ in regs])
    ax.bar(x + (j - 1) * w, mean, w, color=c, alpha=0.9 if m != 'persistence' else 0.5, label=lab,
           yerr=[mean - ci[:, 0], ci[:, 1] - mean], error_kw=dict(lw=0.6, capsize=1.5))
    for xi, v, top in zip(x + (j - 1) * w, mean, ci[:, 1]): ax.text(xi, top + 0.0015, f'{v:.4f}', ha='center', va='bottom', fontsize=7, rotation=90)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in regs]); ax.set_ylabel('one-step position RMSE')
ax.set_ylim(0, 0.1); ax.set_title('(b) one-step error on test episodes', loc='left'); ax.legend(fontsize=7, loc='upper left')
save(fig, 'fig_training.pdf')
