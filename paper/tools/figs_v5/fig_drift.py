"""Law in Case A: (a) rollout error vs horizon with the trajectory-wise and uniform Lipschitz bounds;
(b) readout growth rates of the model vs the world; (c) separation ratio after a small joint position edit."""
from _common import *
print('fig_drift')
R = rows(f'{EXP}/rev1_bound.csv')
def ser(L, q):
    a = sorted([(int(r['k']), float(r['mean']), float(r['sd'])) for r in R if r['L'] == L and r['quantity'] == q]); return np.array(a)
fig, axes = plt.subplots(1, 3, figsize=(width(1.0), 2.55), gridspec_kw=dict(width_ratios=[1.3, 0.95, 1.05]))
ax = axes[0]
e = ser('L_measured', 'e_k_nocol'); ec = ser('L_measured', 'e_k_contact')
ax.plot(e[:, 0], e[:, 1], '-', color=MODEL, lw=1.3, label='model error, wall-free'); ax.fill_between(e[:, 0], e[:, 1] - e[:, 2], e[:, 1] + e[:, 2], color=MODEL, alpha=BAND, lw=0)
ax.plot(ec[:, 0], ec[:, 1], '-', color=MODEL_LIGHT, lw=1.1, label='model error, with contact')
b = ser('L_measured', 'trajwise_bound_mean_nocol'); ax.plot(b[:, 0], b[:, 1], '--', color=WORLD, lw=1.1, label='trajectory-wise bound, $L{=}1.030$')
u = ser('L_measured', 'bound_mean_form'); ax.plot(u[:, 0], u[:, 1], ':', color=WORLD, lw=1.2, label='uniform bound, $L{=}1.030$')
u2 = ser('L_1p1', 'bound_mean_form'); ax.plot(u2[:, 0], u2[:, 1], '-.', color=TWIN, lw=1.0, label='uniform bound, $L{=}1{+}h{=}1.1$')
ax.set_yscale('log'); ax.set_xlabel('imagined step $k$'); ax.set_ylabel('readout error of imagined state'); ax.set_xlim(0, 16)
panel(ax, 'a', 'rollout error and its bound'); ax.legend(loc='upper left', handlelength=2.2)
ax.set_ylim(0.08, 120)
# (b) readout growth rates
ax = axes[1]; G = rows(f'{EXP}/rev3_readout_rates.csv')
true = np.array(lit(G[0]['true_rate_per_step']))
for j in range(4):
    ax.plot([j - 0.3, j + 0.3], [true[j]] * 2, '-', color=WORLD, lw=1.6, label='world' if j == 0 else None)
for s, g in enumerate(G):
    v = np.array(lit(g['model_rate_per_step(sorted)'])); lo = np.array(lit(g['model_boot_ci95_lo'])); hi = np.array(lit(g['model_boot_ci95_hi']))
    xx = np.arange(4) + (s - 1) * 0.15
    ax.errorbar(xx, v, yerr=[v - lo, hi - v], fmt=SEED_MK[s], ms=3, color=SEEDS[s], label=f'model, seed {s}', **EB)
ax.axhline(0, color=TWIN, lw=LW_REF)
ax.set_xticks(range(4)); ax.set_xticklabels(['1', '2', '3', '4']); ax.set_xlabel('readout direction (sorted)')
ax.set_ylabel('growth rate per step'); panel(ax, 'b', 'readout growth rates'); ax.legend(loc='lower left')
# (c) separation ratio after a joint edit of position by 0.02
ax = axes[2]; P = rows(f'{EXP}/rev2_controlled_perturbation.csv')
for ed, c, ls, lab in [('joint_xyuw', MODEL, '-', 'joint edit'), ('plain_x_probe', MODEL_LIGHT, '--', 'single-probe edit')]:
    a = np.array(sorted([(int(r['k']), float(r['ratio_mean']), float(r['ratio_seed_ci_lo']), float(r['ratio_seed_ci_hi'])) for r in P if r['edit'] == ed]))
    ax.plot(a[:, 0], a[:, 1], ls, color=c, lw=1.2, label=lab); ax.fill_between(a[:, 0], a[:, 2], a[:, 3], color=c, alpha=BAND, lw=0)
refline(ax, y=1); ax.text(15.8, 0.8, 'world = 1', color=WORLD, fontsize=7, ha='right', va='center')
ax.set_xlabel('imagined step $k$'); ax.set_ylabel('model / world separation'); ax.set_xlim(1, 16)
panel(ax, 'c', 'edit $p_x{+}0.02$, followed'); ax.legend(loc='upper left')
save(fig, 'fig_drift.pdf')
