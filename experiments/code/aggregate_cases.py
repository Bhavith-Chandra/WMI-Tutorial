"""Aggregate Case A / Case B into results.json['case_studies'], case*_*.csv and fig_case*_*.pdf."""
import pickle, json, csv, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = 'experiments/out'
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'axes.linewidth': 0.6, 'lines.linewidth': 1.2, 'legend.frameon': False})
VARS = ['x', 'y', 'u', 'w', 'mu']; T975 = 4.303


def load(prefix):
    seeds = sorted(int(f.split('seed')[-1].split('.')[0]) for f in glob.glob(f'{OUT}/{prefix}_seed*.pkl'))
    return seeds, [pickle.load(open(f'{OUT}/{prefix}_seed{s}.pkl', 'rb')) for s in seeds]


def get(r, p):
    for k in p: r = r[k]
    return r


def S(Rs, p):
    a = np.array([get(r, p) for r in Rs], float); m = a.mean(0); s = a.std(0, ddof=1) if len(a) > 1 else np.zeros_like(m)
    h = T975 * s / np.sqrt(len(a)); rd = lambda x: np.round(x, 4).tolist()
    return {'mean': rd(m), 'sd': rd(s), 'seed_ci95': [rd(m - h), rd(m + h)]}


def walk(Rs, node, path=()):
    """Recursively aggregate numeric leaves (lists/floats) across seeds; skip private keys."""
    if isinstance(node, dict):
        return {k: walk(Rs, v, path + (k,)) for k, v in node.items() if not str(k).startswith('_')}
    if isinstance(node, (int, float, list)) and not isinstance(node, bool):
        try: return S(Rs, path)
        except Exception: return [get(r, path) for r in Rs]
    return [get(r, path) for r in Rs]


cs = {}
sa, RA = load('caseA')
# v5: the old pickles call Omega 'exploitability_gap'; rename it on load (value unchanged; see README changelog v5)
for _r in RA:
    for _sg in _r['A4'].values():
        for _d in (_sg, _sg.get('ci95', {})):
            if 'exploitability_gap' in _d: _d['selection_induced_optimism'] = _d.pop('exploitability_gap')
cs['caseA_rssm'] = {'seeds': sa, **{k: walk(RA, RA[0][k], (k,)) for k in ['A1', 'A2', 'A3', 'A4', 'A5']}}
sb, RB = load('caseB')
if RB:
    cs['caseB_transformer'] = {'seeds': sb, **{k: walk(RB, RB[0][k], (k,)) for k in ['one_step_rmse', 'B1_layer_probes', 'B2_attention', 'B3_heads', 'B4_action_cf']}}
cs['interval_note'] = 'seed_ci95 = mean +/- 4.303 sd/sqrt(3) across seeds; per-seed episode bootstrap CIs are stored inside the per-seed pickles (caseA_seedS.pkl) and summarised where listed.'
import os
if os.path.exists(f'{OUT}/caseB_patch.pkl') and 'caseB_transformer' in cs:
    P = pickle.load(open(f'{OUT}/caseB_patch.pkl', 'rb')); Ps = [P[s] for s in sorted(P)]
    keys = [k for k in Ps[0] if isinstance(Ps[0][k], float)]
    cs['caseB_transformer']['B3_matched_patching'] = dict(per_seed={int(s): P[s] for s in sorted(P)}, **{k: S(Ps, [k]) for k in keys},
        design='base = occluded episode; source = same episode with last visible obs before first occlusion run (t>=8) shifted +0.05 in y; fraction of the source-base prediction difference at the run\'s occluded queries moved by each patch')
prev = json.load(open(f'{OUT}/results.json')).get('case_studies', {}).get('caseB_transformer', {}).get('B2_B3_per_seed_head_summary')
if prev and 'caseB_transformer' in cs: cs['caseB_transformer']['B2_B3_per_seed_head_summary'] = prev
res = json.load(open(f'{OUT}/results.json')); res['case_studies'] = cs
json.dump(res, open(f'{OUT}/results.json', 'w'), indent=1)

# ---------------- CSVs ----------------
with open(f'{OUT}/caseA_action_cf.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['model', 'group', 'k', 'n', 'corr', 'sensitivity_ratio', 'action_ignoring', 'r2'])
    for g in RA[0]['A2']:
        for k in range(8):
            w.writerow(['rssm', g, k + 1, RA[0]['A2'][g]['n'], *[np.mean([r['A2'][g][q][k] for r in RA]) for q in ['corr_by_k', 'sensitivity_ratio_by_k', 'action_ignoring_score_by_k', 'r2_by_k']]])
    for g in (RB[0]['B4_action_cf'] if RB else []):
        for k in range(8):
            w.writerow(['transformer', g, k + 1, RB[0]['B4_action_cf'][g]['n'], *[np.mean([r['B4_action_cf'][g][q][k] for r in RB]) for q in ['corr_by_k', 'sensitivity_ratio_by_k', 'action_ignoring_score_by_k', 'r2_by_k']]])
with open(f'{OUT}/caseA_planner.csv', 'w', newline='') as f:
    keys = [k for k in RA[0]['A4']['sigma=1.0'] if k != 'ci95' and not isinstance(RA[0]['A4']['sigma=1.0'][k], list)]
    w = csv.writer(f); w.writerow(['action_scale', 'quantity', 'mean', 'sd', 'seed_ci95', 'seed0_boot_ci95'])
    for sg in RA[0]['A4']:
        for k in keys:
            v = S(RA, ['A4', sg, k]); w.writerow([sg, k, v['mean'], v['sd'], v['seed_ci95'], RA[0]['A4'][sg]['ci95'].get(k, '')])
with open(f'{OUT}/caseA_decision_relevance.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['edit', 'quantity', 'mean', 'sd', 'seed_ci95'])
    for e in RA[0]['A5']:
        for k in RA[0]['A5'][e]:
            v = S(RA, ['A5', e, k]); w.writerow([e, k, v['mean'], v['sd'], v['seed_ci95']])
with open(f'{OUT}/caseA_jacobians.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['quantity', 'mean_over_seeds', 'sd'])
    for k in ['dpos_da_mean', 'dpos_da_true', 'dpos_da_rel_err', 'dpos_da_diag_ratio', 'dpos_da_offdiag_over_diag', 'dpos_dvars_mean', 'dpos_dvars_true_mean', 'dpos_dvars_corr_mu_entry']:
        v = S(RA, ['A3', k]); w.writerow([k, v['mean'], v['sd']])
if RB:
    with open(f'{OUT}/caseB_summary.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['quantity', 'mean', 'sd', 'seed_ci95'])
        for m_ in ['transformer', 'rssm', 'persistence', 'untrained_transformer']:
            for q in ['all', 'visible_query', 'occluded_query']:
                v = S(RB, ['one_step_rmse', m_, q]); w.writerow([f'one_step_rmse/{m_}/{q}', v['mean'], v['sd'], v['seed_ci95']])
        for k in RB[0]['B1_layer_probes']:
            v = S(RB, ['B1_layer_probes', k]); w.writerow([f'B1/{k}', v['mean'], v['sd'], v['seed_ci95']])
        for kind in ['trained', 'untrained']:
            for hd, d in RB[0]['B2_attention'][kind].items():
                if isinstance(d, dict):
                    for q in d: v = S(RB, ['B2_attention', kind, hd, q]); w.writerow([f'B2/{kind}/{hd}/{q}', v['mean'], v['sd'], v['seed_ci95']])
                else: v = S(RB, ['B2_attention', kind, hd]); w.writerow([f'B2/{kind}/{hd}', v['mean'], v['sd'], v['seed_ci95']])
        for k, d in RB[0]['B3_heads']['ablation'].items():
            for q in d: v = S(RB, ['B3_heads', 'ablation', k, q]); w.writerow([f'B3/ablation/{k}/{q}', v['mean'], v['sd'], v['seed_ci95']])
        for k in RB[0]['B3_heads']['patching']:
            v = S(RB, ['B3_heads', 'patching', k]); w.writerow([f'B3/patching/{k}', v['mean'], v['sd'], v['seed_ci95']])

# ---------------- Figures ----------------
# A1: side-by-side rollouts (seed 0), 3 representative episodes: chosen as the episodes at the 25/50/75th percentile of base rollout error, collision-free if possible
tr = RA[0]['A1']['pos_x+0.1']['_traj']
err = np.linalg.norm(tr['pred'] - tr['true'], axis=-1).mean(1); nocol = ~tr['cols'].any(1)
cand = np.where(nocol)[0]; order = cand[np.argsort(err[cand])]
eps = [order[int(q * (len(order) - 1))] for q in (0.25, 0.5, 0.75)]
fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.6))
for row, (name, lab) in enumerate([('pos_x+0.1', r'joint position edit $x\pm0.1$'), ('vel_u+0.3', r'joint velocity edit $u\!+\!0.3$')]):
    t = RA[0]['A1'][name]['_traj']
    for c, e in enumerate(eps):
        ax = axes[row, c]
        ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, lw=0.6, color='0.3')); ax.axvspan(0.45, 0.55, color='0.9', lw=0, zorder=0)
        oh, mh = t['obs_hist'][e], t['mask_hist'][e]; vis = mh < .5
        ax.plot(oh[vis, 0], oh[vis, 1], '.', color='0.7', ms=2, label='observed history')
        s0 = t['s0'][e, :2]
        for arr, col, ls, mk, l in [(t['true'][e], '0.0', '-', None, 'true (factual)'), (t['pred'][e], '0.0', '--', None, 'model (factual)'),
                                    (t['true_edit'][e], '0.45', '-', None, 'simulator counterfactual'), (t['pred_edit'][e], '0.45', '--', None, 'model after edit')]:
            ax.plot(np.r_[s0[0], arr[:, 0]] if 'edit' not in l and 'counter' not in l else arr[:, 0], np.r_[s0[1], arr[:, 1]] if 'edit' not in l and 'counter' not in l else arr[:, 1], color=col, ls=ls, lw=1.0, label=l)
        ax.plot(*s0, 'o', color='0.0', ms=3)
        if row == 0:
            sg = '-' if t['s0'][e, 0] + 0.1 > 1.0 else '+'
            ax.text(0.97, 0.03, f'edit: $x{sg}0.1$', transform=ax.transAxes, ha='right', va='bottom', fontsize=7)
        else:
            ax.text(0.97, 0.03, 'edit: $u+0.3$', transform=ax.transAxes, ha='right', va='bottom', fontsize=7)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect('equal'); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        if row == 1: ax.set_xlabel('$x$ (table units)')
        if c == 0: ax.set_ylabel(f'$y$ (table units)\n{lab}', fontsize=8)
h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, fontsize=6.8, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f'{OUT}/fig_caseA_rollouts_edits.pdf'); plt.close(fig)

# A1 curves + A2 action CF curves
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.2))
for ax, name, lab in [(axes[0], 'pos_x+0.1', r'position edit'), (axes[1], 'vel_u+0.3', r'velocity edit')]:
    k = np.arange(1, 17)
    for q, col, ls, l in [('effect_true_by_k', '0.0', '-', r'true effect $\|\Delta p_k\|$'), ('effect_model_by_k', '0.45', '--', r'model effect $\|\Delta\hat p_k\|$'), ('effect_err_by_k', '0.65', ':', r'$\|\Delta\hat p_k-\Delta p_k\|$')]:
        m = np.mean([r['A1'][name][q] for r in RA], 0); s = np.std([r['A1'][name][q] for r in RA], 0)
        ax.plot(k, m, color=col, ls=ls, label=l); ax.fill_between(k, m - s, m + s, color=col, alpha=0.18, lw=0)
    ax.set_xlabel('rollout step $k$'); ax.text(0.03, 0.97, lab, transform=ax.transAxes, va='top', fontsize=8)
axes[0].set_ylabel('mean distance (table units)'); axes[1].legend(fontsize=6, loc='center right')
ax = axes[2]; k = np.arange(1, 9)
for model, Rs, key, col in [('RSSM', RA, 'A2', '0.0'), ('transformer', RB, 'B4_action_cf', '0.5')]:
    if not Rs: continue
    for g, ls in [('near_wall(<0.15)', '-'), ('open_table(>0.3)', '--')]:
        m = np.mean([r[key][g]['corr_by_k'] for r in Rs], 0); s = np.std([r[key][g]['corr_by_k'] for r in Rs], 0)
        ax.plot(k, m, color=col, ls=ls, label=f'{model}, {g.split("(")[0].replace("_", " ")}'); ax.fill_between(k, m - s, m + s, color=col, alpha=0.15, lw=0)
ax.set_xlabel('rollout step $k$'); ax.set_ylabel('corr(pred., true) action effect'); ax.legend(fontsize=5.8, loc='lower right')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_caseA_edit_effects_action_cf.pdf'); plt.close(fig)

# A4 planner
fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.2))
xs = np.arange(2); wdt = 0.35
for j, (q, lab) in enumerate([('real_return_chosen', 'MPC plan (real)'), ('real_return_random', 'random plan (real)')]):
    m = [np.mean([r['A4'][sg][q] for r in RA]) for sg in ['sigma=1.0', 'sigma=3.0']]; s = [np.std([r['A4'][sg][q] for r in RA]) for sg in ['sigma=1.0', 'sigma=3.0']]
    axes[0].bar(xs + (j - 0.5) * wdt, -np.array(m), wdt, yerr=s, color=['0.2', '0.7'][j], label=lab, error_kw=dict(lw=0.6, capsize=1.5))
m = [np.mean([r['A4'][sg]['real_return_oracle_best_candidate'] for r in RA]) for sg in ['sigma=1.0', 'sigma=3.0']]
axes[0].plot(xs, -np.array(m), 'k_', ms=14, label='best candidate (real)')
axes[0].set_xticks(xs); axes[0].set_xticklabels([r'$\sigma_a=1$', r'$\sigma_a=3$']); axes[0].set_ylabel('final distance to goal'); axes[0].legend(fontsize=6)
for j, (q, lab) in enumerate([('pred_minus_real_chosen', 'MPC plan'), ('pred_minus_real_random', 'random plan')]):
    m = [np.mean([r['A4'][sg][q] for r in RA]) for sg in ['sigma=1.0', 'sigma=3.0']]; s = [np.std([r['A4'][sg][q] for r in RA]) for sg in ['sigma=1.0', 'sigma=3.0']]
    axes[1].bar(xs + (j - 0.5) * wdt, m, wdt, yerr=s, color=['0.2', '0.7'][j], label=lab, error_kw=dict(lw=0.6, capsize=1.5))
axes[1].set_xticks(xs); axes[1].set_xticklabels([r'$\sigma_a=1$', r'$\sigma_a=3$']); axes[1].set_ylabel('predicted $-$ real return'); axes[1].legend(fontsize=6)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_caseA_planner.pdf'); plt.close(fig)

# Case B figures
if RB:
    import tfm
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.2))
    for ax, reg, lab in [(axes[0], 'visible_pair', 'visible steps'), (axes[1], 'occluded', 'occluded steps')]:
        L = np.arange(tfm.NL + 1)
        for i, (var, col) in enumerate([('x', '0.0'), ('u', '0.35'), ('w', '0.55'), ('mu', '0.75')]):
            j = VARS.index(var)
            m = np.array([[r['B1_layer_probes'][f'trained/layer{l}/{reg}'][j] for l in L] for r in RB]).mean(0)
            mu_ = np.array([[r['B1_layer_probes'][f'untrained/layer{l}/{reg}'][j] for l in L] for r in RB]).mean(0)
            ax.plot(L, m, color=col, marker='o', ms=3, label={'mu': r'$\mu$'}.get(var, f'${var}$'))
            ax.plot(L, mu_, color=col, ls=':', lw=0.8)
        ax.set_xticks(L); ax.set_xticklabels(['emb'] + [f'L{l + 1}' for l in range(tfm.NL)]); ax.set_ylim(-0.1, 1.02)
        ax.set_xlabel('residual stream'); ax.text(0.03, 0.03, lab, transform=ax.transAxes, fontsize=8)
    axes[0].set_ylabel(r'probe $R^2$ (dotted: untrained)'); axes[0].legend(fontsize=6.5, loc='center right')
    ax = axes[2]
    hd = [f'L{l}H{h}' for l in range(tfm.NL) for h in range(tfm.NH)]
    att = np.array([[r['B2_attention']['trained'][k]['occluded_query_att_to_last_visible'] for k in hd] for r in RB])
    abl = np.array([[r['B3_heads']['ablation'][k]['mean_d_err_occluded'] for k in hd] for r in RB])
    order = np.argsort(-att, 1)                                   # heads ranked by attention-to-last-visible, per seed
    att_r = np.take_along_axis(att, order, 1); abl_r = np.take_along_axis(abl, order, 1)
    x = np.arange(len(hd)) + 1
    ax.bar(x - 0.2, att_r.mean(0), 0.4, yerr=att_r.std(0), color='0.3', label='attn. to last visible', error_kw=dict(lw=0.5, capsize=1))
    ax2 = ax.twinx(); ax2.spines['top'].set_visible(False)
    ax2.bar(x + 0.2, abl_r.mean(0), 0.4, yerr=abl_r.std(0), color='0.7', label=r'$\Delta$ occluded error (mean-abl.)', error_kw=dict(lw=0.5, capsize=1))
    ub = np.mean([r['B2_attention']['trained']['uniform_baseline_occluded_queries'] for r in RB]); ax.axhline(ub, color='0.5', ls=':', lw=0.7)
    ax.set_xticks(x); ax.set_xlabel('head rank (by attention, per seed)'); ax.set_ylabel('attention weight'); ax2.set_ylabel(r'$\Delta$ error (table units)')
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=5.8, loc='center right')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_caseB_probes_heads.pdf'); plt.close(fig)
print('ok', sa, sb)
