"""v6 abduction / per-episode effect audit (expert review S2, M3b).
(a) Diagnose the shuffled-friction control at K = 4, 8, 12 (theory -1 for an independent copy of the contrast):
    re-run the original single permutation, check whether the shuffled-friction rollouts touch a wall (the evaluated
    units were gated on the TRUE friction's rollouts only), average A over 200 permutations, and recompute it on the
    units whose shuffled rollouts are also wall-free.
(b) Rung-2 vs rung-3 Bayes ceilings: the grid Bayes filter over mu conditioned on the pre-action history o_{<=t0}
    (the score's ceiling, an interventional query given the history) and on the history PLUS the factual post-action
    observations o_{t0+1..t0+K} under the logged actions (the evidence of a true counterfactual, rung 3).
Writes experiments/out/v6_abduction.json"""
import sys, json
sys.path.insert(0, 'experiments/novel/counterfactual'); sys.path.insert(0, 'experiments/code')
import numpy as np
import pb
from pb import C, CC
from revision1 import kf_run

te = pb.load_data()['test']; st = te['states']; acts = te['actions']; T0 = pb.T0; DELTA = 1.0
N = len(st); S0 = st[:, T0]; mus = S0[:, 4]
grid = np.linspace(0.5, 2.0, 61)


def post_w(T_end):
    _, ll = kf_run(te['obs'][:, :T_end + 1], te['mask'][:, :T_end + 1], te['actions'][:, :T_end + 1], np.repeat(grid[:, None], N, 1))
    lw = ll[:, :, T_end]; w = np.exp(lw - lw.max(0, keepdims=True)); return w / w.sum(0, keepdims=True)


def contrast_sim(S, a0, a1):
    y0, c0 = C.rollout_np(S, a0); y1, c1 = C.rollout_np(S, a1)
    return y1[:, -1, 0] - y0[:, -1, 0], c0, c1, y0, y1


def wallfree(c0, c1, y0, y1):
    return ~(c0.any(1) | c1.any(1)) & (pb.wall_dist(y0[..., :2]) > 0.05).all(1) & (pb.wall_dist(y1[..., :2]) > 0.05).all(1)


out = {}
w2 = post_w(T0)
for K in [4, 8, 12]:
    a0 = acts[:, T0:T0 + K].copy(); a1 = a0.copy(); a1[:, 0, 0] += DELTA
    Dt_all, c0, c1, y0, y1 = contrast_sim(S0, a0, a1); ok = wallfree(c0, c1, y0, y1); Dt = Dt_all[ok]; n = int(ok.sum())
    rec = dict(n=n)
    # (a) the original permutation (same rng as run_abduction.py)
    rng = np.random.default_rng(10 + K); shuf = mus.copy(); shuf[ok] = rng.permutation(mus[ok])
    S = S0.copy(); S[:, 4] = shuf; Ds_all, d0, d1, z0, z1 = contrast_sim(S, a0, a1); okS = wallfree(d0, d1, z0, z1)[ok]
    Ds = Ds_all[ok]
    rec['original_perm'] = dict(A=CC.abduction_score(Ds, Dt)['A'], n_shuffled_rollout_touches_wall=int((~okS).sum()),
                                A_on_units_with_wallfree_shuffled_rollouts=CC.abduction_score(Ds[okS], Dt[okS])['A'],
                                share_of_squared_error_from_wall_units=float(((Ds - Dt) ** 2)[~okS].sum() / ((Ds - Dt) ** 2).sum()))
    # average over 200 permutations, and the same with the shuffle restricted to keep shuffled rollouts wall-free
    As, As_clean, nwall = [], [], []
    for b in range(200):
        r = np.random.default_rng(1000 + b); sh = mus.copy(); sh[ok] = r.permutation(mus[ok])
        S = S0.copy(); S[:, 4] = sh; Ds_all, d0, d1, z0, z1 = contrast_sim(S, a0, a1); okb = wallfree(d0, d1, z0, z1)[ok]
        As.append(CC.abduction_score(Ds_all[ok], Dt)['A']); As_clean.append(CC.abduction_score(Ds_all[ok][okb], Dt[okb])['A'])
        nwall.append(int((~okb).sum()))
    rec['perm200'] = dict(A_mean=float(np.mean(As)), A_median=float(np.median(As)), A_p2_5=float(np.percentile(As, 2.5)),
                          A_p97_5=float(np.percentile(As, 97.5)), A_wallfree_mean=float(np.mean(As_clean)),
                          A_wallfree_p2_5=float(np.percentile(As_clean, 2.5)), A_wallfree_p97_5=float(np.percentile(As_clean, 97.5)),
                          mean_units_with_wall_contact=float(np.mean(nwall)), theory=-1.0 - 2.0 / (n - 1))
    # (b) ceilings: rung 2 (history to t0) and rung 3 (history + factual outcomes to t0+K)
    Dg = np.stack([contrast_sim(np.c_[S0[:, :4], np.full(N, g)], a0, a1)[0] for g in grid])
    w3 = post_w(T0 + K)
    for tag, w in [('rung2_history_ceiling', w2), ('rung3_with_post_action_evidence_ceiling', w3)]:
        Db = (w * Dg).sum(0)[ok]; mu_b = (w * grid[:, None]).sum(0)
        r = CC.abduction_score(Db, Dt); lo, hi = pb.boot(lambda i: CC.abduction_score(Db[i], Dt[i])['A'], n, seed=K)
        rec[tag] = dict(A=r['A'], A_ci95=[float(lo), float(hi)], mu_r2=float(1 - ((mu_b - mus) ** 2).mean() / mus.var()))
    out[f'K{K}'] = rec; print(K, json.dumps(rec, default=float), flush=True)
# rung-2 vs rung-3 at an early action time, where the history is short (t0 = 4, K = 8)
T0e, K = 4, 8
S0e = st[:, T0e]; a0 = acts[:, T0e:T0e + K].copy(); a1 = a0.copy(); a1[:, 0, 0] += DELTA
Dt_all, c0, c1, y0, y1 = contrast_sim(S0e, a0, a1); ok = wallfree(c0, c1, y0, y1); Dt = Dt_all[ok]
Dg = np.stack([contrast_sim(np.c_[S0e[:, :4], np.full(N, g)], a0, a1)[0] for g in grid])
early = dict(t0=T0e, K=K, n=int(ok.sum()))
for tag, T_end in [('rung2_history_ceiling', T0e), ('rung3_with_post_action_evidence_ceiling', T0e + K)]:
    w = post_w(T_end); Db = (w * Dg).sum(0)[ok]
    lo, hi = pb.boot(lambda i: CC.abduction_score(Db[i], Dt[i])['A'], int(ok.sum()), seed=1)
    early[tag] = dict(A=CC.abduction_score(Db, Dt)['A'], A_ci95=[float(lo), float(hi)])
out['early_t0_4_K8'] = early; print(early)
json.dump(out, open('experiments/out/v6_abduction.json', 'w'), indent=1, default=float)

# (c) the shuffled control with the package's iterative gate (wmi_audit.novel.counterfactual_core.gated_shuffle):
# permute only among kept units, drop units whose shuffled rollout leaves the gate, repeat; score on the kept set.
out = json.load(open('experiments/out/v6_abduction.json'))
for K in [4, 8, 12]:
    a0 = acts[:, T0:T0 + K].copy(); a1 = a0.copy(); a1[:, 0, 0] += DELTA
    Dt_all, c0, c1, y0, y1 = contrast_sim(S0, a0, a1); ok = np.where(wallfree(c0, c1, y0, y1))[0]
    def gate(m, ok=ok, a0=a0, a1=a1):
        S = S0[ok].copy(); S[:, 4] = m; _, d0, d1, z0, z1 = contrast_sim(S, a0[ok], a1[ok]); return wallfree(d0, d1, z0, z1)
    As, ns = [], []
    for b in range(50):
        perm, keep = CC.gated_shuffle(mus[ok], gate, np.random.default_rng(5000 + b))
        S = S0[ok].copy(); S[:, 4] = perm; Ds = contrast_sim(S, a0[ok], a1[ok])[0]
        As.append(CC.abduction_score(Ds[keep], Dt_all[ok][keep])['A']); ns.append(int(keep.sum()))
    out[f'K{K}']['gated_shuffle_50'] = dict(A_mean=float(np.mean(As)), A_p2_5=float(np.percentile(As, 2.5)), A_p97_5=float(np.percentile(As, 97.5)),
                                            n_kept_mean=float(np.mean(ns)), n_units=int(len(ok)))
    print(K, out[f'K{K}']['gated_shuffle_50'], flush=True)
json.dump(out, open('experiments/out/v6_abduction.json', 'w'), indent=1, default=float)
