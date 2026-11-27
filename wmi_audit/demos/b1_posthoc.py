"""v5 B1 POST-HOC diagnostics (run after seeing b1.json; not part of the pre-declared corner rules).
Why the pre-declared intervention corner failed on the mu_input model, and what a better-calibrated test shows:
  (1) decision relevance with the v4 (Euclidean) edit and Euclidean per-sample-norm random control;
  (2) the directional statistic corr(da0 edit, da0 true planner) with its episode-bootstrap CI;
  (3) the friction joint-edit effect on decoded positions (slope vs the matched world edit) at k = 4, 8, 16, on
      informative pairs, with a random-direction control.
Writes out/b1_posthoc.json."""
import numpy as np, torch
import ctx as X
from wmi_audit import probes as PR, edits as ED, stats as ST, pushball as PB

D = X.data(); TR = D['train']; te = D['test']; S = te['states']; N = len(S)
R = {}
for v in [None, 'mu_input', 'vel_obs']:
    vn = v or 'original'; R[vn] = {}
    tr = {k: x[:X.NTR] for k, x in TR.items()}
    o_tr = TR['obs'][:X.NTR] if v is None else PB.planted_obs(TR, v, 'train')[:X.NTR]
    o_te = te['obs'] if v is None else PB.planted_obs(te, v, 'test')
    for seed in X.SEEDS:
        rng = np.random.default_rng(13000 + seed); r = {}
        m = X.model(seed, 'trained', v)
        with torch.no_grad():
            Htr = m.filter(PB.to_t(o_tr), PB.to_t(tr['mask']), PB.to_t(tr['actions'])).numpy()
            Hte = m.filter(PB.to_t(o_te), PB.to_t(te['mask']), PB.to_t(te['actions'])).numpy()
        p5 = PR.RidgeProbe().fit(Htr, tr['states'], X.tmask(tr)); Sigma = np.cov(X.flat(Htr).T)
        # ---- (1)+(2) decision relevance, both metrics ----
        rng5 = np.random.default_rng(4000 + seed); _ = [PB.gen_actions(rng5, N, 8) for _ in range(8)]; _ = [rng5.integers(0, N, N) for _ in range(3 * 500)]   # A2 + its boot_ci draws (case_a.py)
        NE, NC, HP = 200, 256, 10
        ep_idx = rng5.choice(N, NE, replace=False); goals = rng5.uniform(0.1, 0.9, (NE, 2))
        cand = np.stack([PB.gen_actions(rng5, NC, HP) for _ in range(NE)]); ar = cand.reshape(NE * NC, HP, 2)
        def plan(hz):
            Pm = X.dec(m, X.imag(m, np.repeat(hz, NC, 0), ar)).reshape(NE, NC, HP, 2)
            return (-np.linalg.norm(Pm[:, :, -1] - goals[:, None], axis=-1)).argmax(1)
        def plan_true(sz):
            Tr, _ = PB.rollout_np(np.repeat(sz, NC, 0), ar)
            return (-np.linalg.norm(Tr[..., :2].reshape(NE, NC, HP, 2)[:, :, -1] - goals[:, None], axis=-1)).argmax(1)
        ii = np.arange(NE); h0, s0 = Hte[ep_idx, X.T0], S[ep_idx, X.T0]
        ch0, best0 = plan(h0), plan_true(s0); sE = s0.copy(); sE[:, 4] += 0.4; best_e = plan_true(sE)
        d_t = cand[ii, best_e, 0] - cand[ii, best0, 0]
        for metric, Sg in [('euclidean', None), ('mahalanobis', Sigma)]:
            dz = ED.joint_edit_direction(p5.W, np.array([0, 0, 0, 0, 0.4]), Sg)
            rc = ED.random_control(np.repeat(dz, NE, 0), rng, Sg)
            ch_e, ch_r = plan(h0 + dz), plan(h0 + rc)
            d_e = cand[ii, ch_e, 0] - cand[ii, ch0, 0]; d_r = cand[ii, ch_r, 0] - cand[ii, ch0, 0]
            def f(w):
                ww = np.repeat(w, 2)
                c_ = lambda a, b: np.cov(a.ravel(), b.ravel(), aweights=ww)[0, 1] / np.sqrt(np.cov(a.ravel(), aweights=ww) * np.cov(b.ravel(), aweights=ww) + 1e-30)
                return np.array([np.average(ch_e != ch0, weights=w), np.average(ch_r != ch0, weights=w),
                                 np.average((ch_e != ch0).astype(float) - (ch_r != ch0), weights=w), c_(d_e, d_t), c_(d_r, d_t), c_(d_e, d_t) - c_(d_r, d_t)])
            vv = f(np.ones(NE)); lo, hi = ST.episode_bootstrap(f, NE, rng, 500)
            r[f'decision/{metric}'] = {n: dict(value=float(vv[i]), ci95=[float(lo[i]), float(hi[i])]) for i, n in enumerate(
                ['changed_edit', 'changed_random', 'changed_edit_minus_random', 'corr_edit_true', 'corr_random_true', 'corr_edit_minus_random'])}
            r[f'decision/{metric}']['edit_norm_euclid'] = float(np.linalg.norm(dz)); r[f'decision/{metric}']['random_norm_euclid_mean'] = float(np.linalg.norm(rc, axis=1).mean())
        # ---- (3) friction edit effect on decoded positions (all 600 test episodes, t0 = 24, 16 steps) ----
        acts = te['actions'][:, X.T0:X.T0 + X.KT]; h = Hte[:, X.T0]; s = S[:, X.T0]
        dl = np.where(s[:, 4] < 1.25, 0.4, -0.4)                   # v4 convention: stay inside [0.5, 2]
        base = X.dec(m, X.imag(m, h, acts)); wb, _ = PB.rollout_np(s, acts); se = s.copy(); se[:, 4] += dl; we, _ = PB.rollout_np(se, acts)
        dpw = we[..., :2] - wb[..., :2]
        for metric, Sg in [('euclidean', None), ('mahalanobis', Sigma)]:
            dz = dl[:, None] * ED.joint_edit_direction(p5.W, np.array([0, 0, 0, 0, 1.0]), Sg)
            rc = ED.random_control(dz, rng, Sg)
            dpe = X.dec(m, X.imag(m, h + dz, acts)) - base; dpr = X.dec(m, X.imag(m, h + rc, acts)) - base
            out = {}
            for k in [4, 8, 16]:
                inf = np.linalg.norm(dpw[:, k - 1], axis=-1) > X.TAU
                g = lambda w, dp: (w[inf, None] * dp[inf, k - 1] * dpw[inf, k - 1]).sum() / (w[inf, None] * dpw[inf, k - 1] ** 2).sum()
                fe = lambda w: np.array([g(w, dpe), g(w, dpr)])
                vv = fe(np.ones(N)); lo, hi = ST.episode_bootstrap(fe, N, rng, 500)
                out[f'k={k}'] = dict(informative_frac=float(inf.mean()), slope_edit=float(vv[0]), slope_edit_ci95=[float(lo[0]), float(hi[0])],
                                     slope_random=float(vv[1]), slope_random_ci95=[float(lo[1]), float(hi[1])])
            r[f'edit_slope/{metric}'] = out
        R[vn][seed] = r
        print(vn, seed, {k: {q: round(x['value'], 3) for q, x in d.items() if isinstance(x, dict)} for k, d in r.items() if k.startswith('decision')},
              {k: {kk: (round(x['slope_edit'], 3), [round(c, 3) for c in x['slope_edit_ci95']], round(x['slope_random'], 3)) for kk, x in d.items()} for k, d in r.items() if k.startswith('edit')}, flush=True)
X.save_json(R, 'b1_posthoc.json')
