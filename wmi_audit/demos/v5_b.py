"""v5 B2 (logged-push confound), B4 (calibration residuals), B5 (Omega averaged over candidates, plus the
exchangeable-error null for winner's curse vs error-seeking) and C6 (worked number for the WM-relative guarantee),
on the saved v4 PushBall models. Writes out/v5_b.json."""
import numpy as np, torch
import ctx as X
from wmi_audit import probes as PR, belief_diff as BD, stake as SK, stats as ST, pushball as PB

D = X.data(); tr, te = X.train_sub(), D['test']; S = te['states']; N = len(S)
R = {s: {} for s in X.SEEDS}
BOOT_V4 = 500      # B_BOOT in experiments/code/revision1.py, consumed by case_a.py between draws


def r2(t, r, w=None): return float(ST.weighted_r2(t, r, w)[0])


for seed in X.SEEDS:
    rng = np.random.default_rng(8000 + seed)
    m = X.model(seed)
    Htr, Hte = X.encode(m, tr), X.encode(m, te)

    # =============== B4 calibration of the encoded-state velocity probe on 1-step imagined states ===============
    with X.timer('B4_calibration', episodes=X.NTR + N):
        p4 = X.LegacyRidge().fit(X.flat(Htr), X.flat(tr['states']))           # the v4 probe used in the paper/tools/calib.py
        pg = PR.RidgeProbe().fit(Htr, tr['states'], X.tmask(tr))                # package probe (episode-split penalty)
        with torch.no_grad():
            prior = lambda H, d: m.F(PB.to_t(H[:, :-1].reshape(-1, 64)), PB.to_t(d['actions'][:, :-1].reshape(-1, 2))).numpy().reshape(len(H), -1, 64)
            Pte, Ptr = prior(Hte, te), prior(Htr, tr)                           # Pte[:, t] = F(h_t, a_t): imagined state for t+1
        b4 = {}
        for pname, pr in [('v4_probe', p4), ('package_probe', pg)]:
            U = lambda H: H @ pr.W[:, 2] + pr.b[2]
            out = {}
            for scope, (tsel) in [('t0=24', [X.T0]), ('all_t>=8', list(range(8, 63)))]:
                im_te = U(Pte[:, tsel]); im_tr = U(Ptr[:, tsel])                # (N, len)
                tru_te = S[:, [t + 1 for t in tsel], 2]; tru_tr = tr['states'][:, [t + 1 for t in tsel], 2]
                enc_same = U(Hte[:, [t + 1 for t in tsel]]); enc_t0 = U(Hte[:, tsel])
                # cross-fitted recalibrations: fitted on training-episode imagined states, applied to test
                off_tr = (im_tr - tru_tr).mean(); sl, ic = np.polyfit(im_tr.ravel(), tru_tr.ravel(), 1)
                # refit probe on imagined states of training episodes (episode-grouped penalty)
                rf = PR.RidgeProbe().fit(Ptr[:, tsel], tr['states'][:, [t + 1 for t in tsel], 2:3], np.ones((X.NTR, len(tsel))))
                im_rf = (Pte[:, tsel] @ rf.W + rf.b)[..., 0]

                def stats_(w):
                    ww = np.repeat(w[:, None], len(tsel), 1).ravel(); t_, r_ = tru_te.ravel(), im_te.ravel()
                    wc = lambda a, b: np.cov(a, b, aweights=ww)[0, 1] / np.sqrt(np.cov(a, aweights=ww) * np.cov(b, aweights=ww))
                    off_in = np.average(r_ - t_, weights=ww)
                    sl_in, ic_in = np.polyfit(r_, t_, 1, w=np.sqrt(ww))
                    return np.array([wc(t_, enc_same.ravel()), wc(t_, r_), r2(t_, r_, ww), r2(t_, r_ - off_in, ww), wc(t_, r_) ** 2,
                                     r2(t_, r_ - off_tr, ww), r2(t_, sl * r_ + ic, ww), r2(t_, im_rf.ravel(), ww),
                                     r2(t_, enc_same.ravel(), ww), np.average((r_ - t_) ** 2, weights=ww), off_in ** 2])
                names = ['corr_encoded_same_time', 'corr_imagined', 'r2_transfer', 'r2_offset_corrected_insample', 'r2_affine_insample(=corr^2)',
                         'r2_offset_corrected_crossfit', 'r2_affine_crossfit', 'r2_refit', 'r2_encoded_same_time', 'mse_transfer', 'offset_sq']
                v = stats_(np.ones(N)); lo, hi = ST.episode_bootstrap(stats_, N, rng, B=300)
                out[scope] = {n: dict(value=float(v[i]), ci95=[float(lo[i]), float(hi[i])]) for i, n in enumerate(names)}
                out[scope]['corr_encoded_at_t0(expert)'] = float(np.corrcoef(S[:, tsel, 2].ravel(), enc_t0.ravel())[0, 1])
                out[scope]['offset_share_of_mse'] = float(v[10] / v[9]); out[scope]['n_rows'] = int(im_te.size)
            b4[pname] = out
    R[seed]['B4'] = b4; print(seed, 'B4', {k: round(v['value'], 3) for k, v in b4['v4_probe']['t0=24'].items() if isinstance(v, dict)}, flush=True)

    # =============== B2 logged-push confound ===============
    with X.timer('B2_logged_push', episodes=N, transitions=N * (40 + 16 + 8) * 2):
        b2 = {}; mu_t = S[:, 0, 4]; t0 = 16
        start = np.where(te['mask'][:, t0:t0 + 1] > .5, S[:, t0, :2], te['obs'][:, t0])
        acts = te['actions'][:, t0:t0 + 41]
        for L in [40, 16, 8]:
            for an, A_ in [('null', np.zeros_like(acts[:, :L + 1])), ('logged', acts[:, :L + 1])]:
                pos = np.concatenate([start[:, None], X.dec(m, X.imag(m, Hte[:, t0], A_[:, :L]))], 1)
                rows = {}
                fits = [('gain1', dict())] + ([('gain0.86', dict(gain=0.86)), ('gain_fitted', dict(fit_gain=True))] if an == 'logged' else [])
                for fn, kw in fits:
                    mu_hat, g = BD.fit_friction(pos, A_, X.DT, **kw)
                    ok = np.isfinite(mu_hat)
                    rows[fn] = dict(**BD.summarize(mu_hat, mu_t), mean_ci95=ST.bootstrap_mean(mu_hat[ok], rng)[1:],
                                    gain_median=float(np.nanmedian(g[ok])), gain_mean=float(np.nanmean(g[ok])))
                b2[f'L{L}/{an}'] = rows
        # world check: the same estimator on simulator trajectories whose push response is scaled by 0.86
        for L in [40, 16]:
            for gname, gain in [('world_gain1.00', 1.0), ('world_gain0.86', 0.86)]:
                tru, _ = PB.rollout_np(S[:, t0], gain * acts[:, :L])
                pos = np.concatenate([S[:, t0:t0 + 1, :2], tru[..., :2]], 1)
                mu_hat, _ = BD.fit_friction(pos, acts[:, :L + 1], X.DT)
                ok = np.isfinite(mu_hat)
                b2[f'L{L}/{gname}_fit_gain1'] = dict(**BD.summarize(mu_hat, mu_t), bias_mean=float(np.mean(mu_hat[ok] - mu_t[ok])))
    R[seed]['B2'] = b2
    print(seed, 'B2', {k: round(v['gain1']['mean'] if 'gain1' in v else v['mean'], 3) for k, v in b2.items()}, flush=True)

    # =============== B5 planner: Omega (single vs candidate-mean), exchangeable-error null; C6 guarantee ===============
    rng5 = np.random.default_rng(4000 + seed)               # replays case_a.py's random stream exactly
    _ = np.stack([PB.gen_actions(rng5, N, 8) for _ in range(8)], 1)          # A2 draws
    for _g in range(3):                                                        # A2's three boot_ci calls (B = 500, 600 episodes)
        for _b in range(BOOT_V4): rng5.integers(0, N, N)
    NE, NC, HP = 200, 256, 10
    ep_idx = rng5.choice(N, NE, replace=False); goals = rng5.uniform(0.1, 0.9, (NE, 2))
    h0, s0 = Hte[ep_idx, X.T0], S[ep_idx, X.T0]
    b5, c6 = {}, {}
    for sigma in [1.0, 3.0]:
        cand = np.stack([PB.gen_actions(rng5, NC, HP) * sigma for _ in range(NE)])
        with X.timer('B5_exploitation_audit', episodes=NE, candidates=NC, horizon=HP, sigma=sigma):
            ar = cand.reshape(NE * NC, HP, 2)
            Pm = X.dec(m, X.imag(m, np.repeat(h0, NC, 0), ar)).reshape(NE, NC, HP, 2)
            Tr, cl = PB.rollout_np(np.repeat(s0, NC, 0), ar); Tr = Tr[..., :2].reshape(NE, NC, HP, 2)
            ret_m = -np.linalg.norm(Pm[:, :, -1] - goals[:, None], axis=-1); ret_w = -np.linalg.norm(Tr[:, :, -1] - goals[:, None], axis=-1)
            err = np.linalg.norm(Pm - Tr, axis=-1).mean(-1)
            a = SK.planner_audit(ret_m, ret_w, err, rand_idx=np.zeros(NE, int))
            summ = SK.summarize(a, rng)
            nul = SK.exchangeable_error_null(ret_m, ret_w, rng, n_perm=200)
            gap = ret_m - ret_w
            summ['exchangeable_null_xgap'] = SK.summarize(dict(v=nul['xgap_null']), rng)['v']
            summ['structured_excess'] = SK.summarize(dict(v=nul['excess']), rng)['v']
            summ['within_ep_corr_error_vs_real_return'] = float(np.mean([np.corrcoef(gap[i], ret_w[i])[0, 1] for i in range(NE)]))
            summ['sd_ratio_single_over_mean'] = summ['omega_single']['sd'] / summ['omega_mean']['sd']
            summ['episodes_factor_for_same_ci'] = summ['sd_ratio_single_over_mean'] ** 2
            summ['ci_width_single'] = summ['omega_single']['ci95'][1] - summ['omega_single']['ci95'][0]
            summ['ci_width_mean'] = summ['omega_mean']['ci95'][1] - summ['omega_mean']['ci95'][0]
            summ['err_chosen_minus_all'] = SK.summarize(dict(v=a['err_chosen'] - a['err_all']), rng)['v']
        b5[f'sigma={sigma}'] = summ
        for _b in range(BOOT_V4): rng5.integers(0, NE, NE)                       # case_a.py's A4 boot_ci call
        # ---------- C6: per-step miss rate on executed (chosen-plan) trajectories and on logged test trajectories ----------
        with X.timer('C6_guarantee', episodes=NE, horizon=HP):
            ch = ret_m.argmax(1); plan = cand[np.arange(NE), ch]                    # (NE, HP, 2)
            ex, _ = PB.rollout_np(s0, plan)                                          # executed states t0+1..t0+HP
            orng = np.random.default_rng(9000 + seed + int(sigma))
            st_full = np.concatenate([S[ep_idx, :X.T0 + 1], ex], 1)                   # states 0..t0+HP
            msk = ((st_full[..., 0] >= PB.OCC_BAND[0]) & (st_full[..., 0] <= PB.OCC_BAND[1])).astype(float)
            obs = (st_full[..., :2] + np.concatenate([te['obs'][ep_idx, :X.T0 + 1] - S[ep_idx, :X.T0 + 1, :2],
                                                      orng.normal(0, PB.OBS_NOISE, ex[..., :2].shape)], 1)) * (1 - msk[..., None])
            obs[:, :X.T0 + 1] = te['obs'][ep_idx, :X.T0 + 1]; msk[:, :X.T0 + 1] = te['mask'][ep_idx, :X.T0 + 1]
            act_full = np.concatenate([te['actions'][ep_idx, :X.T0], plan, np.zeros((NE, 1, 2))], 1)
            with torch.no_grad():
                Hx = m.filter(PB.to_t(obs), PB.to_t(msk), PB.to_t(act_full)).numpy()
            def miss(H_, A_, St_):
                pr_ = X.dec(m, X.imag(m, H_[:, X.T0:X.T0 + HP].reshape(-1, 64), A_[:, X.T0:X.T0 + HP].reshape(-1, 1, 2))[:, 0]).reshape(len(H_), HP, 2)
                return np.linalg.norm(pr_ - St_[:, X.T0 + 1:X.T0 + 1 + HP, :2], axis=-1) > X.TAU      # (n, HP)
            Mx = miss(Hx, act_full, st_full)
            Ml = miss(Hte, te['actions'], S)                                         # logged held-out test trajectories, all 600
            def guar(M):
                f = lambda w: np.r_[(w[:, None] * M).sum(0) / w.sum(), (w * M.sum(1)).sum() / w.sum(), (w * M.any(1)).sum() / w.sum()]
                v = f(np.ones(len(M))); lo, hi = ST.episode_bootstrap(f, len(M), rng, B=1000)
                return dict(per_step_miss=v[:HP], per_step_ci95=[lo[:HP], hi[:HP]], union_bound=float(v[HP]), union_bound_ci95=[float(lo[HP]), float(hi[HP])],
                            empirical_any_miss=float(v[HP + 1]), empirical_any_miss_ci95=[float(lo[HP + 1]), float(hi[HP + 1])],
                            mean_per_step=float(v[:HP].mean()), n=int(len(M)))
            c6[f'sigma={sigma}/executed_chosen_plan'] = guar(Mx)
            c6[f'sigma={sigma}/executed_occluded_step_frac'] = float(msk[:, X.T0 + 1:].mean())
        if sigma == 1.0:
            c6['logged_test_all600'] = guar(Ml); c6['logged_test_same200'] = guar(Ml[ep_idx])
    R[seed]['B5'] = b5; R[seed]['C6'] = c6
    print(seed, 'B5', {s: (round(v['omega_single']['mean'], 4), round(v['omega_mean']['mean'], 4), round(v['sd_ratio_single_over_mean'], 2),
                           round(v['structured_excess']['mean'], 4)) for s, v in b5.items()},
          'C6', {k: round(v['union_bound'], 3) for k, v in c6.items() if isinstance(v, dict)}, flush=True)


def agg(get):
    vals = np.array([get(R[s]) for s in X.SEEDS], float); m_, lo, hi = ST.seed_ci(vals)
    return dict(mean=m_, seed_ci95=[lo, hi], per_seed=vals)


summ = {}
for pn in ['v4_probe', 'package_probe']:
    for sc in ['t0=24', 'all_t>=8']:
        for q in ['corr_encoded_same_time', 'corr_imagined', 'r2_transfer', 'r2_offset_corrected_insample', 'r2_affine_insample(=corr^2)',
                  'r2_offset_corrected_crossfit', 'r2_affine_crossfit', 'r2_refit', 'r2_encoded_same_time']:
            summ[f'B4/{pn}/{sc}/{q}'] = agg(lambda r: r['B4'][pn][sc][q]['value'])
        summ[f'B4/{pn}/{sc}/corr_encoded_at_t0(expert)'] = agg(lambda r: r['B4'][pn][sc]['corr_encoded_at_t0(expert)'])
for k in R[0]['B2']:
    for fn in (R[0]['B2'][k] if 'gain1' in R[0]['B2'][k] else [None]):
        g = (lambda r, k=k, fn=fn: r['B2'][k][fn]) if fn else (lambda r, k=k: r['B2'][k])
        for q in ['mean', 'median', 'corr'] + (['gain_median'] if fn else ['bias_mean']):
            summ[f'B2/{k}/{fn}/{q}' if fn else f'B2/{k}/{q}'] = agg(lambda r, g=g, q=q: g(r)[q])
for s in ['sigma=1.0', 'sigma=3.0']:
    for q in ['xgap', 'omega_single', 'omega_mean', 'regret', 'err_percentile', 'err_chosen', 'err_all', 'exchangeable_null_xgap', 'structured_excess', 'err_chosen_minus_all']:
        summ[f'B5/{s}/{q}'] = agg(lambda r, q=q: r['B5'][s][q]['mean'])
    for q in ['sd_ratio_single_over_mean', 'episodes_factor_for_same_ci', 'ci_width_single', 'ci_width_mean', 'within_ep_corr_error_vs_real_return']:
        summ[f'B5/{s}/{q}'] = agg(lambda r, q=q: r['B5'][s][q])
for k in R[0]['C6']:
    if isinstance(R[0]['C6'][k], dict):
        for q in ['union_bound', 'empirical_any_miss', 'mean_per_step']:
            summ[f'C6/{k}/{q}'] = agg(lambda r, k=k, q=q: r['C6'][k][q])
        summ[f'C6/{k}/per_step_miss'] = agg(lambda r, k=k: r['C6'][k]['per_step_miss'])
X.save_json(dict(per_seed=R, summary=summ), 'v5_b.json')
for k, v in summ.items():
    print(k, np.round(v['mean'], 4), np.round(v['seed_ci95'], 4).tolist())
