"""Revision 1 (response to REVIEW_R1 items 3 and 5): extra analyses on the SAME trained models/seeds/data.
Usage: python revision1.py SEED   -> out/rev1_seedS.pkl
"""
import sys, os, time, pickle
import numpy as np, torch
from torch.func import jacrev, vmap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import common as C
from train import load_data
import analysis as A

OUT = A.OUT
torch.set_num_threads(int(os.environ.get('THREADS', 1)))
DT, TAU, K = C.DT, A.TAU, A.K_ROLL
B_BOOT = 500
VARS = A.VARS


# ---------------- bootstrap helpers (cluster = episode) ----------------
def boot_ci(stat_fn, ep_ids, rng, B=B_BOOT):
    """stat_fn(weights per row) -> scalar or array; resample episodes with replacement."""
    uniq, inv = np.unique(ep_ids, return_inverse=True)
    vals = []
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        vals.append(stat_fn(cnt[inv].astype(float)))
    vals = np.array(vals)
    return np.percentile(vals, 2.5, 0), np.percentile(vals, 97.5, 0)


def wr2(y, yhat, w):
    """weighted R^2 per column."""
    if y.ndim == 1: y, yhat = y[:, None], yhat[:, None]
    w = w[:, None]; mu = (w * y).sum(0) / w.sum()
    return 1 - (w * (y - yhat) ** 2).sum(0) / (w * (y - mu) ** 2).sum(0)


# ---------------- item 2: Kalman filter / mu-likelihood oracle ----------------
def kf_run(obs, mask, acts, mus, q=1e-6, q_wall=0.0, wall_band=0.08):
    """Batched KF with known dynamics for given mu values. obs (N,T,2), mus (G,N).
    Returns filtered means (G,N,T,4) and cumulative log-likelihood (G,N,T).
    Walls: reflect mean & flip covariance sign pattern when predicted mean leaves [0,1] (EKF-style approximation)."""
    G, N = mus.shape; T = obs.shape[1]
    m = np.zeros((G, N, 4)); m[..., :2] = 0.5
    P = np.zeros((G, N, 4, 4)); P[..., 0, 0] = P[..., 1, 1] = 0.1; P[..., 2, 2] = P[..., 3, 3] = C.V0_STD ** 2
    R = C.OBS_NOISE ** 2 * np.eye(2); H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
    c = 1 - mus * DT
    Am = np.zeros((G, N, 4, 4)); Am[..., 0, 0] = Am[..., 1, 1] = 1; Am[..., 0, 2] = Am[..., 1, 3] = c * DT; Am[..., 2, 2] = Am[..., 3, 3] = c
    means = np.zeros((G, N, T, 4)); ll = np.zeros((G, N, T)); cum = np.zeros((G, N))
    for t in range(T):
        if t > 0:
            a = acts[:, t - 1]                                   # (N,2)
            v = c[..., None] * m[..., 2:4] + a[None] * DT
            m = np.concatenate([m[..., :2] + v * DT, v], -1)
            P = Am @ P @ np.swapaxes(Am, -1, -2) + q * np.eye(4)
            for ax in (0, 1):
                lo, hi = m[..., ax] < 0, m[..., ax] > 1
                fl = lo | hi
                m[..., ax] = np.where(lo, -m[..., ax], np.where(hi, 2 - m[..., ax], m[..., ax]))
                m[..., 2 + ax] = np.where(fl, -m[..., 2 + ax], m[..., 2 + ax])
                s = np.ones((G, N, 4)); s[..., ax] = np.where(fl, -1, 1); s[..., 2 + ax] = s[..., ax]
                P = s[..., :, None] * P * s[..., None, :]
                # covariance inflation near walls (where the reflection makes the model non-linear)
                near = (m[..., ax] < wall_band) | (m[..., ax] > 1 - wall_band)
                P[..., 2 + ax, 2 + ax] += np.where(near, q_wall, 0.0); P[..., ax, ax] += np.where(near, q_wall * DT ** 2, 0.0)
        vis = mask[:, t] < 0.5                                   # (N,)
        y = obs[:, t]
        S = P[..., :2, :2] + R
        Sinv = np.linalg.inv(S)
        nu = y[None] - m[..., :2]
        Kg = P[..., :, :2] @ Sinv                                # (G,N,4,2)
        m_up = m + np.einsum('gnij,gnj->gni', Kg, nu)
        P_up = P - Kg @ P[..., :2, :]
        lli = -0.5 * (np.einsum('gni,gnij,gnj->gn', nu, Sinv, nu) + np.log(np.linalg.det(S)) + 2 * np.log(2 * np.pi))
        m = np.where(vis[None, :, None], m_up, m); P = np.where(vis[None, :, None, None], P_up, P)
        cum = cum + np.where(vis[None], lli, 0.0)
        means[:, :, t] = m; ll[:, :, t] = cum
    return means, ll


def oracle(d, mu_range, G=31):
    S = d['states']; N = len(S)
    mk, _ = kf_run(d['obs'], d['mask'], d['actions'], S[None, :, 0, 4])        # known mu
    grid = np.linspace(*mu_range, G)
    mg, ll = kf_run(d['obs'], d['mask'], d['actions'], np.repeat(grid[:, None], N, 1))
    w = np.exp(ll - ll.max(0, keepdims=True)); w /= w.sum(0, keepdims=True)    # posterior over grid (uniform prior)
    mu_hat = np.einsum('gnt,g->nt', w, grid)
    vel_marg = np.einsum('gnt,gntk->ntk', w, mg[..., 2:4])
    return mk[0], mu_hat, vel_marg


# ---------------- main ----------------
def main(seed):
    t_start = time.time(); timing = {}
    data = load_data(); rng = np.random.default_rng(1000 + seed)
    models = A.load_models(seed)
    Hs = {mn: {sp: A.filt(mo, data[sp]) for sp in ['train', 'test', 'heldout']} for mn, mo in models.items()}
    tr, te = data['train'], data['test']; ntr = 1500
    R = {}
    ep_te = np.repeat(np.arange(len(te['obs']))[:, None], C.T_EP, 1)
    flat = A.flat

    # ---------- item 1: probes per regime ----------
    t = time.time()
    def feats(d, H_tr=None):
        o = np.concatenate([d['obs'], d['mask'][..., None]], -1)
        prev = lambda x, L: np.concatenate([np.zeros_like(x[:, :L]), x[:, :-L]], 1)
        a = d['actions']
        lag8 = np.concatenate([prev(o, L) if L else o for L in range(8)] + [prev(a, L) for L in range(1, 8)], -1)
        return {'last_obs': o, 'last_two_obs': np.concatenate([o, prev(o, 1)], -1), 'lag8_obs_act': lag8}
    Ftr = feats({k: v[:ntr] for k, v in tr.items()}); Fte = feats(te)
    for mn in ['trained', 'untrained']:
        Ftr[f'{mn}_h'] = Hs[mn]['train'][:ntr]; Fte[f'{mn}_h'] = Hs[mn]['test']
    Ytr, Yte = flat(tr['states'][:ntr]), flat(te['states'])
    def regimes(d):
        m = d['mask']; mp = np.concatenate([np.zeros_like(m[:, :1]), m[:, :-1]], 1)
        return {'visible_pair': flat(((m < .5) & (mp < .5))[..., None])[:, 0], 'occluded': flat((m > .5)[..., None])[:, 0]}
    rg_tr, rg_te = regimes({k: v[:ntr] for k, v in tr.items()}), regimes(te)
    epf = flat(ep_te[..., None])[:, 0]
    r1 = {}; preds_store = {}
    for fname in Fte:
        Xtr, Xte = flat(Ftr[fname]), flat(Fte[fname])
        p_all = A.Ridge().fit(Xtr, Ytr, rng=np.random.default_rng(0)); P_all = p_all.predict(Xte)
        for reg in ['visible_pair', 'occluded']:
            mtr, mte = rg_tr[reg], rg_te[reg]
            p_reg = A.Ridge().fit(Xtr[mtr], Ytr[mtr], rng=np.random.default_rng(0)); P_reg = p_reg.predict(Xte[mte])
            r1[f'{fname}/fit_all/eval_{reg}'] = C.r2(Yte[mte], P_all[mte]).tolist()
            r1[f'{fname}/fit_{reg}/eval_{reg}'] = C.r2(Yte[mte], P_reg).tolist()
            preds_store[(fname, reg)] = P_reg
        r1[f'{fname}/fit_all/eval_all'] = C.r2(Yte, P_all).tolist()
    r1['n_test_rows'] = {reg: int(rg_te[reg].sum()) for reg in rg_te}
    # bootstrap CIs (episode clusters) for trained_h & best baseline per regime
    ci = {}
    for fname in ['trained_h', 'untrained_h', 'last_two_obs', 'lag8_obs_act']:
        for reg in ['visible_pair', 'occluded']:
            mte = rg_te[reg]; P = preds_store[(fname, reg)]; Y = Yte[mte]
            ci[f'{fname}/fit_{reg}/eval_{reg}'] = [x.tolist() for x in boot_ci(lambda w: wr2(Y, P, w), epf[mte], rng)]
    for reg in ['visible_pair', 'occluded']:   # margin trained - lag8 baseline, CI
        mte = rg_te[reg]; Y = Yte[mte]; P1 = preds_store[('trained_h', reg)]; P2 = preds_store[('lag8_obs_act', reg)]
        ci[f'margin_trained_minus_lag8/{reg}'] = [x.tolist() for x in boot_ci(lambda w: wr2(Y, P1, w) - wr2(Y, P2, w), epf[mte], rng)]
        r1[f'margin_trained_minus_lag8/{reg}'] = (C.r2(Y, P1) - C.r2(Y, P2)).tolist()
    r1['bootstrap95'] = ci
    R['item1_probes_by_regime'] = r1; timing['item1'] = time.time() - t; print('item1', timing['item1'], flush=True)

    # ---------- item 2: oracle ceilings ----------
    t = time.time(); r2o = {}
    for split, mr in [('test', C.MU_TRAIN), ('heldout', C.MU_HELDOUT)]:
        d = data[split]
        mk, mu_hat, vel_m = oracle(d, mr)
        Y = flat(d['states']); vis = flat((d['mask'] < .5)[..., None])[:, 0]
        r2o[f'{split}/kf_known_mu'] = C.r2(Y[:, :4], flat(mk)).tolist()
        r2o[f'{split}/kf_known_mu_visible'] = C.r2(Y[vis, :4], flat(mk)[vis]).tolist()
        r2o[f'{split}/kf_known_mu_occluded'] = C.r2(Y[~vis, :4], flat(mk)[~vis]).tolist()
        r2o[f'{split}/grid_bayes_vel_uw'] = C.r2(Y[:, 2:4], flat(vel_m)).tolist()
        r2o[f'{split}/grid_bayes_mu'] = float(C.r2(Y[:, 4], flat(mu_hat[..., None])[:, 0])[0])
        r2o[f'{split}/grid_bayes_mu_by_t'] = {int(tt): float(C.r2(d['states'][:, tt, 4], mu_hat[:, tt])[0]) for tt in [8, 16, 32, 48, 63]}
        if split == 'test':
            ep = flat(np.repeat(np.arange(len(d['obs']))[:, None], C.T_EP, 1)[..., None])[:, 0]
            mh = flat(mu_hat[..., None])[:, 0]
            r2o['test/grid_bayes_mu_ci95'] = [float(x) for x in boot_ci(lambda w: wr2(Y[:, 4], mh, w)[0], ep, rng)]
            km = flat(mk)
            r2o['test/kf_known_mu_uw_ci95'] = [x.tolist() for x in boot_ci(lambda w: wr2(Y[:, 2:4], km[:, 2:4], w), ep, rng)]
    R['item2_oracle'] = r2o; timing['item2'] = time.time() - t; print('item2', timing['item2'], flush=True)

    # ---------- item 3: position (and re-run velocity/mu) edits, k=1 reported separately ----------
    t = time.time()
    m = models['trained']; p = A.Ridge().fit(flat(Hs['trained']['train'][:ntr]), Ytr, rng=np.random.default_rng(0))
    t0 = A.T0; N = len(te['obs'])
    h = Hs['trained']['test'][:, t0]; s = te['states'][:, t0]; acts = te['actions'][:, t0:t0 + K]
    base_pred = A.decode_rollout(m, h, acts); base_true, _ = C.rollout_np(s, acts)
    r3 = {}; scatter = {}
    for var, j, mag in [('x', 0, 0.1), ('y', 1, 0.1), ('u', 2, 0.3), ('w', 3, 0.3), ('mu', 4, 0.4)]:
        if var in ('x', 'y'): delta = np.where(s[:, j] < 0.5, mag, -mag)
        elif var == 'mu': delta = np.where(s[:, 4] < 1.25, mag, -mag)
        else: delta = rng.choice([-mag, mag], N)
        wv = p.W[:, j]; cur = h @ wv + p.b[j]
        edit = (delta / (wv @ wv))[:, None] * wv[None]
        rnd = rng.normal(size=h.shape); rnd *= (np.linalg.norm(edit, axis=1) / np.linalg.norm(rnd, axis=1))[:, None]
        s_e = s.copy(); s_e[:, j] += delta
        dtrue = C.rollout_np(s_e, acts)[0][..., :2] - base_true[..., :2]
        out = {}
        for kind, he in [('probe', h + edit), ('random', h + rnd)]:
            dpred = A.decode_rollout(m, he, acts) - base_pred
            def stats(wt, kk):
                dp, dt_ = dpred[:, :kk], dtrue[:, :kk]
                err = ((dp - dt_) ** 2).sum((1, 2)); nr = (dt_ ** 2).sum((1, 2)); num = (dp * dt_).sum((1, 2))
                return np.array([1 - (wt * err).sum() / (wt * nr).sum(), (wt * num).sum() / (wt * nr).sum()])
            ones = np.ones(N); ep = np.arange(N)
            for kk, lab in [(1, 'k1'), (K, 'k1to16')]:
                a_, s_ = stats(ones, kk); lo, hi = boot_ci(lambda w: stats(w, kk), ep, rng)
                out[f'{kind}/{lab}'] = dict(agreement=float(a_), slope=float(s_), agreement_ci95=[float(lo[0]), float(hi[0])], slope_ci95=[float(lo[1]), float(hi[1])])
            if kind == 'probe': scatter[var] = (dtrue[:, 0], dpred[:, 0])   # k=1 displacement, for scatter figure
        r3[var] = out
    R['item3_edits'] = r3; R['item3_scatter_k1'] = scatter
    timing['item3'] = time.time() - t; print('item3', flush=True)

    # ---------- item 4: corrected Delta-IIA with informative pairs ----------
    t = time.time(); r4 = {}
    K_TRAIN = 8
    for var, ksub in [('vel', 2), ('mu', 1)]:
        b, s_, t_ = A.make_pairs(tr, 4000, rng); cf, fact, ac = A.cf_targets(tr, b, s_, t_, var)
        H = Hs['trained']['train']; torch.manual_seed(int(rng.integers(1 << 30)))
        rot = A.Rot(64); opt = torch.optim.Adam(rot.parameters(), lr=5e-3)
        HB, HS, AA, CF = C.to_t(H[b, t_]), C.to_t(H[s_, t_]), C.to_t(ac[:, :K_TRAIN]), C.to_t(cf[:, :K_TRAIN])
        for it in range(400):
            idx = torch.randint(0, len(HB), (256,))
            loss = ((m.dec(m.imagine(rot(HB[idx], HS[idx], ksub), AA[idx])) - CF[idx]) ** 2).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        rr = A.Rot(64)
        for split, npairs in [('test', 3000), ('heldout', 1500)]:
            d = data[split]; b2, s2, t2 = A.make_pairs(d, npairs, rng); cf2, fact2, ac2 = A.cf_targets(d, b2, s2, t2, var)
            H2 = Hs['trained'][split]
            def errs(rot_, src=True):
                with torch.no_grad():
                    hi = rot_(C.to_t(H2[b2, t2]), C.to_t(H2[s2, t2]), ksub) if rot_ is not None else C.to_t(H2[b2, t2])
                    pr = m.dec(m.imagine(hi, C.to_t(ac2))).numpy()
                return pr
            pr = {'das': errs(rot), 'null': errs(None), 'rand': errs(rr)}
            hit = {k_: (np.linalg.norm(v - cf2, axis=-1) < TAU).astype(float) for k_, v in pr.items()}
            hit['factual'] = (np.linalg.norm(pr['null'] - fact2, axis=-1) < TAU).astype(float)   # model accuracy on base's own future
            inf = (np.linalg.norm(fact2 - cf2, axis=-1) > TAU).astype(float)                    # (n,K)
            def st(w):
                W_ = w[:, None] * inf; den = W_.sum(0) + 1e-12
                iia = {k_: (W_ * v).sum(0) / den for k_, v in hit.items()}
                return np.stack([iia['das'], iia['null'], iia['rand'], iia['factual'],
                                 iia['das'] - np.maximum(iia['null'], iia['rand']),
                                 (w[:, None] * hit['das']).sum(0) / w.sum(), (w[:, None] * hit['null']).sum(0) / w.sum(),
                                 (w[:, None] * hit['rand']).sum(0) / w.sum()])
            val = st(np.ones(len(b2))); lo, hi_ = boot_ci(st, b2, rng)
            names = ['iia_inf_das', 'iia_inf_null', 'iia_inf_rand', 'acc_inf_factual', 'delta_iia_corrected', 'iia_all_das', 'iia_all_null', 'iia_all_rand']
            out = {n_: dict(value=val[i].tolist(), ci95_lo=lo[i].tolist(), ci95_hi=hi_[i].tolist()) for i, n_ in enumerate(names)}
            out['informative_frac'] = inf.mean(0).tolist(); out['n_informative'] = inf.sum(0).astype(int).tolist()
            with np.errstate(invalid='ignore', divide='ignore'):
                out['ratio_das_over_factual_inf'] = (val[0] / val[3]).tolist()
            r4[f'{var}/{split}'] = out
    R['item4_das_corrected'] = r4; timing['item4'] = time.time() - t; print('item4', timing['item4'], flush=True)

    # ---------- item 5: measured Lipschitz constant, bounds ----------
    t = time.time(); r5 = {}
    mus = np.linspace(*C.MU_TRAIN, 301)
    opn = np.array([np.linalg.norm(Am, 2) for Am in A.A_true(mus)])
    L_meas = float(opn.max()); r5['L_measured_max_opnorm_trainrange'] = L_meas; r5['L_at_mu'] = float(mus[opn.argmax()])
    r5['L_measured_heldout_range'] = float(max(np.linalg.norm(Am, 2) for Am in A.A_true(np.linspace(*C.MU_HELDOUT, 101))))
    # empirical check: finite differences of the true step along test trajectories (collision-free steps)
    S = te['states']; idx = ~te['cols'][:, 1:]
    s0 = S[:, :-1][idx]; a0 = te['actions'][:, :-1][idx]; pert = rng.normal(size=(len(s0), 4)); pert /= np.linalg.norm(pert, axis=1, keepdims=True)
    s1 = s0.copy(); s1[:, :4] += 1e-4 * pert
    f0 = A.f_lin(s0[:, :4], a0, s0[:, 4]); f1 = A.f_lin(s1[:, :4], a0, s1[:, 4])
    r5['L_empirical_max_ratio_random_dirs'] = float((np.linalg.norm(f1 - f0, axis=1) / 1e-4).max())
    p4 = p; W, bb = p4.W[:, :4], p4.b[:4]
    for mn in ['trained']:
        h0 = Hs[mn]['test'][:, t0]; acts = te['actions'][:, t0:t0 + K]
        with torch.no_grad(): him = models[mn].imagine(C.to_t(h0), C.to_t(acts)).numpy()
        phi = np.concatenate([h0[:, None], him], 1) @ W + bb
        e = np.linalg.norm(phi - S[:, t0:t0 + K + 1, :4], axis=-1)
        mu = S[:, 0, 4]
        delta = np.stack([np.linalg.norm(phi[:, k + 1] - A.f_lin(phi[:, k], acts[:, k], mu), axis=1) for k in range(K)], 1)
        nocol = ~te['cols'][:, t0 + 1:t0 + 1 + K].any(1)
        for Lname, L in [('L_1p1', 1 + DT), ('L_measured', L_meas)]:
            e_m = e[nocol].mean(0); dbar = delta[nocol].mean(0).max()
            bound = np.array([L ** k * e_m[0] + dbar * sum(L ** j for j in range(k)) for k in range(K + 1)])
            # trajectory-wise bound: B_k = L^k e_0 + sum_j L^{k-1-j} delta_j  (exact recursion, per trajectory)
            Bt = np.zeros_like(e); Bt[:, 0] = e[:, 0]
            for k in range(K): Bt[:, k + 1] = L * Bt[:, k] + delta[:, k]
            r5[f'{Lname}'] = dict(L=L, e_k_nocol=e_m.tolist(), bound_mean_form=bound.tolist(), tightness_mean_form=(e_m / bound).tolist(),
                                  trajwise_bound_mean_nocol=Bt[nocol].mean(0).tolist(),
                                  trajwise_holds_frac_nocol=float((e[nocol] <= Bt[nocol] + 1e-9).mean()),
                                  trajwise_holds_frac_contact=float((e[~nocol] <= Bt[~nocol] + 1e-9).mean()),
                                  trajwise_violation_frac_by_k_contact=(e[~nocol] > Bt[~nocol] + 1e-9).mean(0).tolist(),
                                  e_k_contact=e[~nocol].mean(0).tolist(), trajwise_bound_mean_contact=Bt[~nocol].mean(0).tolist(),
                                  tightness_trajwise_nocol=(e[nocol].mean(0) / Bt[nocol].mean(0)).tolist())
        r5['n_nocol'] = int(nocol.sum()); r5['n_contact'] = int((~nocol).sum())
    # analytic true exponent average (Jensen correction)
    r5['true_exponent_exact_avg_per_s'] = float(np.mean(np.log(1 - np.linspace(*C.MU_TRAIN, 10001) * DT)) / DT)
    R['item5_lipschitz_bound'] = r5; timing['item5'] = time.time() - t; print('item5', flush=True)

    # ---------- item 6: Lyapunov like-with-like ----------
    t = time.time(); r6 = {}
    rl = np.random.default_rng(7); n, TL, burn = 64, 300, 50
    hL = C.to_t(Hs['trained']['test'][:n, t0]); aL = C.to_t(C.gen_actions(rl, n, TL))
    U = torch.as_tensor(np.linalg.qr(W)[0], dtype=torch.float32)                    # 64x4 orthonormal basis of probe readout space
    jf = vmap(jacrev(lambda hh, aa: m.F(hh[None], aa[None])[0]))
    Qf = torch.linalg.qr(torch.randn(n, 64, 4))[0]; Qp = torch.eye(4).expand(n, 4, 4).clone()
    lf = torch.zeros(n, 4); lp = torch.zeros(n, 4)
    for tt in range(TL):
        J = jf(hL, aL[:, tt])
        with torch.no_grad(): hL = m.F(hL, aL[:, tt])
        Qf, Rf = torch.linalg.qr(J @ Qf)
        Jp = U.T @ J @ U                                                            # compressed (probe-subspace) tangent map
        Qp, Rp = torch.linalg.qr(Jp @ Qp)
        if tt >= burn:
            lf += torch.log(torch.abs(torch.diagonal(Rf, dim1=1, dim2=2)) + 1e-30)
            lp += torch.log(torch.abs(torch.diagonal(Rp, dim1=1, dim2=2)) + 1e-30)
    steps = TL - burn
    r6['latent_top4_per_step'] = (lf / steps).mean(0).tolist(); r6['latent_top4_per_s'] = (lf / steps / DT).mean(0).tolist()
    r6['probe_subspace_per_step'] = (lp / steps).mean(0).tolist(); r6['probe_subspace_per_s'] = (lp / steps / DT).mean(0).tolist()
    # direct test: perturb position by +0.02 along x-probe direction, imagine, decoded separation (collision-free windows)
    hh0 = Hs['trained']['test'][:, t0]; acts = te['actions'][:, t0:t0 + K]
    wx = p.W[:, 0]; d0 = 0.02
    sep = np.abs(A.decode_rollout(m, hh0 + (d0 / (wx @ wx)) * wx[None], acts)[..., 0] - A.decode_rollout(m, hh0, acts)[..., 0])
    s_e = S[:, t0].copy(); s_e[:, 0] = np.clip(s_e[:, 0] + d0, 0, 1)
    tsep = np.abs(C.rollout_np(s_e, acts)[0][..., 0] - C.rollout_np(S[:, t0], acts)[0][..., 0])
    nocol = ~te['cols'][:, t0 + 1:t0 + 1 + K].any(1)
    ms_, mt_ = sep[nocol].mean(0), tsep[nocol].mean(0)
    r6['direct_x_perturb'] = dict(model_sep=ms_.tolist(), true_sep=mt_.tolist(),
                                  model_rate_per_step=float(np.log(ms_[-1] / ms_[0]) / (K - 1)),
                                  model_rate_per_s=float(np.log(ms_[-1] / ms_[0]) / ((K - 1) * DT)),
                                  true_rate_per_step=float(np.log(mt_[-1] / mt_[0]) / (K - 1)))
    r6['true_per_step'] = [0.0, 0.0, float(np.mean(np.log(1 - S[:n, 0, 4] * DT))), float(np.mean(np.log(1 - S[:n, 0, 4] * DT)))]
    R['item6_lyapunov'] = r6; timing['item6'] = time.time() - t; print('item6', flush=True)

    # ---------- item 7: wall contact ----------
    t = time.time(); r7 = {}
    def contact_axes(d):
        Sx = d['states']; a = d['actions']
        c = 1 - Sx[..., 4:5] * DT
        pre = Sx[:, :-1, :2] + (c[:, :-1] * Sx[:, :-1, 2:4] + a[:, :-1] * DT) * DT          # pre-reflection position at t+1
        return ((pre < 0) | (pre > 1))                                                     # (N,T-1,2): contact on step t->t+1
    ctr, cte = contact_axes({k: v[:ntr] for k, v in tr.items()}), contact_axes(te)
    ytr = ctr.any(-1)[:, A.T_MIN:].reshape(-1); yte = cte.any(-1)[:, A.T_MIN:].reshape(-1)
    for fname in ['trained_h', 'untrained_h', 'last_two_obs', 'lag8_obs_act']:
        Xtr = Ftr[fname][:, A.T_MIN:-1].reshape(-1, Ftr[fname].shape[-1]); Xte = Fte[fname][:, A.T_MIN:-1].reshape(-1, Fte[fname].shape[-1])
        mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-8
        clf = LogisticRegression(max_iter=300, C=1.0).fit((Xtr - mx) / sx, ytr)
        r7[f'contact_next_step_auroc/{fname}'] = float(roc_auc_score(yte, clf.predict_proba((Xte - mx) / sx)[:, 1]))
    r7['contact_base_rate'] = float(yte.mean())
    # velocity sign flip: probe fit on one-step PRIOR states F(h_t,a_t) -> u_{t+1}, w_{t+1}
    def prior_states(H, d):
        with torch.no_grad():
            return m.F(C.to_t(H[:, A.T_MIN:-1].reshape(-1, 64)), C.to_t(d['actions'][:, A.T_MIN:-1].reshape(-1, 2))).numpy()
    Ptr = prior_states(Hs['trained']['train'][:ntr], {k: v[:ntr] for k, v in tr.items()}); Pte = prior_states(Hs['trained']['test'], te)
    Vtr = tr['states'][:ntr, A.T_MIN + 1:, 2:4].reshape(-1, 2); Vte = te['states'][:, A.T_MIN + 1:, 2:4].reshape(-1, 2)
    pp = A.Ridge().fit(Ptr, Vtr, rng=np.random.default_rng(0)); Vhat = pp.predict(Pte)
    r7['prior_state_probe_r2_uw'] = C.r2(Vte, Vhat).tolist()
    Vprev = te['states'][:, A.T_MIN:-1, 2:4].reshape(-1, 2)
    cax = cte[:, A.T_MIN:].reshape(-1, 2)
    big = np.abs(Vte) > 0.05                                                               # ignore near-zero velocities
    for ax, nm in [(0, 'u'), (1, 'w')]:
        ev = cax[:, ax] & big[:, ax]; ne = ~cax[:, ax] & big[:, ax]
        r7[f'sign_acc_at_contact/{nm}'] = float((np.sign(Vhat[ev, ax]) == np.sign(Vte[ev, ax])).mean())
        r7[f'sign_acc_no_contact/{nm}'] = float((np.sign(Vhat[ne, ax]) == np.sign(Vte[ne, ax])).mean())
        r7[f'no_flip_baseline_sign_acc_at_contact/{nm}'] = float((np.sign(Vprev[ev, ax]) == np.sign(Vte[ev, ax])).mean())
        r7[f'n_contact_events/{nm}'] = int(ev.sum())
    # decoded-displacement test: sign of D(F^2 h_t) - D(F h_t) vs true x_{t+2}-x_{t+1}, at contact on t->t+1
    with torch.no_grad():
        Hf = C.to_t(Hs['trained']['test'][:, A.T_MIN:-2].reshape(-1, 64)); a1 = C.to_t(te['actions'][:, A.T_MIN:-2].reshape(-1, 2)); a2 = C.to_t(te['actions'][:, A.T_MIN + 1:-1].reshape(-1, 2))
        h1 = m.F(Hf, a1); h2 = m.F(h1, a2); dd = (m.dec(h2) - m.dec(h1)).numpy()
    tdd = (te['states'][:, A.T_MIN + 2:, :2] - te['states'][:, A.T_MIN + 1:-1, :2]).reshape(-1, 2)
    prevd = (te['states'][:, A.T_MIN:-2, :2] - te['states'][:, A.T_MIN - 1:-3, :2]).reshape(-1, 2) if A.T_MIN >= 1 else None
    cax2 = cte[:, A.T_MIN:-1].reshape(-1, 2)
    for ax, nm in [(0, 'x'), (1, 'y')]:
        ev = cax2[:, ax] & (np.abs(tdd[:, ax]) > 0.005)
        r7[f'decoded_disp_sign_acc_after_contact/{nm}'] = float((np.sign(dd[ev, ax]) == np.sign(tdd[ev, ax])).mean())
        r7[f'pre_contact_disp_sign_baseline/{nm}'] = float((np.sign(prevd[ev, ax]) == np.sign(tdd[ev, ax])).mean())
    R['item7_contact'] = r7; timing['item7'] = time.time() - t; print('item7', flush=True)

    # ---------- item 9: stealth adversarial ----------
    t = time.time(); r9 = {}
    tt_, Wn = 32, 16
    sel = np.where((~te['cols'][:, tt_ + 1]) & (te['mask'][:, tt_ + 1] < .5))[0][:400]
    obs = C.to_t(te['obs'][sel, :tt_ + 1]); mask = C.to_t(te['mask'][sel, :tt_ + 1]); acs = C.to_t(te['actions'][sel, :tt_ + 1])
    onext = C.to_t(te['obs'][sel, tt_ + 1]); pos_t = C.to_t(S[sel, tt_, :2])
    Wt = C.to_t(p.W[:, :2]); bt = C.to_t(p.b[:2])
    win = torch.zeros_like(obs); win[:, tt_ - Wn + 1:] = 1; win = win * (1 - mask[..., None])
    def run(o):
        hs = m.filter(o, mask, acs)
        h = hs[:, -1]
        perr = torch.linalg.norm(h @ Wt + bt - pos_t, dim=1)
        resid_next = torch.linalg.norm(m.dec(m.F(h, acs[:, -1])) - onext, dim=1)          # observable residual on clean o_{t+1}
        pr = m.dec(m.F(hs[:, :-1].reshape(-1, 64), acs[:, :-1].reshape(-1, 2))).reshape(len(o), -1, 2)
        rw = torch.linalg.norm(pr - o[:, 1:], dim=-1)                                      # in-window residual vs (perturbed) observations
        vm = (1 - mask[:, 1:]) * win[:, 1:, 0].clamp(max=1) if False else (1 - mask[:, 1:])
        wsel = vm * (torch.arange(o.shape[1] - 1) >= tt_ - Wn).float()
        resid_win = (rw * wsel).sum(1) / wsel.sum(1).clamp(min=1)
        return perr, resid_next, resid_win
    with torch.no_grad(): c_perr, c_rn, c_rw = run(obs)
    r9['clean'] = dict(probe_err=c_perr.mean().item(), resid_next=c_rn.mean().item(), resid_window=c_rw.mean().item())
    for eps in [0.01, 0.02]:
        for lam in [0.0, 1.0, 10.0, 100.0]:
            delta = torch.zeros_like(obs, requires_grad=True)
            for it in range(30):
                perr, rn, rw = run(obs + delta * win)
                loss = (perr ** 2).sum() - lam * ((rn ** 2).sum() + (rw ** 2).sum())
                g, = torch.autograd.grad(loss, delta)
                with torch.no_grad(): delta += (eps / 6) * g.sign(); delta.clamp_(-eps, eps)
            with torch.no_grad(): perr, rn, rw = run(obs + delta.detach() * win)
            yl = np.r_[np.zeros(len(sel)), np.ones(len(sel))]
            r9[f'eps={eps}/lambda={lam}'] = dict(
                probe_err=perr.mean().item(), resid_next=rn.mean().item(), resid_window=rw.mean().item(),
                auroc_resid_next=float(roc_auc_score(yl, np.r_[c_rn.numpy(), rn.numpy()])),
                auroc_resid_window=float(roc_auc_score(yl, np.r_[c_rw.numpy(), rw.numpy()])),
                auroc_resid_combined=float(roc_auc_score(yl, np.r_[(c_rn + c_rw).numpy(), (rn + rw).numpy()])),
                frac_probe_err_gt_2x_clean=float((perr > 2 * c_perr).float().mean().item()))
    R['item9_stealth_adv'] = r9; timing['item9'] = time.time() - t; print('item9', timing['item9'], flush=True)

    timing['total'] = time.time() - t_start; R['timing_s'] = timing
    pickle.dump(R, open(f'{OUT}/rev1_seed{seed}.pkl', 'wb'))
    print('done', timing, flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
