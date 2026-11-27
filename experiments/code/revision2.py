"""Revision 2 (REVIEW_R2 items A2, A4, A6, A7, A10, N1, N7): extra analyses on the SAME models/seeds/data.
Usage: python revision2.py SEED  -> out/rev2_seedS.pkl
"""
import sys, os, time, pickle
import numpy as np, torch
from torch.func import jacrev, vmap
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
import common as C
from train import load_data
import analysis as A
from revision1 import boot_ci, wr2, oracle

OUT = A.OUT
torch.set_num_threads(int(os.environ.get('THREADS', 1)))
DT, TAU, K = C.DT, A.TAU, A.K_ROLL
flat = A.flat
VARS = A.VARS


def imagine_np(m, h, acts):
    with torch.no_grad(): return m.imagine(C.to_t(h), C.to_t(acts)).numpy()


def main(seed):
    t_start = time.time(); timing = {}
    data = load_data(); rng = np.random.default_rng(2000 + seed)
    models = A.load_models(seed); m = models['trained']; mu_ = models['untrained']
    Hs = {mn: {sp: A.filt(mo, data[sp]) for sp in ['train', 'test']} for mn, mo in models.items()}
    tr, te = data['train'], data['test']; ntr = 1500; Nte = len(te['obs'])
    Ytr = flat(tr['states'][:ntr]); Yte = flat(te['states'])
    p_enc = A.Ridge().fit(flat(Hs['trained']['train'][:ntr]), Ytr, rng=np.random.default_rng(0))   # encoded-state probe (as exp1)
    R = {}

    # ================= A2: refit probes on imagined states =================
    t = time.time(); K2 = 16; t0 = A.T0
    # fit set: training episodes (disjoint from test), several start times for more data
    Xf = {k: [] for k in range(K2)}; Yf = {k: [] for k in range(K2)}
    for t0f in [16, 24, 32]:
        him = imagine_np(m, Hs['trained']['train'][:ntr, t0f], tr['actions'][:ntr, t0f:t0f + K2])
        for k in range(K2):
            Xf[k].append(him[:, k]); Yf[k].append(tr['states'][:ntr, t0f + 1 + k])
    him_te = imagine_np(m, Hs['trained']['test'][:, t0], te['actions'][:, t0:t0 + K2])
    S_te = te['states'][:, t0 + 1:t0 + 1 + K2]
    ep = np.arange(Nte)
    r2a = {'transfer': [], 'refit': [], 'gap_transfer_minus_refit': [], 'filtered_same_time': [],
           'transfer_ci95': [], 'refit_ci95': [], 'gap_ci95': []}
    for k in range(K2):
        pr = A.Ridge().fit(np.concatenate(Xf[k]), np.concatenate(Yf[k]), rng=np.random.default_rng(0))
        Pt = p_enc.predict(him_te[:, k]); Pr = pr.predict(him_te[:, k]); Y = S_te[:, k]
        r2a['transfer'].append(C.r2(Y, Pt).tolist()); r2a['refit'].append(C.r2(Y, Pr).tolist())
        r2a['gap_transfer_minus_refit'].append((C.r2(Y, Pt) - C.r2(Y, Pr)).tolist())
        r2a['filtered_same_time'].append(C.r2(Y, p_enc.predict(Hs['trained']['test'][:, t0 + 1 + k])).tolist())
        if k in (0, 3, 7, 15):
            lo, hi = boot_ci(lambda w: np.concatenate([wr2(Y, Pt, w), wr2(Y, Pr, w), wr2(Y, Pt, w) - wr2(Y, Pr, w)]), ep, rng)
            r2a['transfer_ci95'].append([k + 1, lo[:5].tolist(), hi[:5].tolist()])
            r2a['refit_ci95'].append([k + 1, lo[5:10].tolist(), hi[5:10].tolist()])
            r2a['gap_ci95'].append([k + 1, lo[10:].tolist(), hi[10:].tolist()])
    R['A2_refit_imagined'] = r2a; timing['A2'] = time.time() - t; print('A2', timing['A2'], flush=True)

    # ================= A4 (+A10 hashed control): min-over-contrasts margins =================
    t = time.time()
    def obsfeats(d):
        o = np.concatenate([d['obs'], d['mask'][..., None]], -1)
        prev = lambda x, L: np.concatenate([np.zeros_like(x[:, :L]), x[:, :-L]], 1)
        lag8 = np.concatenate([prev(o, L) if L else o for L in range(8)] + [prev(d['actions'], L) for L in range(1, 8)], -1)
        return {'last_two_obs': np.concatenate([o, prev(o, 1)], -1), 'lag8_obs_act': lag8}
    Ftr = obsfeats({k: v[:ntr] for k, v in tr.items()}); Fte = obsfeats(te)
    hr = np.random.default_rng(999)   # fixed hash, identical across seeds
    Wh = hr.normal(size=(Ftr['lag8_obs_act'].shape[-1], 512)) * 50.0; bh = hr.uniform(0, 2 * np.pi, 512)
    for name, dim in [('hash64', 64), ('hash512', 512)]:
        Ftr[name] = np.cos(Ftr['lag8_obs_act'] @ Wh[:, :dim] + bh[:dim]); Fte[name] = np.cos(Fte['lag8_obs_act'] @ Wh[:, :dim] + bh[:dim])
    for mn in ['trained', 'untrained']:
        Ftr[f'{mn}_h'] = Hs[mn]['train'][:ntr]; Fte[f'{mn}_h'] = Hs[mn]['test']
    def regimes(d):
        mk = d['mask']; mp = np.concatenate([np.zeros_like(mk[:, :1]), mk[:, :-1]], 1)
        return {'visible_pair': flat(((mk < .5) & (mp < .5))[..., None])[:, 0], 'occluded': flat((mk > .5)[..., None])[:, 0]}
    rg_tr, rg_te = regimes({k: v[:ntr] for k, v in tr.items()}), regimes(te)
    epf = flat(np.repeat(ep[:, None], C.T_EP, 1)[..., None])[:, 0]
    # oracle (model independent): KF known mu for x,y,u,w ; grid-Bayes for mu
    mk_, mu_hat, _ = oracle(te, C.MU_TRAIN)
    P_or = np.concatenate([flat(mk_), flat(mu_hat[..., None])], 1)
    r4 = {}
    contrasts = ['last_two_obs', 'lag8_obs_act', 'untrained_h', 'hash64', 'hash512']
    for reg in ['visible_pair', 'occluded']:
        mtr, mte = rg_tr[reg], rg_te[reg]; Y = Yte[mte]
        P = {}
        for f in ['trained_h'] + contrasts:
            P[f] = A.Ridge().fit(flat(Ftr[f])[mtr], Ytr[mtr], rng=np.random.default_rng(0)).predict(flat(Fte[f])[mte])
        r2s = {f: C.r2(Y, P[f]) for f in P}; r2s['oracle'] = C.r2(Y, P_or[mte])
        margins = np.stack([r2s['trained_h'] - r2s[c] for c in contrasts])         # (n_contrasts, 5)
        binding = [contrasts[i] for i in margins.argmin(0)]
        def stat(w):
            rr = {f: wr2(Y, P[f], w) for f in P}; ro = wr2(Y, P_or[mte], w)
            mg = np.stack([rr['trained_h'] - rr[c] for c in contrasts]).min(0)
            return np.concatenate([mg, rr['trained_h'] / ro, mg / ro])
        lo, hi = boot_ci(stat, epf[mte], rng)
        r4[reg] = dict(r2={f: v.tolist() for f, v in r2s.items()}, margin_min=margins.min(0).tolist(), binding_contrast=binding,
                       margins_each={c: margins[i].tolist() for i, c in enumerate(contrasts)},
                       oracle_normalised_r2=(r2s['trained_h'] / r2s['oracle']).tolist(),
                       oracle_normalised_margin=(margins.min(0) / r2s['oracle']).tolist(),
                       margin_min_ci95=[lo[:5].tolist(), hi[:5].tolist()], oracle_norm_r2_ci95=[lo[5:10].tolist(), hi[5:10].tolist()],
                       oracle_norm_margin_ci95=[lo[10:].tolist(), hi[10:].tolist()])
    R['A4_min_margins'] = r4; timing['A4'] = time.time() - t; print('A4', timing['A4'], flush=True)

    # ================= A10 support test (shared reference) =================
    real = flat(Hs['trained']['test'])
    ref_idx = rng.choice(len(real), 20000, replace=False); held_idx = np.setdiff1d(np.arange(len(real)), ref_idx)[:5000]
    ref = real[ref_idx]; mu_r = ref.mean(0); cov_i = np.linalg.pinv(np.cov(ref.T))
    nn = NearestNeighbors(n_neighbors=10).fit(ref)
    maha = lambda X: np.sqrt(np.einsum('ni,ij,nj->n', X - mu_r, cov_i, X - mu_r))
    knn = lambda X: nn.kneighbors(X)[0].mean(1)
    thr = {'maha_p99': float(np.percentile(maha(real[held_idx]), 99)), 'knn_p99': float(np.percentile(knn(real[held_idx]), 99))}
    def support(X):
        return dict(frac_outside_maha_p99=float((maha(X) > thr['maha_p99']).mean()), frac_outside_knn_p99=float((knn(X) > thr['knn_p99']).mean()))

    # ================= A6: friction edits on informative pairs; A10 support for edits =================
    t = time.time(); r6 = {'support_thresholds': thr, 'support_real_heldout': support(real[held_idx])}
    h = Hs['trained']['test'][:, t0]; s = te['states'][:, t0]; acts = te['actions'][:, t0:t0 + K]
    base_pred = A.decode_rollout(m, h, acts); base_true, _ = C.rollout_np(s, acts)
    for var, j, mag in [('x', 0, 0.1), ('y', 1, 0.1), ('u', 2, 0.3), ('w', 3, 0.3), ('mu', 4, 0.4)]:
        if var in ('x', 'y'): delta = np.where(s[:, j] < 0.5, mag, -mag)
        elif var == 'mu': delta = np.where(s[:, 4] < 1.25, mag, -mag)
        else: delta = rng.choice([-mag, mag], Nte)
        wv = p_enc.W[:, j]; edit = (delta / (wv @ wv))[:, None] * wv[None]
        s_e = s.copy(); s_e[:, j] += delta
        dtrue = C.rollout_np(s_e, acts)[0][..., :2] - base_true[..., :2]
        dpred = A.decode_rollout(m, h + edit, acts) - base_pred
        mag_t = np.linalg.norm(dtrue, axis=-1)                         # (N,K)
        inf = mag_t > TAU
        out = {'informative_frac_by_k': inf.mean(0).tolist()}
        def agree_k(w, k):   # per-horizon agreement on informative pairs at step k only
            sel = inf[:, k]; ww = w[sel]
            if sel.sum() == 0: return np.array([np.nan, np.nan])
            dp, dt_ = dpred[sel, k], dtrue[sel, k]
            return np.array([1 - (ww * ((dp - dt_) ** 2).sum(1)).sum() / (ww * (dt_ ** 2).sum(1)).sum(), (ww * (dp * dt_).sum(1)).sum() / (ww * (dt_ ** 2).sum(1)).sum()])
        out['agreement_inf_by_k'] = [float(agree_k(np.ones(Nte), k)[0]) for k in range(K)]
        out['slope_inf_by_k'] = [float(agree_k(np.ones(Nte), k)[1]) for k in range(K)]
        kfirst = int(np.argmax(inf.mean(0) >= 0.5)) if (inf.mean(0) >= 0.5).any() else None
        out['first_k_with_50pct_informative'] = None if kfirst is None else kfirst + 1
        if kfirst is not None:
            v = agree_k(np.ones(Nte), kfirst); lo, hi = boot_ci(lambda w: agree_k(w, kfirst), ep, rng)
            out['at_first_k'] = dict(k=kfirst + 1, n_inf=int(inf[:, kfirst].sum()), agreement=float(v[0]), slope=float(v[1]), agreement_ci95=[float(lo[0]), float(hi[0])], slope_ci95=[float(lo[1]), float(hi[1])])
        out['support'] = support(h + edit)
        rnd = rng.normal(size=h.shape); rnd *= (np.linalg.norm(edit, axis=1) / np.linalg.norm(rnd, axis=1))[:, None]
        out['support_random_same_norm'] = support(h + rnd)
        r6[f'edit/{var}'] = out
    timing['A6edits'] = time.time() - t; print('A6 edits', flush=True)

    # ================= A6: DAS (null/rand contrasts), single summary, max-stat permutation, power =================
    t = time.time(); K_TRAIN = 8
    def train_rot(model, readout, H, var, ksub):
        b, s_, t_ = A.make_pairs(tr, 4000, rng); cf, fact, ac = A.cf_targets(tr, b, s_, t_, var)
        torch.manual_seed(int(rng.integers(1 << 30)))
        rot = A.Rot(64); opt = torch.optim.Adam(rot.parameters(), lr=5e-3)
        HB, HS, AA, CF = C.to_t(H[b, t_]), C.to_t(H[s_, t_]), C.to_t(ac[:, :K_TRAIN]), C.to_t(cf[:, :K_TRAIN])
        for it in range(400):
            idx = torch.randint(0, len(HB), (256,))
            loss = ((readout(model.imagine(rot(HB[idx], HS[idx], ksub), AA[idx])) - CF[idx]) ** 2).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        return rot
    def das_hits(model, readout, rot, H2, d, var, ksub, npairs):
        b2, s2, t2 = A.make_pairs(d, npairs, rng); cf2, fact2, ac2 = A.cf_targets(d, b2, s2, t2, var)
        with torch.no_grad():
            pr = {nm: readout(model.imagine(r_(C.to_t(H2[b2, t2]), C.to_t(H2[s2, t2]), ksub) if r_ is not None else C.to_t(H2[b2, t2]), C.to_t(ac2))).numpy()
                  for nm, r_ in [('das', rot), ('null', None), ('rand', A.Rot(64))]}
        hit = {k_: (np.linalg.norm(v - cf2, axis=-1) < TAU).astype(float) for k_, v in pr.items()}
        hit['factual'] = (np.linalg.norm(pr['null'] - fact2, axis=-1) < TAU).astype(float)
        inf = (np.linalg.norm(fact2 - cf2, axis=-1) > TAU).astype(float)
        return b2, hit, inf
    r6d = {}
    for var, ksub in [('vel', 2), ('mu', 1)]:
        rot = train_rot(m, m.dec, Hs['trained']['train'], var, ksub)
        b2, hit, inf = das_hits(m, m.dec, rot, Hs['trained']['test'], te, var, ksub, 3000)
        hz = inf.mean(0) >= 0.10                                       # pre-declared informative horizons: >=10% informative
        def curves(w):
            W_ = w[:, None] * inf; den = W_.sum(0) + 1e-12
            ii = {k_: (W_ * v).sum(0) / den for k_, v in hit.items()}
            d_ = ii['das'] - np.maximum(ii['null'], ii['rand'])
            # single summary: informative-count-weighted mean of corrected Delta-IIA over declared horizons
            wk = W_.sum(0) * hz; summ = (d_ * wk).sum() / wk.sum()
            ceil = ii['factual'] - ii['null']                          # max attainable gain over null (power bound)
            with np.errstate(invalid='ignore', divide='ignore'):
                norm = np.where(ceil > 0.05, (ii['das'] - ii['null']) / ceil, np.nan)
            return np.concatenate([[summ], d_, ceil, norm, ii['das'], ii['null'], ii['factual']])
        val = curves(np.ones(len(b2))); lo, hi = boot_ci(curves, b2, rng)
        Kk = K
        sl = lambda a, i: a[1 + i * Kk:1 + (i + 1) * Kk].tolist()
        out = dict(declared_horizons=(np.where(hz)[0]).tolist(), summary_delta_iia=float(val[0]), summary_ci95=[float(lo[0]), float(hi[0])],
                   delta_iia_corr=sl(val, 0), delta_iia_corr_ci95=[sl(lo, 0), sl(hi, 0)],
                   power_bound_acc_minus_null=sl(val, 1), power_bound_ci95=[sl(lo, 1), sl(hi, 1)],
                   normalised_gain=sl(val, 2), iia_inf_das=sl(val, 3), iia_inf_null=sl(val, 4), acc_inf_factual=sl(val, 5),
                   informative_frac=inf.mean(0).tolist())
        # max-statistic sign-flip permutation (DAS vs null, paired per pair, all horizons flipped jointly per base episode)
        diff = (hit['das'] - hit['null']) * inf                        # (n,K)
        cnt = inf.sum(0) + 1e-12
        def maxstat(sg): return ((sg[:, None] * diff).sum(0) / cnt)[hz].max()
        uniq, invb = np.unique(b2, return_inverse=True)
        obs_ = maxstat(np.ones(len(b2)))
        perm = np.array([maxstat(rng.choice([-1.0, 1.0], len(uniq))[invb]) for _ in range(2000)])
        out['maxstat_obs'] = float(obs_); out['maxstat_perm_p'] = float((1 + (perm >= obs_).sum()) / (1 + len(perm)))
        out['maxstat_perm_p95_threshold'] = float(np.percentile(perm, 95))
        r6d[var] = out
    r6['das'] = r6d; R['A6_friction'] = r6
    timing['A6das'] = time.time() - t; print('A6 das', timing['A6das'], flush=True)

    # ================= A10: untrained twin DAS with readout refit on twin latents =================
    t = time.time()
    Htw = Hs['untrained']['train']
    with torch.no_grad():
        Ptw = mu_.F(C.to_t(Htw[:, 8:-1].reshape(-1, 64)), C.to_t(tr['actions'][:, 8:-1].reshape(-1, 2)))
    Ytw = C.to_t(tr['states'][:, 9:, :2].reshape(-1, 2))
    dec_tw = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ELU(), torch.nn.Linear(64, 2))
    opt = torch.optim.Adam(dec_tw.parameters(), lr=3e-3)
    for it in range(2000):
        idx = torch.randint(0, len(Ptw), (512,))
        loss = ((dec_tw(Ptw[idx]) - Ytw[idx]) ** 2).sum(-1).mean(); opt.zero_grad(); loss.backward(); opt.step()
    for p_ in dec_tw.parameters(): p_.requires_grad_(False)
    rtw = {}
    with torch.no_grad():
        Pte_tw = mu_.F(C.to_t(Hs['untrained']['test'][:, 8:-1].reshape(-1, 64)), C.to_t(te['actions'][:, 8:-1].reshape(-1, 2)))
        rmse = float(torch.sqrt(((dec_tw(Pte_tw) - C.to_t(te['states'][:, 9:, :2].reshape(-1, 2))) ** 2).sum(-1).mean()))
    rtw['twin_refit_readout_one_step_rmse'] = rmse
    for var, ksub in [('vel', 2), ('mu', 1)]:
        rot = train_rot(mu_, dec_tw, Hs['untrained']['train'], var, ksub)
        b2, hit, inf = das_hits(mu_, dec_tw, rot, Hs['untrained']['test'], te, var, ksub, 3000)
        def st(w):
            W_ = w[:, None] * inf; den = W_.sum(0) + 1e-12
            ii = {k_: (W_ * v).sum(0) / den for k_, v in hit.items()}
            return np.concatenate([ii['das'][:4], ii['null'][:4], ii['factual'][:4]])
        v = st(np.ones(len(b2))); lo, hi = boot_ci(st, b2, rng)
        rtw[var] = dict(iia_inf_das_k0to3=v[:4].tolist(), iia_inf_null_k0to3=v[4:8].tolist(), acc_inf_factual_k0to3=v[8:].tolist(),
                        das_ci95=[lo[:4].tolist(), hi[:4].tolist()])
    R['A10_twin_refit_das'] = rtw; timing['A10twin'] = time.time() - t; print('A10 twin', timing['A10twin'], flush=True)

    # ================= A7: off-target-controlled x perturbation (+N1 readout-projected rates) =================
    t = time.time(); r7 = {}
    Wall = p_enc.W                                             # 64x5 (x,y,u,w,mu)
    d0 = 0.02; nocol = ~te['cols'][:, t0 + 1:t0 + 1 + K].any(1)
    s_e = te['states'][:, t0].copy(); s_e[:, 0] = s_e[:, 0] + d0
    tsep = np.abs(C.rollout_np(s_e, acts)[0][..., 0] - base_true[..., 0])
    edits = {}
    wx = Wall[:, 0]; edits['plain_x_probe'] = np.tile((d0 / (wx @ wx)) * wx, (Nte, 1))
    for nm, cols in [('joint_xyuw', [0, 1, 2, 3]), ('joint_xyuwmu', [0, 1, 2, 3, 4])]:
        Wc = Wall[:, cols]; c = np.zeros(len(cols)); c[0] = d0
        edits[nm] = np.tile(Wc @ np.linalg.solve(Wc.T @ Wc, c), (Nte, 1))   # minimal-norm edit meeting all readout constraints
    for nm, e in edits.items():
        he = h + e
        ro = (he @ Wall + p_enc.b) - (h @ Wall + p_enc.b)
        sep = np.abs(A.decode_rollout(m, he, acts)[..., 0] - base_pred[..., 0])
        ratio = sep[nocol] / np.maximum(tsep[nocol], 1e-6)
        v = ratio.mean(0); lo, hi = boot_ci(lambda w: (w[:, None] * ratio).sum(0) / w.sum(), np.arange(nocol.sum()), rng)
        # also off-target readout drift along the imagined trajectory (u,w readouts at k via encoded probe: transfer caveat)
        r7[nm] = dict(readout_change_k0=dict(zip(VARS, ro.mean(0).tolist())), edit_norm=float(np.linalg.norm(e[0])),
                      model_sep_nocol=sep[nocol].mean(0).tolist(), true_sep_nocol=tsep[nocol].mean(0).tolist(),
                      ratio_sep_model_over_true=v.tolist(), ratio_ci95=[lo.tolist(), hi.tolist()], support=support(he))
    r7['n_nocol'] = int(nocol.sum())
    # N1: readout-projected finite-time rates (1/k) log sigma_i(W J_k...J_1) / sigma_i(W), along imagined trajectories (collision-free windows)
    idx = np.where(nocol)[0]
    hh = C.to_t(h[idx]); aa = C.to_t(acts[idx]); Wt = C.to_t(Wall[:, :4].T)
    jf = vmap(jacrev(lambda x_, a_: m.F(x_[None], a_[None])[0]))
    Pm = torch.eye(64).expand(len(idx), 64, 64).clone(); sv0 = torch.linalg.svdvals(Wt)
    rates = []; Ptrue = np.tile(np.eye(4), (len(idx), 1, 1)); rates_true = []
    mus = te['states'][idx, 0, 4]
    for k in range(K):
        J = jf(hh, aa[:, k])
        with torch.no_grad(): hh = m.F(hh, aa[:, k])
        Pm = J @ Pm
        sv = torch.linalg.svdvals(Wt @ Pm)                    # (n,4)
        rates.append((torch.log(sv / sv0) / (k + 1)).mean(0).tolist())
        Ptrue = A.A_true(mus) @ Ptrue
        rates_true.append((np.log(np.linalg.svd(Ptrue, compute_uv=False)) / (k + 1)).mean(0).tolist())
    r7['N1_readout_projected_rate_per_step_by_k'] = rates; r7['N1_true_rate_per_step_by_k'] = rates_true
    R['A7_controlled_perturbation'] = r7; timing['A7'] = time.time() - t; print('A7', flush=True)

    # ================= A10: contact edit =================
    t = time.time(); r10 = {}
    def contact_axes(d):
        Sx = d['states']; a = d['actions']; c = 1 - Sx[..., 4:5] * DT
        pre = Sx[:, :-1, :2] + (c[:, :-1] * Sx[:, :-1, 2:4] + a[:, :-1] * DT) * DT
        return (pre < 0) | (pre > 1)
    ctr = contact_axes({k: v[:ntr] for k, v in tr.items()}); cte = contact_axes(te)
    Xtr = Hs['trained']['train'][:ntr, 8:-1].reshape(-1, 64); ytr = ctr.any(-1)[:, 8:].reshape(-1)
    mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-8
    clf = LogisticRegression(max_iter=1000).fit((Xtr - mx) / sx, ytr)
    wc = clf.coef_[0] / sx; bc = clf.intercept_[0] - (mx / sx) @ clf.coef_[0]
    Hte = Hs['trained']['test'][:, 8:-2]; Ate1 = te['actions'][:, 8:-2]; Ate2 = te['actions'][:, 9:-1]
    St = te['states'][:, 8:-2]; cx = cte[:, 8:-1]                   # contact on step t->t+1
    # approaching a wall without contact next step: nearest wall along the axis with larger |velocity toward wall|
    def disp_sign(Hx, a1, a2):
        with torch.no_grad():
            h1 = m.F(C.to_t(Hx), C.to_t(a1)); h2 = m.F(h1, C.to_t(a2)); return (m.dec(h2) - m.dec(h1)).numpy()
    Hf = Hte.reshape(-1, 64); a1 = Ate1.reshape(-1, 2); a2 = Ate2.reshape(-1, 2); Sf = St.reshape(-1, 5); cf_ = cx.reshape(-1, 2)
    toward = np.stack([np.where(Sf[:, 2] > 0, Sf[:, 2] > 0.1, Sf[:, 2] < -0.1) & (np.minimum(Sf[:, 0], 1 - Sf[:, 0]) < 0.15),
                       np.where(Sf[:, 3] > 0, Sf[:, 3] > 0.1, Sf[:, 3] < -0.1) & (np.minimum(Sf[:, 1], 1 - Sf[:, 1]) < 0.15)], 1)
    logit = Hf @ wc + bc
    for label, sel_fn, target in [('induce_contact_on_noncontact_approach', lambda ax: toward[:, ax] & ~cf_.any(1), 4.0),
                                  ('remove_contact_on_true_contact', lambda ax: cf_[:, ax], -4.0)]:
        res = {}
        for ax, nm in [(0, 'x'), (1, 'y')]:
            sel = np.where(sel_fn(ax))[0]
            if len(sel) > 1500: sel = rng.choice(sel, 1500, replace=False)
            Hs_ = Hf[sel]; vdir = np.sign(Sf[sel, 2 + ax])            # direction of motion before step t (toward wall)
            e = ((target - logit[sel]) / (wc @ wc))[:, None] * wc[None]
            rnd = rng.normal(size=e.shape); rnd *= (np.linalg.norm(e, axis=1) / np.linalg.norm(rnd, axis=1))[:, None]
            d_base = disp_sign(Hs_, a1[sel], a2[sel])[:, ax]; d_edit = disp_sign(Hs_ + e, a1[sel], a2[sel])[:, ax]; d_rnd = disp_sign(Hs_ + rnd, a1[sel], a2[sel])[:, ax]
            refl = lambda d: (np.sign(d) == -vdir).astype(float)         # predicted motion away from wall after step = reflection
            res[nm] = dict(n=int(len(sel)), refl_frac_base=float(refl(d_base).mean()), refl_frac_edit=float(refl(d_edit).mean()),
                           refl_frac_random=float(refl(d_rnd).mean()), support_edit=support(Hs_ + e), edit_norm_mean=float(np.linalg.norm(e, axis=1).mean()))
            ids = np.arange(len(sel))
            lo, hi = boot_ci(lambda w: np.array([(w * (refl(d_edit) - refl(d_base))).sum() / w.sum(), (w * (refl(d_rnd) - refl(d_base))).sum() / w.sum()]), ids, rng)
            res[nm]['edit_minus_base_ci95'] = [float(lo[0]), float(hi[0])]; res[nm]['random_minus_base_ci95'] = [float(lo[1]), float(hi[1])]
        r10[label] = res
    R['A10_contact_edit'] = r10; timing['A10contact'] = time.time() - t; print('A10 contact', flush=True)

    timing['total'] = time.time() - t_start; R['timing_s'] = timing
    pickle.dump(R, open(f'{OUT}/rev2_seed{seed}.pkl', 'wb'))
    print('done', timing, flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
