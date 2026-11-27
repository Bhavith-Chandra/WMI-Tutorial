"""T1-T6 re-run with the tested package, on the saved v4 PushBall models (seeds 0-2), plus B3 (nulls for the
friction controllability) inside T3. Writes out/t1_t6.json.

Differences from v4 code (deliberate bug fixes; numbers can move slightly):
  * probes: penalty chosen by GroupKFold over episodes (v4: random 20% row split);
  * T1: wall mask on velocity pairs including the start position (v4: positions j+1, j+2 only);
  * T5: joint edits in the Mahalanobis (whitened) metric and random controls with per-sample Mahalanobis norm
        (v4: Euclidean, unwhitened); a Euclidean (v4-style) column is kept for comparison;
  * T4: absolute and squared shares are both reported; mu leak explained by position/velocity surprise.
"""
import numpy as np, torch
from scipy.stats import spearmanr
import ctx as X
from wmi_audit import probes as PR, belief_diff as BD, gramian as GR, edits as ED, metamorphic as MM, surprise as SU, \
    disagreement as DG, stats as ST, pushball as PB

D = X.data(); tr, te, ho = X.train_sub(), D['test'], D['heldout']
S = te['states']; SIG = X.flat(tr['states']).std(0)
R = {s: {} for s in X.SEEDS}; store = {}


def imagined_probe(m, H, d, t0s=(16, 24, 32), K=X.KT, kind='pooled'):
    """Probe fitted on imagined states of training episodes (episode-grouped penalty)."""
    Xs, Ys, G = [], [], []
    for t0 in t0s:
        him = X.imag(m, H[:, t0], d['actions'][:, t0:t0 + K])
        if kind == 'k1': him = him[:, :1]
        Xs.append(him); Ys.append(d['states'][:, t0 + 1:t0 + 1 + him.shape[1]])
    Xa = np.concatenate([x.reshape(len(x), -1, x.shape[-1]) for x in Xs], 1)   # (N, T', d) grouped by episode
    Ya = np.concatenate(Ys, 1)
    return PR.RidgeProbe().fit(Xa, Ya, np.ones(Xa.shape[:2]))


for seed in X.SEEDS:
    rng = np.random.default_rng(7000 + seed)
    m = X.model(seed); tw = X.model(seed, 'untrained')
    with X.timer('encode', episodes=len(tr['obs']) + 2 * len(te['obs']), steps=64):
        Htr, Hte, Hho = X.encode(m, tr), X.encode(m, te), X.encode(m, ho)
    with X.timer('probes_fit', episodes=X.NTR):
        p = PR.RidgeProbe().fit(Htr, tr['states'], X.tmask(tr))
    with X.timer('imagined_probe_fit', episodes=X.NTR, transitions=X.NTR * 3 * X.KT):
        p_im = imagined_probe(m, Htr, tr); p_k1 = imagined_probe(m, Htr, tr, kind='k1')
    store[('H', seed)] = Hte

    # ---------------- T1 belief diff ----------------
    t1 = {}
    with X.timer('T1_belief_diff', episodes=1200, transitions=1200 * 40 * 2):
        for split, d, H in [('test', te, Hte), ('heldout', ho, Hho)]:
            acts = d['actions'][:, 16:57]
            start = np.where(d['mask'][:, 16:17] > .5, d['states'][:, 16, :2], d['obs'][:, 16])
            res = {}
            for name, A_ in [('null_actions', np.zeros_like(acts)), ('logged_actions', acts)]:
                pos = np.concatenate([start[:, None], X.dec(m, X.imag(m, H[:, 16], A_[:, :40]))], 1)
                mu_hat, _ = BD.fit_friction(pos, A_, X.DT)
                tru, _ = PB.rollout_np(d['states'][:, 16], A_[:, :40])
                mu_chk, _ = BD.fit_friction(np.concatenate([d['states'][:, 16:17, :2], tru[..., :2]], 1), A_, X.DT)
                mu_t = d['states'][:, 0, 4]
                res[name] = dict(**BD.summarize(mu_hat, mu_t), estimator_check_mae=float(np.nanmean(np.abs(mu_chk - mu_t))))
                store[('T1', seed, split, name)] = (mu_t, mu_hat)
            t1[split] = res
        for name in ['null_actions', 'logged_actions']:
            mt = np.concatenate([store[('T1', seed, s, name)][0] for s in ['test', 'heldout']])
            mh = np.concatenate([store[('T1', seed, s, name)][1] for s in ['test', 'heldout']]); ok = np.isfinite(mh)
            t1['pooled_' + name] = dict(corr=float(np.corrcoef(mt[ok], mh[ok])[0, 1]), slope=float(np.polyfit(mt[ok], mh[ok], 1)[0]),
                                        spearman=float(spearmanr(mt[ok], mh[ok])[0]))
    R[seed]['T1'] = t1; print(seed, 'T1', t1['pooled_null_actions'], flush=True)

    # ---------------- T2 metamorphic ----------------
    acts = te['actions'][:, X.T0:X.T0 + X.KT]
    with X.timer('T2_metamorphic', episodes=600, transitions=600 * 16 * 5, encodes=600 * 4):
        pred = lambda inp: X.dec(m, X.imag(m, X.encode(m, inp)[:, X.T0], inp['actions'][:, X.T0:X.T0 + X.KT]))
        def resample(d, r):
            d2 = dict(d); d2['obs'] = np.where(d['mask'][..., None] > .5, 0, d['states'][..., :2] + r.normal(0, PB.OBS_NOISE, d['obs'].shape)); return d2
        floor = MM.noise_floor(pred, te, resample, rng)
        def mirror(d):
            d2 = dict(d); o = d['obs'].copy(); o[..., 0] = np.where(d['mask'] > .5, 0, 1 - o[..., 0]); a = d['actions'].copy(); a[..., 0] *= -1
            d2['obs'], d2['actions'] = o, a; return d2
        def unmirror(P):
            P = P.copy(); P[..., 0] = 1 - P[..., 0]; return P
        v_mir, base = MM.violation(pred, te, mirror, unmirror)
        # composition: feed own decoded predictions back as observations through the posterior step
        h = PB.to_t(Hte[:, X.T0]); cl = []
        with torch.no_grad():
            for k in range(X.KT):
                pk = m.dec(m.F(h, PB.to_t(acts[:, k]))); cl.append(pk.numpy())
                h = m.gru(torch.cat([m.embed(pk, torch.zeros(len(pk))), PB.to_t(acts[:, k])], -1), h)
        v_comp = np.linalg.norm(np.stack(cl, 1) - base, axis=-1)
        fut, _ = PB.rollout_np(S[:, X.T0], acts); true_err = np.linalg.norm(base - fut[..., :2], axis=-1)
    t2 = {}
    for nm, v in [('noise_floor', floor), ('mirror', v_mir), ('composition', v_comp), ('true_error', true_err)]:
        t2[nm] = dict(by_k=v.mean(0), k16_ci95=ST.bootstrap_mean(v[:, 15], rng)[1:])
    diff = v_mir[:, 15] - 2 * floor[:, 15]
    t2['mirror_minus_2floor_k16'] = ST.bootstrap_mean(diff, rng)
    t2['composition_minus_2floor_k16'] = ST.bootstrap_mean(v_comp[:, 15] - 2 * floor[:, 15], rng)
    R[seed]['T2'] = t2; store[('T2', seed)] = dict(base=base, true_err=true_err, mirror=v_mir, comp=v_comp, floor=floor)
    print(seed, 'T2 mirror16', t2['mirror']['by_k'][15], 'floor16', t2['noise_floor']['by_k'][15], flush=True)

    # ---------------- T3 controllability + B3 nulls ----------------
    KC, NC = 8, 200
    idx = np.where(~te['cols'][:, X.T0 + 1:X.T0 + 1 + KC].any(1))[0][:NC]
    z0 = PB.to_t(Hte[idx, X.T0]); a0 = PB.to_t(acts[idx, :KC])

    def gram_for(model, W, b, z0_=z0, a0_=a0):
        Wt, bt = PB.to_t(W), PB.to_t(b)
        J, G = GR.readout_gramian(lambda z, a: model.F(z[None], a[None])[0], lambda z: z @ Wt + bt, z0_, a0_)
        return J, G
    with X.timer('T3_gramian', starts=NC, horizon=KC):
        J, G = gram_for(m, p_im.W, p_im.b)
    Gn = G / np.outer(SIG, SIG)
    sim_final = lambda s0, a: PB.rollout_np(s0, a)[0][:, -1]
    Jt, Gt = GR.fd_gramian(sim_final, S[idx, X.T0], acts[idx, :KC], scale=SIG)
    dg = GR.per_start_diag(J, SIG)                                      # (n, 5)
    t3 = dict(n=int(len(idx)), model_diag=np.diag(Gn), true_diag=np.diag(Gt), model_eig=np.sort(np.linalg.eigvalsh(Gn))[::-1],
              true_eig=np.sort(np.linalg.eigvalsh(Gt))[::-1], mu_diag_boot=ST.bootstrap_mean(dg[:, 4], rng),
              mu_over_u=float(Gn[4, 4] / Gn[2, 2]), probe_r2_imagined_mu=None)
    # B3 nulls (all normalised by the same SIG_mu):
    with X.timer('B3_controllability_nulls', starts=NC, horizon=KC, null_probes=20 + 50 + 1):
        # (i) untrained twin: its own imagined-state probe, its own transition
        Htw = X.encode(tw, tr); p_tw = imagined_probe(tw, Htw, tr)
        Htw_te = X.encode(tw, te)
        Jtw, _ = gram_for(tw, p_tw.W, p_tw.b, PB.to_t(Htw_te[idx, X.T0]))
        # (ii) shuffled friction labels (episode-level permutation), refit mu column of the imagined probe
        sh = []
        for r_ in range(20):
            rr = np.random.default_rng(100 + r_); perm = rr.permutation(X.NTR)
            trs = dict(tr); st_ = tr['states'].copy(); st_[..., 4] = tr['states'][perm][..., 4]; trs['states'] = st_
            ps = imagined_probe(m, Htr, {**trs, 'states': trs['states'][..., 4:5]})
            Js, _ = gram_for(m, ps.W, ps.b); sh.append(GR.per_start_diag(Js)[:, 0].mean() / SIG[4] ** 2)
        # (iii) random readout directions with the mu probe's weight norm (any latent push moves any readout)
        wn = np.linalg.norm(p_im.W[:, 4]); rd = []
        Wr = rng.normal(size=(64, 50)); Wr *= wn / np.linalg.norm(Wr, axis=0)
        Jr, _ = gram_for(m, Wr, np.zeros(50)); rd = (GR.per_start_diag(Jr).mean(0) / SIG[4] ** 2)
        # (iv) shuffled actions: same states, actions of other episodes as the linearisation point
        a_sh = PB.to_t(acts[np.random.default_rng(5).permutation(idx), :KC])
        Jsa, Gsa = gram_for(m, p_im.W, p_im.b, z0, a_sh)
    # probe quality on imagined test states, for context
    him_te = X.imag(m, Hte[:, X.T0], acts)
    t3['probe_r2_imagined_test'] = ST.weighted_r2(S[:, X.T0 + 1:X.T0 + 17].reshape(-1, 5), him_te.reshape(-1, 64) @ p_im.W + p_im.b)
    t3['B3'] = dict(trained=float(Gn[4, 4]), untrained_twin=float(GR.per_start_diag(Jtw, SIG)[:, 4].mean()),
                    untrained_twin_mu_over_u=float(GR.per_start_diag(Jtw, SIG)[:, 4].mean() / GR.per_start_diag(Jtw, SIG)[:, 2].mean()),
                    shuffled_labels=dict(values=sh, mean=float(np.mean(sh)), q95=float(np.quantile(sh, 0.95)), max=float(np.max(sh))),
                    random_direction_matched_norm=dict(mean=float(rd.mean()), q95=float(np.quantile(rd, 0.95)), frac_ge_trained=float((rd >= Gn[4, 4]).mean())),
                    shuffled_actions=float(GR.per_start_diag(Jsa, SIG)[:, 4].mean()),
                    mu_probe_weight_norm=float(wn), shuffled_probe_weight_norm_note='shuffled-label probes are shrunk by ridge; see random-direction null for a norm-matched comparison')
    R[seed]['T3'] = t3; print(seed, 'T3/B3', {k: v for k, v in t3['B3'].items() if k != 'shuffled_labels'}, np.mean(sh), flush=True)

    # ---------------- T4 surprise decomposition ----------------
    with X.timer('T4_surprise', episodes=X.NTR + 600):
        with torch.no_grad():
            Hp_tr = m.F(PB.to_t(Htr[:, :-1].reshape(-1, 64)), PB.to_t(tr['actions'][:, :-1].reshape(-1, 2))).numpy().reshape(X.NTR, -1, 64)
            Hp = m.F(PB.to_t(Hte[:, :-1].reshape(-1, 64)), PB.to_t(te['actions'][:, :-1].reshape(-1, 2))).numpy().reshape(600, -1, 64)
        Xj = np.concatenate([Htr[:, 8:], Hp_tr[:, 7:]], 1); Yj = np.concatenate([tr['states'][:, 8:], tr['states'][:, 8:]], 1)
        pj = PR.RidgeProbe().fit(Xj, Yj, np.ones(Xj.shape[:2]))
        post, prior = Hte[:, 1:] @ pj.W + pj.b, Hp @ pj.W + pj.b
        sur = SU.surprise(post, prior, SIG); signed = (post - prior) / SIG
        perr = np.abs(prior - S[:, 1:]) / SIG
        mk, mkp, col = te['mask'][:, 1:], te['mask'][:, :-1], te['cols'][:, 1:]
        tt = np.arange(1, 64)[None].repeat(600, 0) >= 8
        cats = {'visible_no_contact': (mk < .5) & (mkp < .5) & ~col & tt, 'wall_contact_visible': (mk < .5) & col & tt,
                'occlusion_exit': (mk < .5) & (mkp > .5) & tt}
    t4 = dict(joint_probe_r2_prior=ST.weighted_r2(S[:, 8:].reshape(-1, 5), Hp[:, 7:].reshape(-1, 64) @ pj.W + pj.b))
    for c, sel in cats.items():
        t4[c] = dict(n=int(sel.sum()), **SU.shares(sur[sel]), spearman_vs_prior_error=[float(spearmanr(sur[sel][:, j], perr[sel][:, j])[0]) for j in range(5)],
                     mu_leak_r2=SU.leak_explained(signed[sel])[4])
    R[seed]['T4'] = t4; print(seed, 'T4', t4['visible_no_contact']['abs_share'], flush=True)

    # ---------------- T5 interventional graph (whitened joint edits) ----------------
    with X.timer('T5_graph', states=600, edits=5 * 3):
        idx5 = np.where(~te['cols'][:, X.T0 + 1])[0]
        h5, a5, s5 = Hte[idx5, X.T0], te['actions'][idx5, X.T0], S[idx5, X.T0]
        Sigma = np.cov(X.flat(Htr).T)
        step_ro = lambda hh: X.imag(m, hh, a5[:, None])[:, 0] @ p_k1.W + p_k1.b
        r0 = step_ro(h5); sb_, _ = PB.step_np(s5, a5)
        out5 = {}
        for metric, Sg in [('mahalanobis', Sigma), ('euclidean_v4', None)]:
            Gm, Gt5, Gr, Gabs = (np.zeros((5, 5)) for _ in range(4))
            for i in range(5):
                dl = 0.5 * SIG[i]; c = np.zeros(5); c[i] = dl
                e = ED.joint_edit_direction(p.W, c, Sg)[0]
                s_e = s5.copy(); s_e[:, i] += dl
                nx, ce = PB.step_np(s_e, a5); keep = ~ce & (s_e[:, 0] > 0) & (s_e[:, 0] < 1) & (s_e[:, 1] > 0) & (s_e[:, 1] < 1)
                dr = ((step_ro(h5 + e) - r0) / SIG / 0.5)[keep]; ds = ((nx - sb_) / SIG / 0.5)[keep]
                rc = ED.random_control(np.repeat(e[None], len(h5), 0), rng, Sg)
                Gr[:, i] = np.abs(((step_ro(h5 + rc) - r0) / SIG / 0.5)[keep]).mean(0)
                Gm[:, i], Gabs[:, i], Gt5[:, i] = dr.mean(0), np.abs(dr).mean(0), ds.mean(0)
            out5[metric] = dict(model=Gm, model_abs=Gabs, true=Gt5, random_abs=Gr)
    R[seed]['T5'] = out5; print(seed, 'T5 u<-mu', out5['mahalanobis']['model_abs'][2, 4], 'rand', out5['mahalanobis']['random_abs'][2, 4], flush=True)

# ---------------- T6 cross-seed disagreement ----------------
with X.timer('T6_cross_seed', seeds=3, episodes=600):
    B = np.stack([store[('T2', s)]['base'] for s in X.SEEDS])
    dis = DG.pairwise_disagreement(B)
    fut, _ = PB.rollout_np(S[:, X.T0], te['actions'][:, X.T0:X.T0 + X.KT])
    ens_err = np.linalg.norm(B.mean(0) - fut[..., :2], axis=-1)
t6 = dict(disagreement_by_k=dis.mean(0), ensemble_error_by_k=ens_err.mean(0),
          single_seed_error_by_k=np.mean([store[('T2', s)]['true_err'] for s in X.SEEDS], 0).mean(0), detectors={})
for s in X.SEEDS:
    d = store[('T2', s)]; e = d['true_err'].mean(1)
    for nm, v in [('cross_seed_disagreement', dis.mean(1)), ('mirror', d['mirror'].mean(1)), ('composition', d['comp'].mean(1)), ('noise_resample', d['floor'].mean(1))]:
        t6['detectors'].setdefault(nm, []).append(DG.detector_report(v, e))
R['T6'] = t6

# ---------------- aggregate over seeds ----------------
def agg(get):
    vals = np.array([get(R[s]) for s in X.SEEDS], float); m_, lo, hi = ST.seed_ci(vals)
    return dict(mean=m_, seed_ci95=[lo, hi], per_seed=vals)

summary = dict(
    T1_pooled_null_corr=agg(lambda r: r['T1']['pooled_null_actions']['corr']),
    T1_pooled_null_slope=agg(lambda r: r['T1']['pooled_null_actions']['slope']),
    T1_heldin_null_corr=agg(lambda r: r['T1']['test']['null_actions']['corr']),
    T1_null_mean_test=agg(lambda r: r['T1']['test']['null_actions']['mean']), T1_null_mean_heldout=agg(lambda r: r['T1']['heldout']['null_actions']['mean']),
    T1_null_median_test=agg(lambda r: r['T1']['test']['null_actions']['median']), T1_null_median_heldout=agg(lambda r: r['T1']['heldout']['null_actions']['median']),
    T1_logged_mean_test=agg(lambda r: r['T1']['test']['logged_actions']['mean']), T1_logged_median_test=agg(lambda r: r['T1']['test']['logged_actions']['median']),
    T2_mirror_k16=agg(lambda r: r['T2']['mirror']['by_k'][15]), T2_floor_k16=agg(lambda r: r['T2']['noise_floor']['by_k'][15]),
    T2_composition_k16=agg(lambda r: r['T2']['composition']['by_k'][15]), T2_true_error_k16=agg(lambda r: r['T2']['true_error']['by_k'][15]),
    T2_mirror_minus_2floor_k16=agg(lambda r: r['T2']['mirror_minus_2floor_k16'][0]),
    T2_composition_minus_2floor_k16=agg(lambda r: r['T2']['composition_minus_2floor_k16'][0]),
    T3_model_diag=agg(lambda r: r['T3']['model_diag']), T3_true_diag=agg(lambda r: r['T3']['true_diag']),
    T3_mu_over_u=agg(lambda r: r['T3']['mu_over_u']),
    B3_trained_mu_diag=agg(lambda r: r['T3']['B3']['trained']), B3_twin_mu_diag=agg(lambda r: r['T3']['B3']['untrained_twin']),
    B3_twin_mu_over_u=agg(lambda r: r['T3']['B3']['untrained_twin_mu_over_u']),
    B3_shuffled_label_mean=agg(lambda r: r['T3']['B3']['shuffled_labels']['mean']), B3_shuffled_label_q95=agg(lambda r: r['T3']['B3']['shuffled_labels']['q95']),
    B3_random_dir_mean=agg(lambda r: r['T3']['B3']['random_direction_matched_norm']['mean']),
    B3_random_dir_q95=agg(lambda r: r['T3']['B3']['random_direction_matched_norm']['q95']),
    B3_random_dir_frac_ge_trained=agg(lambda r: r['T3']['B3']['random_direction_matched_norm']['frac_ge_trained']),
    B3_shuffled_actions=agg(lambda r: r['T3']['B3']['shuffled_actions']),
    T4_abs_share_visible=agg(lambda r: r['T4']['visible_no_contact']['abs_share']), T4_sq_share_visible=agg(lambda r: r['T4']['visible_no_contact']['sq_share']),
    T4_mu_leak_r2_visible=agg(lambda r: r['T4']['visible_no_contact']['mu_leak_r2']),
    T4_mu_spearman_vs_error_visible=agg(lambda r: r['T4']['visible_no_contact']['spearman_vs_prior_error'][4]),
    T5_model_abs_mahal=agg(lambda r: r['T5']['mahalanobis']['model_abs']), T5_random_abs_mahal=agg(lambda r: r['T5']['mahalanobis']['random_abs']),
    T5_model_abs_eucl=agg(lambda r: r['T5']['euclidean_v4']['model_abs']), T5_random_abs_eucl=agg(lambda r: r['T5']['euclidean_v4']['random_abs']),
    T5_true=agg(lambda r: r['T5']['mahalanobis']['true']),
    T6_auroc=dict((k, agg_v) for k, agg_v in ((k, dict(mean=float(np.mean([x['auroc'] for x in v])), range=[float(min(x['auroc'] for x in v)), float(max(x['auroc'] for x in v))],
                                                                tpr_at_fpr_0_05_mean=float(np.mean([x['tpr_at_fpr_0.05'] for x in v])))) for k, v in t6['detectors'].items())),
)
# T5 edge rule (v4): mean |response| > 0.02 and above the random control in all 3 seeds
for metric in ['mahalanobis', 'euclidean_v4']:
    ab = np.array([R[s]['T5'][metric]['model_abs'] for s in X.SEEDS]); rd = np.array([R[s]['T5'][metric]['random_abs'] for s in X.SEEDS])
    edges = (ab.mean(0) > 0.02) & (ab > rd).all(0); np.fill_diagonal(edges, False)
    summary[f'T5_edges_{metric}'] = [[X_ for X_ in [f'{["x","y","u","w","mu"][j]}<-{["x","y","u","w","mu"][i]}']] for j in range(5) for i in range(5) if edges[j, i]]
X.save_json(dict(per_seed=R, summary=summary), 't1_t6.json')
print('summary', {k: (v['mean'] if isinstance(v, dict) and 'mean' in v else v) for k, v in summary.items()})
