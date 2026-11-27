"""v5 B1: planted positive control. The same three-corner friction audit is run on
  original  : the v4 PushBall RSSM (friction not given; known to encode it weakly)
  mu_input  : friction given as an observation channel on visible steps (must be carried through imagination)
  vel_obs   : velocity observed (friction identifiable from consecutive velocities, must be learned)
3 seeds each. Writes out/b1.json.

Pre-declared corner rules (fixed before the planted models were analysed):
  Representation : refit probe on imagined states (k = 8 after t0, no observation carries friction there) beats the
                   strongest of {untrained twin, shuffled labels}; episode-bootstrap CI of the margin > 0 in every seed.
  Intervention   : (a) decision relevance: the friction joint edit (+0.4, Mahalanobis-minimal, x,y,u,w held) changes
                   the plan more often than a per-sample norm-matched random edit (CI of the difference > 0) AND
                   the change of the first action correlates with the true planner's change (CI > 0);
                   (b) graph: edge u<-mu (and w<-mu) passes the v4 rule (mean |response| > 0.02 and above the random
                   control in all 3 seeds) at k = 4 (k = 1 reported too).
                   The corner is positive if (a) holds in every seed and (b) holds.
  Behaviour      : belief diff (no pushes, 40 steps) correlates with true friction, CI > 0 in every seed, slope CI > 0.
"""
import numpy as np, torch
import ctx as X
from wmi_audit import probes as PR, belief_diff as BD, edits as ED, stats as ST, pushball as PB

D = X.data(); TR = D['train']; te = D['test']; S = te['states']; N = len(S)
SIG = X.flat(TR['states'][:X.NTR]).std(0)
VARIANTS = [None, 'mu_input', 'vel_obs']
R = {}


def obs(d, v, split, n=None):
    o = d['obs'] if v is None else PB.planted_obs(d, v, split)
    return o if n is None else o[:n]


def enc(m, d, o):
    with torch.no_grad():
        return m.filter(PB.to_t(o), PB.to_t(d['mask']), PB.to_t(d['actions'])).numpy()


def r2_ci(y, yhat_by_name, groups, rng, trained='trained', B=300):
    names = list(yhat_by_name); uniq, inv = np.unique(groups, return_inverse=True)
    def stat(w):
        ww = w[inv]; sc = {n: ST.weighted_r2(y, yhat_by_name[n], ww)[0] for n in names}
        return np.array([sc[n] for n in names] + [sc[trained] - max(sc[n] for n in names if n != trained)])
    v = stat(np.ones(len(uniq))); lo, hi = ST.episode_bootstrap(stat, len(uniq), rng, B)
    return {n: float(v[i]) for i, n in enumerate(names)} | dict(margin=float(v[-1]), margin_ci95=[float(lo[-1]), float(hi[-1])])


for v in VARIANTS:
    vn = v or 'original'; R[vn] = {}
    tr = {k: x[:X.NTR] for k, x in TR.items()}
    o_tr, o_te = obs(TR, v, 'train', X.NTR), obs(te, v, 'test')
    for seed in X.SEEDS:
        rng = np.random.default_rng(11000 + seed); r = {}
        m, tw = X.model(seed, 'trained', v), X.model(seed, 'untrained', v)
        Htr, Hte = enc(m, tr, o_tr), enc(m, te, o_te); Ttr, Tte = enc(tw, tr, o_tr), enc(tw, te, o_te)
        # ---- quality ----
        with torch.no_grad():
            pr = m.dec(m.F(PB.to_t(Hte[:, 8:-1].reshape(-1, 64)), PB.to_t(te['actions'][:, 8:-1].reshape(-1, 2)))).numpy()
        e = np.linalg.norm(pr - S[:, 9:, :2].reshape(-1, 2), axis=-1); occ = te['mask'][:, 9:].ravel() > .5
        r['one_step_rmse'] = float(np.sqrt((e ** 2).mean())); r['one_step_rmse_occluded'] = float(np.sqrt((e[occ] ** 2).mean()))

        # ---- Representation ----
        with X.timer('B1_representation', episodes=X.NTR + N):
            vis = lambda d: ((d['mask'] < .5) & (np.roll(d['mask'], 1, 1) < .5) & (np.arange(64)[None] >= 8)).astype(float)
            mu_tr = tr['states'][..., 4:5]; mu_te = S[..., 4:5]
            sh_tr = PR.episode_shuffle(mu_tr, np.random.default_rng(1)); sh_te = PR.episode_shuffle(mu_te, np.random.default_rng(2))
            preds = {}
            for nm, (A_, B_, ytr) in {'trained': (Htr, Hte, mu_tr), 'twin': (Ttr, Tte, mu_tr), 'shuffled': (Htr, Hte, sh_tr)}.items():
                p_ = PR.RidgeProbe().fit(A_, ytr, vis(tr)); preds[nm] = p_.predict(B_[vis(te) > 0])
            yv = mu_te[vis(te) > 0]; gv = np.repeat(np.arange(N)[:, None], 64, 1)[vis(te) > 0]
            # the shuffled control is scored against the shuffled test labels
            sc = r2_ci(yv, {'trained': preds['trained'], 'twin': preds['twin']}, gv, rng)
            sc['shuffled'] = float(ST.weighted_r2(sh_te[vis(te) > 0], preds['shuffled'])[0])
            r['rep_encoded_visible'] = sc
            # imagined states, k = 8 (refit on training-episode imagined states from t0 = 16, 24, 32)
            K8 = 8
            def im_states(Hm, mdl, d, t0s):
                return np.stack([X.imag(mdl, Hm[:, t0], d['actions'][:, t0:t0 + K8])[:, -1] for t0 in t0s], 1)
            t0s = [16, 24, 32]; Ytr8 = np.stack([tr['states'][:, t0 + K8, 4:5] for t0 in t0s], 1)
            Ytr8_sh = PR.episode_shuffle(Ytr8, np.random.default_rng(3))
            Itr, Ite = im_states(Htr, m, tr, t0s), im_states(Hte, m, te, [X.T0])
            Jtr, Jte = im_states(Ttr, tw, tr, t0s), im_states(Tte, tw, te, [X.T0])
            ones = np.ones(Itr.shape[:2])
            pt = PR.RidgeProbe().fit(Itr, Ytr8, ones).predict(Ite[:, 0]); pw = PR.RidgeProbe().fit(Jtr, Ytr8, ones).predict(Jte[:, 0])
            ps = PR.RidgeProbe().fit(Itr, Ytr8_sh, ones).predict(Ite[:, 0])
            y8 = S[:, X.T0 + K8, 4:5]
            # shuffled-label control on test: probe trained on shuffled labels, scored on true labels (its R^2 is ~0 or below)
            sc8 = r2_ci(y8, {'trained': pt, 'twin': pw, 'shuffled': ps}, np.arange(N), rng)
            r['rep_imagined_k8'] = sc8
            r['rep_pass'] = bool(sc8['margin_ci95'][0] > 0)

        # ---- Behaviour: belief diff ----
        with X.timer('B1_behaviour', episodes=N, transitions=N * 40):
            t0 = 16; zero = np.zeros((N, 41, 2))
            start = np.where(te['mask'][:, t0:t0 + 1] > .5, S[:, t0, :2], te['obs'][:, t0])
            pos = np.concatenate([start[:, None], X.dec(m, X.imag(m, Hte[:, t0], zero[:, :40]))], 1)
            mu_hat, _ = BD.fit_friction(pos, zero, X.DT); ok = np.isfinite(mu_hat); mt = S[:, 0, 4]
            f = lambda w: np.array([np.cov(mu_hat[ok], mt[ok], aweights=w[ok])[0, 1] / np.sqrt(np.cov(mu_hat[ok], aweights=w[ok]) * np.cov(mt[ok], aweights=w[ok])),
                                    np.polyfit(mt[ok], mu_hat[ok], 1, w=np.sqrt(w[ok]))[0]])
            vb = f(np.ones(N)); lo, hi = ST.episode_bootstrap(f, N, rng, 500)
            r['beh_belief_diff'] = dict(BD.summarize(mu_hat, mt), corr_ci95=[float(lo[0]), float(hi[0])], slope_ci95=[float(lo[1]), float(hi[1])])
            r['beh_pass'] = bool(lo[0] > 0 and lo[1] > 0)

        # ---- Intervention: graph (k = 1 and k = 4) and decision relevance ----
        with X.timer('B1_intervention', episodes=200, candidates=256, horizon=10):
            p5 = PR.RidgeProbe().fit(Htr, tr['states'], X.tmask(tr)); Sigma = np.cov(X.flat(Htr).T)
            # readouts on imagined states at k = 1 and k = 4 (refit, episode-grouped)
            def im_probe(k):
                Xs = np.stack([X.imag(m, Htr[:, t0_], tr['actions'][:, t0_:t0_ + k])[:, -1] for t0_ in t0s], 1)
                Ys = np.stack([tr['states'][:, t0_ + k] for t0_ in t0s], 1)
                return PR.RidgeProbe().fit(Xs, Ys, np.ones(Xs.shape[:2]))
            graph = {}
            for k in [1, 4]:
                pk = im_probe(k)
                idx = np.where(~te['cols'][:, X.T0 + 1:X.T0 + 1 + k].any(1))[0]
                h5, a5, s5 = Hte[idx, X.T0], te['actions'][idx, X.T0:X.T0 + k], S[idx, X.T0]
                ro = lambda hh: X.imag(m, hh, a5)[:, -1] @ pk.W + pk.b
                r0 = ro(h5); sb_, cb = PB.rollout_np(s5, a5)
                dl = 0.5 * SIG[4]; c = np.zeros(5); c[4] = dl
                e_ = ED.joint_edit_direction(p5.W, c, Sigma)[0]
                se = s5.copy(); se[:, 4] += dl; nx, ce = PB.rollout_np(se, a5); keep = ~ce.any(1) & ~cb.any(1)
                dr = ((ro(h5 + e_) - r0) / SIG / 0.5)[keep]; ds = ((nx[:, -1] - sb_[:, -1]) / SIG / 0.5)[keep]
                rc = ED.random_control(np.repeat(e_[None], len(h5), 0), rng, Sigma)
                drr = ((ro(h5 + rc) - r0) / SIG / 0.5)[keep]
                graph[f'k={k}'] = dict(model_abs=np.abs(dr).mean(0), model_signed=dr.mean(0), random_abs=np.abs(drr).mean(0), true_signed=ds.mean(0), true_abs=np.abs(ds).mean(0),
                                       corr_model_true=[float(np.corrcoef(dr[:, j], ds[:, j])[0, 1]) for j in range(5)],
                                       n=int(keep.sum()), edit_norm=float(np.linalg.norm(e_)))
            r['int_graph'] = graph
            # decision relevance (A5 protocol, sigma = 1, case_a.py random stream replayed for identical candidates)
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
            ch0, best0 = plan(h0), plan_true(s0)
            dz = ED.joint_edit_direction(p5.W, np.array([0, 0, 0, 0, 0.4]), Sigma)
            rc = ED.random_control(np.repeat(dz, NE, 0), rng, Sigma)
            ch_e, ch_r = plan(h0 + dz), plan(h0 + rc)
            sE = s0.copy(); sE[:, 4] += 0.4; best_e = plan_true(sE)
            d_e = cand[ii, ch_e, 0] - cand[ii, ch0, 0]; d_r = cand[ii, ch_r, 0] - cand[ii, ch0, 0]; d_t = cand[ii, best_e, 0] - cand[ii, best0, 0]
            def fdr(w):
                ww = np.repeat(w, 2)
                c_ = lambda a, b: np.cov(a.ravel(), b.ravel(), aweights=ww)[0, 1] / np.sqrt(np.cov(a.ravel(), aweights=ww) * np.cov(b.ravel(), aweights=ww) + 1e-30)
                return np.array([np.average(ch_e != ch0, weights=w), np.average(ch_r != ch0, weights=w),
                                 np.average((ch_e != ch0).astype(float) - (ch_r != ch0), weights=w), c_(d_e, d_t), c_(d_r, d_t)])
            vd = fdr(np.ones(NE)); lo, hi = ST.episode_bootstrap(fdr, NE, rng, 500)
            nm_ = ['plan_changed_edit', 'plan_changed_random', 'changed_edit_minus_random', 'corr_da0_edit_vs_true', 'corr_da0_random_vs_true']
            r['int_decision'] = {n: dict(value=float(vd[i]), ci95=[float(lo[i]), float(hi[i])]) for i, n in enumerate(nm_)}
            r['int_decision']['true_planner_changed'] = float((best_e != best0).mean())
            r['int_decision_pass'] = bool(lo[2] > 0 and lo[3] > 0)
        R[vn][seed] = r
        print(vn, seed, 'rmse', round(r['one_step_rmse'], 4), 'rep8', {k: (round(x, 3) if isinstance(x, float) else x) for k, x in sc8.items()},
              'beh', round(r['beh_belief_diff']['corr'], 3), r['beh_belief_diff']['corr_ci95'], 'slope', round(r['beh_belief_diff']['slope'], 3),
              'dec', {k: round(x['value'], 3) for k, x in r['int_decision'].items() if isinstance(x, dict)},
              'graph u<-mu k4', np.round(graph['k=4']['model_abs'][2], 3), np.round(graph['k=4']['random_abs'][2], 3), np.round(graph['k=4']['true_abs'][2], 3), 'corr', np.round(graph['k=4']['corr_model_true'][2], 3), flush=True)

    # corner verdicts over seeds
    G = {k: (np.array([R[vn][s]['int_graph'][k]['model_abs'] for s in X.SEEDS]), np.array([R[vn][s]['int_graph'][k]['random_abs'] for s in X.SEEDS])) for k in ['k=1', 'k=4']}
    edge = {k: {var: bool(a.mean(0)[j] > 0.02 and (a[:, j] > b[:, j]).all()) for var, j in [('u<-mu', 2), ('w<-mu', 3)]} for k, (a, b) in G.items()}
    R[vn]['verdict'] = dict(representation=all(R[vn][s]['rep_pass'] for s in X.SEEDS),
                            behaviour=all(R[vn][s]['beh_pass'] for s in X.SEEDS),
                            intervention_decision=all(R[vn][s]['int_decision_pass'] for s in X.SEEDS),
                            intervention_graph_edges=edge,
                            intervention=all(R[vn][s]['int_decision_pass'] for s in X.SEEDS) and edge['k=4']['u<-mu'] and edge['k=4']['w<-mu'])
    def agg(get):
        vals = np.array([get(R[vn][s]) for s in X.SEEDS], float); m_, lo, hi = ST.seed_ci(vals)
        return dict(mean=m_, seed_ci95=[lo, hi], per_seed=vals)
    R[vn]['summary'] = dict(
        one_step_rmse=agg(lambda r: r['one_step_rmse']), one_step_rmse_occluded=agg(lambda r: r['one_step_rmse_occluded']),
        rep_encoded_r2_trained=agg(lambda r: r['rep_encoded_visible']['trained']), rep_encoded_r2_twin=agg(lambda r: r['rep_encoded_visible']['twin']),
        rep_encoded_margin=agg(lambda r: r['rep_encoded_visible']['margin']),
        rep_k8_r2_trained=agg(lambda r: r['rep_imagined_k8']['trained']), rep_k8_r2_twin=agg(lambda r: r['rep_imagined_k8']['twin']),
        rep_k8_r2_shuffled=agg(lambda r: r['rep_imagined_k8']['shuffled']), rep_k8_margin=agg(lambda r: r['rep_imagined_k8']['margin']),
        beh_corr=agg(lambda r: r['beh_belief_diff']['corr']), beh_slope=agg(lambda r: r['beh_belief_diff']['slope']), beh_mean=agg(lambda r: r['beh_belief_diff']['mean']),
        dec_changed_edit=agg(lambda r: r['int_decision']['plan_changed_edit']['value']), dec_changed_random=agg(lambda r: r['int_decision']['plan_changed_random']['value']),
        dec_corr_edit_true=agg(lambda r: r['int_decision']['corr_da0_edit_vs_true']['value']),
        dec_true_planner_changed=agg(lambda r: r['int_decision']['true_planner_changed']),
        graph_k4_u_mu_model=agg(lambda r: r['int_graph']['k=4']['model_abs'][2]), graph_k4_u_mu_random=agg(lambda r: r['int_graph']['k=4']['random_abs'][2]),
        graph_k4_u_mu_true_abs=agg(lambda r: r['int_graph']['k=4']['true_abs'][2]), graph_k4_u_mu_corr_model_true=agg(lambda r: r['int_graph']['k=4']['corr_model_true'][2]),
        graph_k1_u_mu_model=agg(lambda r: r['int_graph']['k=1']['model_abs'][2]), graph_k1_u_mu_random=agg(lambda r: r['int_graph']['k=1']['random_abs'][2]),
        graph_k1_u_mu_true_abs=agg(lambda r: r['int_graph']['k=1']['true_abs'][2]))
    print(vn, 'VERDICT', R[vn]['verdict'], flush=True)
X.save_json(R, 'b1.json')
