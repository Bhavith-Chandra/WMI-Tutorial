"""B7 cost measurements for techniques not timed elsewhere (seed 0 only; these runs exist to measure cost, but
their numbers are reported too): probes with controls (visible regime, episode-split CV), joint edits with
whitening + support filter + per-k agreement, and one DAS fit (velocity, v4 recipe). Writes out/cost_extra.json."""
import numpy as np, torch
import ctx as X
from wmi_audit import probes as PR, edits as ED, das as DS, pushball as PB

D = X.data(); tr, te = X.train_sub(), D['test']; S = te['states']; N = len(S)
seed = 0; rng = np.random.default_rng(12000)
m, tw = X.model(seed), X.model(seed, 'untrained')
Htr, Hte = X.encode(m, tr), X.encode(m, te)
R = {}


def lagwin(d, L, actions):
    o = np.concatenate([d['obs'], d['mask'][..., None]], -1); feats = []
    for l in range(L):
        feats.append(np.concatenate([np.zeros_like(o[:, :l]), o[:, :o.shape[1] - l]], 1))
        if actions and l > 0:
            a = d['actions']; feats.append(np.concatenate([np.zeros_like(a[:, :l]), a[:, :a.shape[1] - l]], 1))
    return np.concatenate(feats, -1)


# ---- probes with controls (visible regime) ----
with X.timer('probes_with_controls', episodes=X.NTR + N, feature_sets=4, bootstrap=200):
    Ttr, Tte = X.encode(tw, tr), X.encode(tw, te)
    vis = lambda d: ((d['mask'] < .5) & (np.roll(d['mask'], 1, 1) < .5) & (np.arange(64)[None] >= 8)).astype(float)
    feats = {'trained': (Htr, Hte), 'untrained_twin': (Ttr, Tte), 'last_two_obs': (lagwin(tr, 2, False), lagwin(te, 2, False)),
             'lag8_obs_act': (lagwin(tr, 8, True), lagwin(te, 8, True))}
    out = PR.probe_with_controls(feats, tr['states'], S, vis(tr), vis(te), rng=rng, B=200)
R['probes_visible'] = {k: v for k, v in out.items() if k != 'probe'}
print('probes', out['r2'], out['margin'], out['binding_control'], flush=True)

# ---- joint edits: whitened, per-sample random control, support filter, per-k agreement (u + 0.3) ----
with X.timer('joint_edits', episodes=N, horizon=X.KT, conditions=3):
    p = PR.RidgeProbe().fit(Htr, tr['states'], X.tmask(tr)); Sigma = np.cov(X.flat(Htr).T)
    sf = ED.SupportFilter().fit(X.flat(Htr), rng)
    h0, s0, acts = Hte[:, X.T0], S[:, X.T0], te['actions'][:, X.T0:X.T0 + X.KT]
    base = X.dec(m, X.imag(m, h0, acts)); wb, _ = PB.rollout_np(s0, acts)
    se = s0.copy(); se[:, 2] += 0.3; we, _ = PB.rollout_np(se, acts); dpw = we[..., :2] - wb[..., :2]
    res = {}
    for metric, Sg in [('mahalanobis', Sigma), ('euclidean', None)]:
        dz = np.repeat(ED.joint_edit_direction(p.W, np.array([0, 0, 0.3, 0, 0]), Sg), N, 0)
        rc = ED.random_control(dz, rng, Sg)
        for nm, z in [('edit', h0 + dz), ('random', h0 + rc)]:
            ok = sf(z); dpm = X.dec(m, X.imag(m, z, acts)) - base
            ag = ED.agreement_by_k(dpm[ok], dpw[ok], X.TAU)
            res[f'{metric}/{nm}'] = dict(in_support_frac=float(ok.mean()), agreement_k1=ag['agreement'][0], agreement_k8=ag['agreement'][7],
                                         slope_k1=ag['slope'][0], slope_k8=ag['slope'][7], informative_frac_k1=ag['informative_frac'][0],
                                         edit_norm=float(np.linalg.norm(z - h0, axis=1).mean()), edit_mahal=float(ED.mahalanobis_norm(z - h0, Sigma).mean()))
    res['support_filter_real_flag_rate'] = float(1 - sf(X.flat(Hte)[:5000]).mean()); res['support_n_components'] = sf.n_comp
R['joint_edits_u+0.3'] = res
print('edits', res, flush=True)

# ---- DAS: velocity, 1 restart, v4 recipe (4000 train pairs, 400 steps, K_train = 7) ----
KTR = 7
def pairs(d, H, n, r):
    b = r.integers(0, len(d['obs']), n); s = r.integers(0, len(d['obs']), n); s = np.where(s == b, (s + 1) % len(d['obs']), s)
    t = r.integers(16, 41, n)
    sb = d['states'][b, t].copy(); sb[:, 2:4] = d['states'][s, t, 2:4]
    a = np.stack([d['actions'][b[i], t[i]:t[i] + X.KT] for i in range(n)])
    ycf, _ = PB.rollout_np(sb, a); yf, _ = PB.rollout_np(d['states'][b, t], a)
    return H[b, t], H[s, t], a, ycf[..., :2], yf[..., :2]
tt = lambda x: torch.as_tensor(x, dtype=torch.float32)
step = lambda z, a: m.F(z, a)
Htr_full = X.encode(m, {k: v for k, v in D['train'].items()})
zb, zs, a, ycf, yf = pairs(D['train'], Htr_full, 4000, np.random.default_rng(1))
for p_ in m.parameters(): p_.requires_grad_(False)
with X.timer('DAS_one_restart', pairs=4000, iters=400, batch=256, K_train=KTR):
    rot, losses = DS.train_das(step, m.dec, tt(zb), tt(zs), tt(a[:, :KTR + 1]), tt(ycf[:, :KTR + 1]), 2, iters=400, lr=5e-3)
zb, zs, a, ycf, yf = pairs(te, Hte, 1500, np.random.default_rng(2))
with X.timer('DAS_eval', pairs=1500, horizon=X.KT):
    ev = DS.iia(step, m.dec, rot, tt(zb), tt(zs), tt(a), tt(ycf), tt(yf), 2, X.TAU)
R['das_velocity_seed0'] = dict(final_loss=losses[-1], iia_inf=ev['iia_inf'], null_inf=ev['null_inf'], factual_inf=ev['factual_inf'], informative_frac=ev['informative_frac'])
print('das', {k: np.round(v[:4], 3) for k, v in ev.items()}, flush=True)
X.save_json(R, 'cost_extra.json')
