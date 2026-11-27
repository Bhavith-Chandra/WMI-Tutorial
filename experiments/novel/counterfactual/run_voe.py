"""Action-explained violation of expectation on PushBall, with lawful twins and graded violations.
Families (each with a lawful twin that has IDENTICAL observations; only the action log differs):
  inertia   : unexplained y-velocity kick eps at visible step T0      | twin: a_y(T0) += eps/h
  occluder  : y-displacement eps while the ball is behind the occluder | twin: a_y(te-1) += eps/h^2, a_y(te) -= d eps/h^2
  friction  : mu -> mu + eps from T0 on                               | twin: a(t) -= eps * u(t)  for t >= T0
Surprise S = sum over post-event window of per-step prediction cost on steps visible in all variants:
  RSSM: ||o_t - dec(F(h_{t-1}, a_{t-1}))||^2 ; ideal observer / planted KFs: -log p(o_t | o_<t, a_<t) (Kalman, true mu).
Planted controls: KF with action gain beta in {0.86, 0.5, 0} (theory: excess on the twin scales as (1-beta)^2).
Writes out/novel_counterfactual_parts/voe.json"""
import sys, json
import numpy as np, torch
import pb
from pb import C, A, CC
from revision1 import kf_run

te = pb.load_data()['test']; ST, ACT = te['states'], te['actions']; N, T = ACT.shape[:2]; h = C.DT; T0 = pb.T0
rng = np.random.default_rng(321); NOISE = rng.normal(0, C.OBS_NOISE, (N, T, 2))
K_WIN = dict(inertia=8, occluder=8, friction=16)
EPS = dict(inertia=[0.025, 0.05, 0.1, 0.2, 0.3], occluder=[0.005, 0.01, 0.02, 0.03], friction=[0.25, 0.5, 1.0, 1.5])


def simulate(s0, acts, t_start, mu_add=None, vkick=None, pkick=None):
    """Re-simulate from s0 = state at t_start with actions acts (N,T,2). mu_add (N,) added to mu for t >= t_start;
    vkick[t] (N,2) added to the velocity update of step t -> t+1; pkick[t] (N,2) added to position after the step
    into t+1. Returns states (N,T,5) (copy of ST before t_start) and collision flags (N,T)."""
    S = ST.copy(); S[:, t_start] = s0; cols = np.zeros((N, T), bool)
    for t in range(t_start, T - 1):
        s = S[:, t].copy()
        mu = s[:, 4] + (0 if mu_add is None else mu_add)
        d = 1 - mu * h
        u = d * s[:, 2] + acts[:, t, 0] * h; w = d * s[:, 3] + acts[:, t, 1] * h
        if vkick is not None and t in vkick: u = u + vkick[t][:, 0]; w = w + vkick[t][:, 1]
        x = s[:, 0] + u * h; y = s[:, 1] + w * h
        if pkick is not None and t in pkick: x = x + pkick[t][:, 0]; y = y + pkick[t][:, 1]
        col = np.zeros(N, bool)
        for _ in range(3):
            lo, hi = x < 0, x > 1; x = np.where(lo, -x, x); x = np.where(hi, 2 - x, x); u = np.where(lo | hi, -u, u); col |= lo | hi
            lo, hi = y < 0, y > 1; y = np.where(lo, -y, y); y = np.where(hi, 2 - y, y); w = np.where(lo | hi, -w, w); col |= lo | hi
        S[:, t + 1] = np.stack([x, y, u, w, s[:, 4]], -1); cols[:, t + 1] = col
    return S, cols


def observe(S):
    mask = ((S[..., 0] >= C.OCC_BAND[0]) & (S[..., 0] <= C.OCC_BAND[1])).astype(np.float64)
    return (S[..., :2] + NOISE) * (1 - mask[..., None]), mask


def per_vector(ev, n):
    v = np.zeros(n); v[:] = ev; return v


def make_family(fam, eps):
    """Returns dict of (states, actions) for base / violation / lawful, the event time and the window start."""
    base_S, base_c = ST.copy(), te['cols'].copy()
    sgn_y = np.where(ST[:, T0, 1] < 0.5, 1.0, -1.0)
    if fam == 'inertia':
        t_ev = np.full(N, T0)
        kick = np.zeros((N, 2)); kick[:, 1] = eps * sgn_y
        V, cv = simulate(ST[:, T0], ACT, T0, vkick={T0: kick})
        aL = ACT.copy(); aL[:, T0, 1] += eps * sgn_y / h
        L, cl = simulate(ST[:, T0], aL, T0)
        w0 = T0 + 1
    elif fam == 'occluder':
        occ = te['mask'].copy(); occ[:, :16] = 0; occ[:, 48:] = 0
        t_ev = np.where(occ.any(1), occ.argmax(1), -1)
        ok = t_ev > 0; te_ = np.where(ok, t_ev, 30)
        sg = np.where(ST[np.arange(N), te_, 1] < 0.5, 1.0, -1.0)
        # all episodes share code paths: kicks are per-episode times -> simulate per distinct event time
        V = ST.copy(); L = ST.copy(); cv = np.zeros((N, T), bool); cl = np.zeros((N, T), bool); aL = ACT.copy()
        for tt in np.unique(te_):
            sel = te_ == tt
            pk = np.zeros((N, 2)); pk[:, 1] = eps * sg * sel
            Vt, cvt = simulate(ST[:, tt - 1], ACT, tt - 1, pkick={tt - 1: pk})
            d = 1 - ST[:, tt - 1, 4] * h
            a2 = ACT.copy(); a2[:, tt - 1, 1] += sel * eps * sg / h ** 2; a2[:, tt, 1] -= sel * d * eps * sg / h ** 2
            Lt, clt = simulate(ST[:, tt - 1], a2, tt - 1)
            V[sel], L[sel], cv[sel], cl[sel], aL[sel] = Vt[sel], Lt[sel], cvt[sel], clt[sel], a2[sel]
        w0 = te_ + 1; t_ev = te_
        t_ev = np.where(ok, te_, -1)
    elif fam == 'friction':
        t_ev = np.full(N, T0)
        V, cv = simulate(ST[:, T0], ACT, T0, mu_add=np.full(N, eps))
        # lawful twin: a(t) -= eps * u(t) on the violation trajectory reproduces it under the ORIGINAL law
        aL = ACT.copy(); aL[:, T0:T - 1] -= eps * V[:, T0:T - 1, 2:4]
        L, cl = simulate(ST[:, T0], aL, T0)
        w0 = T0 + 1
    w0 = np.broadcast_to(w0, (N,)).copy()
    return dict(base=(base_S, ACT, base_c), viol=(V, ACT, cv), law=(L, aL, cl)), t_ev, w0


@torch.no_grad()
def rssm_cost(m, obs, mask, acts):
    hs = m.filter(C.to_t(obs), C.to_t(mask), C.to_t(acts))                      # h_0..h_{T-1}
    n, Tt, H = hs.shape
    prior = m.F(hs[:, :-1].reshape(-1, H), C.to_t(acts[:, :-1]).reshape(-1, 2)).reshape(n, Tt - 1, H)
    pred = m.dec(prior).numpy()                                                   # predictions of o_1..o_{T-1}
    c = np.zeros((n, Tt)); c[:, 1:] = ((obs[:, 1:] - pred) ** 2).sum(-1)
    return c


def kf_cost(obs, mask, acts, beta=1.0):
    _, ll = kf_run(obs, mask, beta * acts, ST[None, :, 0, 4])
    ll = ll[0]; c = np.zeros_like(ll); c[:, 1:] = -(ll[:, 1:] - ll[:, :-1]); c[:, 0] = -ll[:, 0]
    return c


BK = ['dprime_violation', 'dprime_lawful', 'excess_violation', 'excess_lawful', 'specificity', 'dprime_twin']
out = {}; SEL = {}
models = {s: A.load_models(s) for s in [0, 1, 2]}
for fam in ['inertia', 'occluder', 'friction']:
    K = K_WIN[fam]
    # select episodes on the largest violation: no wall contact from event-1 to window end in any variant
    var, t_ev, w0 = make_family(fam, max(EPS[fam]))
    sel = np.ones(N, bool)
    if fam == 'occluder': sel &= t_ev > 0
    sel &= (w0 + K <= T)
    win = np.zeros((N, T), bool)
    for i in range(N):
        if sel[i]: win[i, w0[i]:w0[i] + K] = True
    pre = win.copy()
    for i in range(N):
        if sel[i]: pre[i, max(w0[i] - 2, 0):w0[i]] = True
    for key in var: sel &= ~(var[key][2] & pre).any(1)
    obs_all = {k: observe(var[k][0]) for k in var}
    vis_common = win & np.all([obs_all[k][1] < 0.5 for k in var], 0)
    if fam == 'friction': sel &= (vis_common.sum(1) == K)          # whole window visible (equal Kalman gains)
    if fam == 'inertia': sel &= (vis_common.sum(1) == K)
    if fam == 'occluder': sel &= vis_common.sum(1) >= 4
    idx = np.where(sel)[0]; n = len(idx); SEL[fam] = idx
    print(fam, 'episodes', n, flush=True)
    rec = dict(n=n, window=K, eps=EPS[fam], levels={}, idx=idx.tolist())
    for eps in EPS[fam]:
        var, _, _ = make_family(fam, eps)
        obs = {k: observe(var[k][0]) for k in var}
        # sanity: twin observations identical to violation observations
        same = float(np.abs(obs['viol'][0] - obs['law'][0])[idx].max())
        S = {}
        def stat(cost):
            return {k: (cost[k] * vis_common)[idx].sum(1) for k in cost}
        for beta in [1.0, 0.86, 0.5, 0.0]:
            cost = {k: kf_cost(obs[k][0], obs[k][1], var[k][1], beta) for k in var}
            S[f'kf_beta{beta}'] = stat(cost)
        for s in [0, 1, 2]:
            for tag, m in models[s].items():
                cost = {k: rssm_cost(m, obs[k][0], obs[k][1], var[k][1]) for k in var}
                S[f's{s}_{tag}'] = stat(cost)
        lev = dict(twin_obs_max_abs_diff=same)
        for name, ss in S.items():
            r = CC.voe_summary(ss['viol'], ss['law'], ss['base'])
            lo, hi = pb.boot(lambda i, ss=ss: np.array([CC.voe_summary(ss['viol'][i], ss['law'][i], ss['base'][i])[k] for k in BK]), n, seed=1)
            r['ci95'] = {k: [float(a), float(b)] for k, a, b in zip(BK, lo, hi)}
            lev[name] = r
        # planted beta recovery: beta_hat = 1 - sqrt(excess_L(beta) / excess_L(0))
        e0 = lev['kf_beta0.0']['excess_lawful']
        lev['beta_recovery'] = {str(b): float(1 - np.sqrt(max(lev[f'kf_beta{b}']['excess_lawful'], 0) / e0)) for b in [1.0, 0.86, 0.5]}
        # trained across seeds (hierarchical bootstrap)
        for key in ['dprime_violation', 'specificity', 'dprime_twin']:
            fns = [lambda i, ss=S[f's{s}_trained'], key=key: CC.voe_summary(ss['viol'][i], ss['law'][i], ss['base'][i])[key] for s in [0, 1, 2]]
            lev[f'trained_across_seeds_{key}'] = pb.summarize_seeds([lev[f's{s}_trained'][key] for s in [0, 1, 2]], fns, [n] * 3, B=500)
        rec['levels'][str(eps)] = lev
        print(fam, eps, 'twin diff', same, {k: (round(v['dprime_violation'], 2), round(v['specificity'], 3)) for k, v in lev.items() if isinstance(v, dict) and 'specificity' in v},
              lev['beta_recovery'], flush=True)
    out[fam] = rec
json.dump(out, open(f'{pb.PARTS}/voe.json', 'w'), indent=1, default=float)

# ---- planted check without observation noise: the twin's excess surprise for a gain-beta Kalman filter must scale
#      exactly as (1-beta)^2 (linearity; identical gain sequences), so beta_hat = 1 - sqrt(ex(beta)/ex(0)) = beta.
NOISE[:] = 0.0
plant = {}
for fam in ['inertia', 'occluder']:
    K = K_WIN[fam]; eps = max(EPS[fam])
    var, t_ev, w0 = make_family(fam, eps)
    idx = np.array(out[fam].get('idx', []), int)
    obs = {k: observe(var[k][0]) for k in var}
    win = np.zeros((N, T), bool)
    for i in range(N):
        if w0[i] + K <= T: win[i, w0[i]:w0[i] + K] = True
    vis = win & np.all([obs[k][1] < 0.5 for k in var], 0)
    ex = {}
    for beta in [0.0, 0.5, 0.86, 1.0]:
        c = {k: kf_cost(obs[k][0], obs[k][1], var[k][1], beta) for k in ('base', 'law')}
        ex[beta] = ((c['law'] - c['base']) * vis)[SEL[fam]].sum(1)
    plant[fam] = {str(b): dict(beta_hat=float(1 - np.sqrt(max(ex[b].mean(), 0) / ex[0.0].mean())),
                               per_episode_ratio_max_dev=float(np.nanmax(np.abs(np.sqrt(np.clip(ex[b], 0, None) / ex[0.0]) - (1 - b)))))
                  for b in [0.5, 0.86, 1.0]}
    print('noise-free planted', fam, plant[fam], flush=True)
out['planted_noise_free'] = plant
json.dump(out, open(f'{pb.PARTS}/voe.json', 'w'), indent=1, default=float)
