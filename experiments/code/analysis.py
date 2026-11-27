"""All interpretability experiments (1-6) for one seed. Usage: python analysis.py SEED"""
import sys, time, pickle
import numpy as np, torch
from torch.func import jacrev, vmap
import common as C
from train import load_data

OUT = 'experiments/out'
import os; torch.set_num_threads(int(os.environ.get('THREADS', 2)))
VARS = ['x', 'y', 'u', 'w', 'mu']
T_MIN = 8            # burn-in before probing
TAU = 0.02           # IIA tolerance on Euclidean position error (table units)
K_ROLL = 16          # rollout horizon for edits / DAS / bound
K_IMAG = 32          # imagination horizon for exp 4
T0 = 24              # imagination start time
DT = C.DT
SCALE = 5.0          # must match training


# ---------------- ridge probe ----------------
class Ridge:
    """Affine ridge probe y = X w + b, alpha picked on a validation split (per target)."""
    def fit(self, X, Y, alphas=(1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000), rng=None):
        rng = rng or np.random.default_rng(0)
        n = len(X); perm = rng.permutation(n); va, tr = perm[: n // 5], perm[n // 5:]
        self.W = np.zeros((X.shape[1], Y.shape[1])); self.b = np.zeros(Y.shape[1]); self.alpha = []
        for j in range(Y.shape[1]):
            best = None
            for a in alphas:
                w, b = self._solve(X[tr], Y[tr, j], a)
                s = C.r2(Y[va, j], X[va] @ w + b)[0]
                if best is None or s > best[0]: best = (s, a)
            w, b = self._solve(X, Y[:, j], best[1])
            self.W[:, j] = w; self.b[j] = b; self.alpha.append(best[1])
        return self

    @staticmethod
    def _solve(X, y, a):
        mx, sx = X.mean(0), X.std(0) + 1e-8; my = y.mean()
        Z = (X - mx) / sx
        w = np.linalg.solve(Z.T @ Z + a * len(Z) * np.eye(Z.shape[1]), Z.T @ (y - my))
        w_raw = w / sx
        return w_raw, my - mx @ w_raw

    def predict(self, X):
        return X @ self.W + self.b


def flat(A, t_min=T_MIN):
    return A[:, t_min:].reshape(-1, A.shape[-1])


def load_models(seed):
    m = C.WorldModel(S=SCALE); m.load_state_dict(torch.load(f'{OUT}/model_trained_s{seed}.pt')); m.eval()
    u = C.WorldModel(S=SCALE); u.load_state_dict(torch.load(f'{OUT}/model_untrained_s{seed}.pt')); u.eval()
    for p in list(m.parameters()) + list(u.parameters()): p.requires_grad_(False)
    return {'trained': m, 'untrained': u}


@torch.no_grad()
def filt(model, d):
    return model.filter(C.to_t(d['obs']), C.to_t(d['mask']), C.to_t(d['actions'])).numpy()


def obs_feats(d):
    o = np.concatenate([d['obs'], d['mask'][..., None]], -1)          # (N,T,3)
    prev = np.concatenate([np.zeros_like(o[:, :1]), o[:, :-1]], 1)
    return o, np.concatenate([o, prev], -1)


# ---------------- Exp 1: present ----------------
def exp1(models, data, Hs, rng):
    res, probes = {}, {}
    tr, te = data['train'], data['test']
    ntr = 1500
    Ytr = flat(tr['states'][:ntr]); Yte = flat(te['states'])
    o1tr, o2tr = obs_feats({k: v[:ntr] for k, v in tr.items()}); o1te, o2te = obs_feats(te)
    feats = {'trained_h': (flat(Hs['trained']['train'][:ntr]), flat(Hs['trained']['test'])),
             'untrained_h': (flat(Hs['untrained']['train'][:ntr]), flat(Hs['untrained']['test'])),
             'last_obs': (flat(o1tr), flat(o1te)), 'last_two_obs': (flat(o2tr), flat(o2te))}
    occ_te = flat(te['mask'][..., None])[:, 0] > 0.5
    for name, (Xtr, Xte) in feats.items():
        p = Ridge().fit(Xtr, Ytr, rng=rng); probes[name] = p
        P = p.predict(Xte)
        res[name] = dict(r2=C.r2(Yte, P).tolist(), r2_visible=C.r2(Yte[~occ_te], P[~occ_te]).tolist(),
                         r2_occluded=C.r2(Yte[occ_te], P[occ_te]).tolist(), alpha=p.alpha)
    # selectivity (control tasks) for mu
    sel = {}
    mu_tr, mu_te = Ytr[:, 4], Yte[:, 4]
    # control A: per-episode shuffled mu labels
    def ep_shuffle(states, r):
        mu = states[:, 0, 4].copy(); r.shuffle(mu)
        return np.repeat(mu[:, None], states.shape[1], 1)[:, T_MIN:].reshape(-1)
    ctrlA_tr = ep_shuffle(tr['states'][:ntr], rng); ctrlA_te = ep_shuffle(te['states'], rng)
    # control B (Hewitt&Liang-style): label = fixed random function of the current position cell (8x8 grid)
    table = rng.uniform(*C.MU_TRAIN, (8, 8))
    def cell_lab(Y): ix = np.clip((Y[:, 0] * 8).astype(int), 0, 7); iy = np.clip((Y[:, 1] * 8).astype(int), 0, 7); return table[ix, iy]
    ctrlB_tr, ctrlB_te = cell_lab(Ytr), cell_lab(Yte)
    from sklearn.neural_network import MLPRegressor
    sub = rng.choice(len(Ytr), 20000, replace=False); subte = rng.choice(len(Yte), 10000, replace=False)
    for fname in ['trained_h', 'untrained_h']:
        Xtr, Xte = feats[fname]
        mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-8
        for task, (ytr, yte) in {'mu': (mu_tr, mu_te), 'ctrl_shuffle': (ctrlA_tr, ctrlA_te), 'ctrl_cell': (ctrlB_tr, ctrlB_te)}.items():
            p = Ridge().fit(Xtr, ytr[:, None], rng=rng)
            sel[f'{fname}/linear/{task}'] = C.r2(yte, p.predict(Xte)[:, 0])[0]
            mlp = MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=60, early_stopping=True, random_state=0)
            mlp.fit((Xtr[sub] - mx) / sx, ytr[sub])
            sel[f'{fname}/mlp/{task}'] = C.r2(yte[subte], mlp.predict((Xte[subte] - mx) / sx))[0]
        for pr in ['linear', 'mlp']:
            sel[f'{fname}/{pr}/selectivity_shuffle'] = sel[f'{fname}/{pr}/mu'] - sel[f'{fname}/{pr}/ctrl_shuffle']
            sel[f'{fname}/{pr}/selectivity_cell'] = sel[f'{fname}/{pr}/mu'] - sel[f'{fname}/{pr}/ctrl_cell']
    res['selectivity'] = {k: float(v) for k, v in sel.items()}
    return res, probes


# ---------------- Exp 2: used (probe-direction edits) ----------------
@torch.no_grad()
def decode_rollout(model, h, acts):
    return model.dec(model.imagine(C.to_t(h), C.to_t(acts))).numpy()


def exp2(models, data, Hs, probes, rng):
    m = models['trained']; te = data['test']; p = probes['trained_h']
    N = len(te['obs']); t0 = T0
    h = Hs['trained']['test'][:, t0]; s = te['states'][:, t0]; acts = te['actions'][:, t0:t0 + K_ROLL]
    base_pred = decode_rollout(m, h, acts)
    base_true, _ = C.rollout_np(s, acts)
    res, curves = {}, {}
    for var, j, mag in [('u', 2, 0.3), ('w', 3, 0.3), ('mu', 4, 0.4)]:
        if var == 'mu':
            delta = np.where(s[:, 4] < 1.25, mag, -mag)
        else:
            delta = rng.choice([-mag, mag], N)
        wv = p.W[:, j]; cur = h @ wv + p.b[j]; c = cur + delta
        edit = ((c - cur) / (wv @ wv))[:, None] * wv[None]           # E_c(z) - z
        h_edit = h + edit
        rnd = rng.normal(size=h.shape); rnd *= (np.linalg.norm(edit, axis=1) / np.linalg.norm(rnd, axis=1))[:, None]
        s_edit = s.copy(); s_edit[:, j] += delta
        true_edit, _ = C.rollout_np(s_edit, acts)
        dtrue = true_edit[..., :2] - base_true[..., :2]
        out = {}
        for kind, he in [('probe', h_edit), ('random', h + rnd)]:
            dpred = decode_rollout(m, he, acts) - base_pred
            err = ((dpred - dtrue) ** 2).sum((1, 2)); nrm = (dtrue ** 2).sum((1, 2))
            cos = (dpred * dtrue).sum((1, 2)) / (np.linalg.norm(dpred.reshape(N, -1), axis=1) * np.linalg.norm(dtrue.reshape(N, -1), axis=1) + 1e-12)
            # slope of dpred on dtrue (1 = correct magnitude)
            slope = (dpred * dtrue).sum() / (dtrue ** 2).sum()
            out[kind] = dict(agreement=float(1 - err.sum() / nrm.sum()), cosine=float(cos.mean()), slope=float(slope))
            curves[(var, kind)] = (np.linalg.norm(dpred, axis=-1).mean(0), np.linalg.norm(dpred - dtrue, axis=-1).mean(0))
            # off-target change in other probe readouts
            if kind == 'probe':
                Pd = (he @ p.W + p.b) - (h @ p.W + p.b)
                out[kind]['readout_change'] = {VARS[i]: float(np.abs(Pd[:, i]).mean()) for i in range(5)}
        curves[(var, 'true')] = (np.linalg.norm(dtrue, axis=-1).mean(0), None)
        out['edit_norm_mean'] = float(np.linalg.norm(edit, axis=1).mean()); out['h_norm_mean'] = float(np.linalg.norm(h, axis=1).mean())
        res[var] = out
    return res, curves


# ---------------- Exp 3: DAS ----------------
def make_pairs(d, n, rng, tmin=16, tmax=40):
    N = len(d['obs']); b = rng.integers(0, N, n); s = rng.integers(0, N, n)
    s = np.where(s == b, (s + 1) % N, s); t = rng.integers(tmin, tmax + 1, n)
    return b, s, t


def cf_targets(d, b, s, t, var):
    sb = d['states'][b, t].copy(); ss = d['states'][s, t]
    if var == 'vel': sb[:, 2:4] = ss[:, 2:4]
    else: sb[:, 4] = ss[:, 4]
    acts = np.stack([d['actions'][b[i], t[i]:t[i] + K_ROLL] for i in range(len(b))])
    traj, _ = C.rollout_np(sb, acts)
    fact, _ = C.rollout_np(d['states'][b, t], acts)
    return traj[..., :2], fact[..., :2], acts


class Rot(torch.nn.Module):
    def __init__(self, H):
        super().__init__()
        self.lin = torch.nn.utils.parametrizations.orthogonal(torch.nn.Linear(H, H, bias=False))
    def forward(self, hb, hs, k):
        R = self.lin.weight                    # rows = rotated basis
        rb, rs = hb @ R.T, hs @ R.T
        mix = torch.cat([rs[:, :k], rb[:, k:]], 1)
        return mix @ R


def das_eval(model, rot, hb, hs, k, acts, cf, fact):
    with torch.no_grad():
        hi = rot(C.to_t(hb), C.to_t(hs), k) if rot is not None else C.to_t(hb)
        pred = model.dec(model.imagine(hi, C.to_t(acts))).numpy()
    err = np.linalg.norm(pred - cf, axis=-1)                       # (n,K)
    inform = np.linalg.norm(fact - cf, axis=-1) > TAU              # pairs where swap changes the outcome
    iia = (err < TAU).mean(0)
    iia_inf = np.array([(err[inform[:, j], j] < TAU).mean() if inform[:, j].any() else np.nan for j in range(err.shape[1])])
    return dict(iia=iia.tolist(), iia_informative=iia_inf.tolist(), informative_frac=inform.mean(0).tolist(), mean_err=err.mean(0).tolist())


def exp3(models, data, Hs, rng, split_eval=('test', 'heldout')):
    res = {}
    K_TRAIN = 8
    for var, k in [('vel', 2), ('mu', 1)]:
        b, s, t = make_pairs(data['train'], 4000, rng)
        cf, fact, acts = cf_targets(data['train'], b, s, t, var)
        for mname, model in models.items():
            H = Hs[mname]['train']; hb, hs = H[b, t], H[s, t]
            torch.manual_seed(int(rng.integers(1 << 30)))
            rot = Rot(model.H); opt = torch.optim.Adam(rot.parameters(), lr=5e-3)
            HB, HS, A, CF = C.to_t(hb), C.to_t(hs), C.to_t(acts[:, :K_TRAIN]), C.to_t(cf[:, :K_TRAIN])
            for it in range(400):
                idx = torch.randint(0, len(HB), (256,))
                pred = model.dec(model.imagine(rot(HB[idx], HS[idx], k), A[idx]))
                loss = ((pred - CF[idx]) ** 2).sum(-1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            for split in split_eval:
                d = data[split]; b2, s2, t2 = make_pairs(d, 1500, rng)
                cf2, fact2, acts2 = cf_targets(d, b2, s2, t2, var)
                H2 = Hs[mname][split]
                r = dict(das=das_eval(model, rot, H2[b2, t2], H2[s2, t2], k, acts2, cf2, fact2),
                         no_intervention=das_eval(model, None, H2[b2, t2], None, k, acts2, cf2, fact2),
                         factual=das_eval(model, None, H2[b2, t2], None, k, acts2, fact2, fact2),
                         final_train_loss=float(loss.item()))
                # random (untrained) rotation control on the same model
                rr = Rot(model.H)
                r['random_rotation'] = das_eval(model, rr, H2[b2, t2], H2[s2, t2], k, acts2, cf2, fact2)
                res[f'{var}/{mname}/{split}'] = r
    return res


# ---------------- Exp 4: propagated ----------------
def exp4(models, data, Hs, probes, split='test'):
    d = data[split]; res = {}
    m = models['trained']; p = probes['trained_h']
    h0 = Hs['trained'][split][:, T0]; acts = d['actions'][:, T0:T0 + K_IMAG]
    with torch.no_grad(): him = m.imagine(C.to_t(h0), C.to_t(acts)).numpy()
    S = d['states'][:, T0 + 1:T0 + 1 + K_IMAG]
    P0 = p.predict(h0)
    r_im, r_pers, r_filt = [], [], []
    for k in range(K_IMAG):
        r_im.append(C.r2(S[:, k], p.predict(him[:, k])).tolist())
        r_pers.append(C.r2(S[:, k], P0).tolist())
        r_filt.append(C.r2(S[:, k], p.predict(Hs['trained'][split][:, T0 + 1 + k])).tolist())
    res['imagined'] = r_im; res['persistence'] = r_pers; res['filtered'] = r_filt
    # imagination starting inside the occluder (first occluded step in [16, 40])
    mk = d['mask'][:, 16:41]; has = mk.any(1); tt = 16 + mk.argmax(1)
    idx = np.where(has)[0]; K2 = 16
    h0o = Hs['trained'][split][idx, tt[idx]]
    acto = np.stack([d['actions'][i, tt[i]:tt[i] + K2] for i in idx])
    with torch.no_grad(): himo = m.imagine(C.to_t(h0o), C.to_t(acto)).numpy()
    So = np.stack([d['states'][i, tt[i] + 1:tt[i] + 1 + K2] for i in idx])
    res['occluded_start'] = dict(n=int(len(idx)), imagined=[C.r2(So[:, k], p.predict(himo[:, k])).tolist() for k in range(K2)],
                                 persistence=[C.r2(So[:, k], p.predict(h0o)).tolist() for k in range(K2)])
    return res


# ---------------- Exp 5: dynamics ----------------
def A_true(mu):
    c = 1 - mu * DT
    A = np.zeros((len(mu), 4, 4)); A[:, 0, 0] = A[:, 1, 1] = 1
    A[:, 0, 2] = A[:, 1, 3] = c * DT; A[:, 2, 2] = A[:, 3, 3] = c
    return A


def f_lin(s4, a, mu):  # true step without wall reflection, 4D
    c = (1 - mu * DT)[:, None]
    v = c * s4[:, 2:4] + a * DT
    return np.concatenate([s4[:, :2] + v * DT, v], 1)


def exp5(models, data, Hs, probes):
    res = {}
    d = data['test']; K = K_ROLL
    S = d['states']; acts = d['actions'][:, T0:T0 + K]
    nocol = ~d['cols'][:, T0 + 1:T0 + 1 + K].any(1)
    mus = np.linspace(*C.MU_TRAIN, 50); L_num = max(np.linalg.norm(A, 2) for A in A_true(mus))
    L = 1 + DT
    res['L_used'] = L; res['L_numeric_max_opnorm'] = float(L_num); res['frac_collision_free_windows'] = float(nocol.mean())
    for mname, model in models.items():
        p = probes['trained_h' if mname == 'trained' else 'untrained_h']
        W, b = p.W[:, :4], p.b[:4]
        h0 = Hs[mname]['test'][:, T0]
        with torch.no_grad():
            him = model.imagine(C.to_t(h0), C.to_t(acts)).numpy()
            dec = model.dec(C.to_t(him)).numpy()
        hall = np.concatenate([h0[:, None], him], 1)            # k = 0..K
        phi = hall @ W + b
        strue = S[:, T0:T0 + K + 1, :4]
        e = np.linalg.norm(phi - strue, axis=-1)                 # (N, K+1)
        mu = S[:, 0, 4]
        delta = np.stack([np.linalg.norm(phi[:, k + 1] - f_lin(phi[:, k], acts[:, k], mu), axis=1) for k in range(K)], 1)
        dec_err = np.linalg.norm(dec - S[:, T0 + 1:T0 + 1 + K, :2], axis=-1)
        sel = nocol
        e_m = e[sel].mean(0); dlt = delta[sel].mean(0); dbar = dlt.max()
        bound = np.array([L ** k * e_m[0] + dbar * sum(L ** j for j in range(k)) for k in range(K + 1)])
        # per-trajectory bound with trajectory-wise sup defect
        dmax = np.maximum.accumulate(delta, 1)
        Bt = np.stack([L ** k * e[:, 0] + (dmax[:, k - 1] if k > 0 else 0) * sum(L ** j for j in range(k)) for k in range(K + 1)], 1)
        res[mname] = dict(e_k_nocol=e_m.tolist(), e_k_all=e.mean(0).tolist(), e_k_col=e[~sel].mean(0).tolist(),
                          delta_mean_per_k=dlt.tolist(), delta_bar=float(dbar), delta_p95=float(np.percentile(delta[sel], 95)),
                          bound_mean=bound.tolist(), bound_tightness=(e_m / bound).tolist(),
                          per_traj_bound_holds_frac_nocol=float((e[sel] <= Bt[sel] + 1e-9).mean()),
                          per_traj_bound_holds_frac_col=float((e[~sel] <= Bt[~sel] + 1e-9).mean()),
                          decoded_pos_err_nocol=dec_err[sel].mean(0).tolist(), decoded_pos_err_all=dec_err.mean(0).tolist())
        # Jacobian commutation residual at filtered states (collision-free next step)
        idx = np.where(~d['cols'][:, T0 + 1])[0][:300]
        hh = C.to_t(Hs[mname]['test'][idx, T0]); aa = C.to_t(d['actions'][idx, T0])
        JF = vmap(jacrev(lambda h, a: model.F(h[None], a[None])[0]))(hh, aa).numpy()   # (n,64,64)
        At = A_true(S[idx, 0, 4])
        Wt = W.T                                                                      # (4,64)
        lhs = Wt[None] @ JF; rhs = At @ Wt[None]
        resid = np.linalg.norm(lhs - rhs, axis=(1, 2)) / np.linalg.norm(rhs, axis=(1, 2))
        res[mname]['commutation_residual_mean'] = float(resid.mean()); res[mname]['commutation_residual_median'] = float(np.median(resid))
        # Lyapunov exponents (Benettin / QR) of learned transition along long imagined trajectories
        rng = np.random.default_rng(7); n, TL, burn, m = 64, 300, 50, 5
        h = C.to_t(Hs[mname]['test'][:n, T0]); a_long = C.to_t(C.gen_actions(rng, n, TL))
        Q = torch.linalg.qr(torch.randn(n, model.H, m))[0]; logs = torch.zeros(n, m)
        jf = vmap(jacrev(lambda h, a: model.F(h[None], a[None])[0]))
        for t in range(TL):
            J = jf(h, a_long[:, t])
            with torch.no_grad(): h = model.F(h, a_long[:, t])
            Q, R = torch.linalg.qr(J @ Q)
            if t >= burn: logs += torch.log(torch.abs(torch.diagonal(R, dim1=1, dim2=2)) + 1e-30)
        lam = (logs / ((TL - burn) * DT)).numpy()
        res[mname]['lyapunov_spectrum_per_s'] = lam.mean(0).tolist(); res[mname]['lyapunov_leading_std_over_traj'] = float(lam[:, 0].std())
    # true system along true trajectories (same actions), piecewise Jacobians incl. reflections
    s = S[:n, T0].copy(); a_np = a_long.numpy(); Q = np.linalg.qr(np.random.default_rng(1).normal(size=(n, 4, 4)))[0]; logs = np.zeros((n, 4))
    for t in range(TL):
        J = A_true(s[:, 4]); s_next, _ = C.step_np(s, a_np[:, t])
        # reflection flips sign of the reflected coordinate pair: detect via sign change of velocity not explained by dynamics
        pre = f_lin(s[:, :4], a_np[:, t], s[:, 4])
        flipx = np.sign(pre[:, 2]) != np.sign(s_next[:, 2]); flipy = np.sign(pre[:, 3]) != np.sign(s_next[:, 3])
        Rf = np.ones((n, 4)); Rf[flipx, 0] = Rf[flipx, 2] = -1; Rf[flipy, 1] = Rf[flipy, 3] = -1
        J = Rf[:, :, None] * J
        Q, R = np.linalg.qr(J @ Q)
        if t >= burn: logs += np.log(np.abs(np.diagonal(R, axis1=1, axis2=2)))
        s = s_next
    lam = logs / ((TL - burn) * DT)
    res['true'] = dict(lyapunov_spectrum_per_s=lam.mean(0).tolist(), expected=[0, 0, '-mean(mu)', '-mean(mu)'], mean_mu=float(S[:n, 0, 4].mean()))
    return res


# ---------------- Exp 6b: adversarial ----------------
def exp6_adv(models, data, probes, rng):
    m = models['trained']; p = probes['trained_h']; d = data['test']
    t, Wn = 32, 16
    sel = np.where(~d['cols'][:, t + 1])[0][:400]
    obs = C.to_t(d['obs'][sel, :t + 1]); mask = C.to_t(d['mask'][sel, :t + 1]); acts = C.to_t(d['actions'][sel, :t + 1])
    W = C.to_t(p.W[:, :2]); b = C.to_t(p.b[:2])
    pos_t = C.to_t(d['states'][sel, t, :2]); pos_next = C.to_t(d['states'][sel, t + 1, :2])
    win = torch.zeros_like(obs); win[:, t - Wn + 1:] = 1; win = win * (1 - mask[..., None])   # perturb visible obs in window
    def metrics(o):
        with torch.no_grad():
            h = m.filter(o, mask, acts)[:, -1]
            probe_err = torch.linalg.norm(h @ W + b - pos_t, dim=1)
            pred_err = torch.linalg.norm(m.dec(m.F(h, acts[:, -1])) - pos_next, dim=1)
        return probe_err.mean().item(), pred_err.mean().item()
    res = {'clean': metrics(obs)}
    for eps in [0.005, 0.01, 0.02, 0.04]:
        rnd = obs + eps * torch.sign(torch.randn_like(obs)) * win
        delta = torch.zeros_like(obs, requires_grad=True)
        for it in range(20):
            h = m.filter(obs + delta * win, mask, acts)[:, -1]
            loss = ((h @ W + b - pos_t) ** 2).sum()
            g, = torch.autograd.grad(loss, delta)
            with torch.no_grad(): delta += (eps / 4) * g.sign(); delta.clamp_(-eps, eps)
        res[f'eps={eps}'] = dict(random=metrics(rnd), pgd=metrics(obs + delta.detach() * win))
    return res


def main(seed):
    t_start = time.time(); data = load_data(); rng = np.random.default_rng(100 + seed)
    models = load_models(seed)
    Hs = {mn: {sp: filt(mo, data[sp]) for sp in ['train', 'test', 'heldout']} for mn, mo in models.items()}
    R = {}; timing = {}
    t = time.time(); R['exp1'], probes = exp1(models, data, Hs, rng); timing['exp1'] = time.time() - t; print('exp1', timing['exp1'], flush=True)
    t = time.time(); R['exp2'], curves2 = exp2(models, data, Hs, probes, rng); timing['exp2'] = time.time() - t; print('exp2', flush=True)
    t = time.time(); R['exp3'] = exp3(models, data, Hs, rng); timing['exp3'] = time.time() - t; print('exp3', timing['exp3'], flush=True)
    t = time.time(); R['exp4'] = exp4(models, data, Hs, probes); timing['exp4'] = time.time() - t; print('exp4', flush=True)
    t = time.time(); R['exp5'] = exp5(models, data, Hs, probes); timing['exp5'] = time.time() - t; print('exp5', timing['exp5'], flush=True)
    t = time.time()
    # Exp 6: held-out mu. (1) probes trained held-in, applied held-out; and refit on held-out halves
    ho = data['heldout']; Yho = flat(ho['states']); n2 = len(ho['obs']) // 2
    r6 = {}
    for fname, mn in [('trained_h', 'trained'), ('untrained_h', 'untrained')]:
        X = flat(Hs[mn]['heldout'])
        r6[f'{fname}/transfer_r2'] = C.r2(Yho, probes[fname].predict(X)).tolist()
        Xa, Xb = flat(Hs[mn]['heldout'][:n2]), flat(Hs[mn]['heldout'][n2:])
        pr = Ridge().fit(Xa, flat(ho['states'][:n2]), rng=rng)
        r6[f'{fname}/refit_r2'] = C.r2(flat(ho['states'][n2:]), pr.predict(Xb)).tolist()
        r6[f'{fname}/mu_pred_mean_heldout'] = float(probes[fname].predict(X)[:, 4].mean())
    for fname, fn in [('last_obs', 0), ('last_two_obs', 1)]:
        r6[f'{fname}/transfer_r2'] = C.r2(Yho, probes[fname].predict(flat(obs_feats(ho)[fn]))).tolist()
    # model's own one-step prediction error in- vs out-of-distribution
    m = models['trained']
    for sp in ['test', 'heldout']:
        d = data[sp]; h = C.to_t(Hs['trained'][sp][:, T_MIN:-1].reshape(-1, 64)); a = C.to_t(d['actions'][:, T_MIN:-1].reshape(-1, 2))
        with torch.no_grad(): pred = m.dec(m.F(h, a)).numpy()
        tgt = d['states'][:, T_MIN + 1:, :2].reshape(-1, 2)
        r6[f'one_step_pos_rmse/{sp}'] = float(np.sqrt(((pred - tgt) ** 2).sum(1).mean()))
    R['exp6'] = dict(probes=r6, exp4_heldout=exp4(models, data, Hs, probes, split='heldout'), adversarial=exp6_adv(models, data, probes, rng))
    timing['exp6'] = time.time() - t; timing['total'] = time.time() - t_start
    R['timing_s'] = timing
    pickle.dump(dict(R=R, curves2=curves2), open(f'{OUT}/seed{seed}.pkl', 'wb'))
    print('done', timing, flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
