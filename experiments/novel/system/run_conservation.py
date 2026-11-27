"""Method 3 on PushBall: imagined conservation and dissipation audit (Noether audit), horizon-resolved.
Coasting (zero-action) imagination for KC=40 steps from the filtered state at T0 in {16, 24}; gate: the true coasting
path stays >= 0.05 from every wall. Same estimators on the simulator, on planted simulators and on the models."""
import json
from common_sys import *

T0S, KC = (16, 24), 40
WINDOWS = [(1, 10), (10, 20), (20, 30), (30, 40)]
HORIZONS = [1, 3, 5, 10, 15, 20, 25, 30, 35]
TOL = 0.02


def gated(ep, T0):
    S0 = ep['states'][:, T0]; St, _ = C.rollout_np(S0, np.zeros((len(S0), KC, 2)))
    ok = (wall_dist(St[..., :2]) > 0.05).all(1) & (wall_dist(S0[:, :2]) > 0.05)
    return np.where(ok)[0]


def sim_positions(s0, schedule):
    """Planted coasting simulators: mu_k = schedule(mu, k)."""
    x = s0[:, :2].copy(); v = s0[:, 2:4].copy(); mu = s0[:, 4]; P = [x.copy()]
    for k in range(KC):
        v = (1 - schedule(mu, k)[:, None] * DT) * v; x = x + DT * v; P.append(x.copy())
    return np.stack(P, 1)


SIMS = {'world': lambda mu, k: mu, 'undamped': lambda mu, k: 0 * mu, 'half_friction': lambda mu, k: 0.5 * mu,
        'stops_after_16': lambda mu, k: mu * (k < 16)}


@torch.no_grad()
def model_positions(m, ep, idx, T0):
    h = filtered(m, ep, idx, T0)
    P = m.dec(m.imagine(h, torch.zeros(len(idx), KC, 2))).numpy(); p0 = m.dec(h).numpy()
    return np.concatenate([p0[:, None], P], 1)


def audit(P):
    """P (N, KC+1, 2) -> per-start arrays."""
    V = np.diff(P, axis=1) / DT                         # v_1..v_KC
    r = Cn.speed_ratio_by_horizon(P)                    # r[:, k-1] = |v_{k+1}|/|v_k|
    sp = np.linalg.norm(V, axis=-1); r = np.where(sp[:, :-1] >= 1e-3, r, np.nan)   # excitation gate (speed >= 1e-3)
    rec = {f'ratio_k{k}': r[:, k - 1] for k in HORIZONS}
    rec['retained_speed_k39'] = np.linalg.norm(V[:, -1], axis=1) / np.linalg.norm(V[:, 0], axis=1)
    rec['_V'] = V
    return rec


def collect(get_P, ep, name):
    recs, eps = [], []
    for T0 in T0S:
        idx = gated(ep, T0); P = get_P(idx, T0); rec = audit(P); rec['mu_true'] = ep['states'][idx, T0, 4]
        recs.append(rec); eps.append(idx)
    rec = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
    return rec, np.concatenate(eps)


def pooled(rec, g, B=300, seed=0):
    """Pooled velocity-sector audit per window with a cluster (episode) bootstrap (refit on each resample)."""
    V = rec['_V']; S = {}; rng = np.random.default_rng(seed); ug, inv = np.unique(g, return_inverse=True)
    for (a, b) in WINDOWS:
        base = Cn.pooled_velocity_audit(V, a - 1, b - 1, tol=TOL)
        res = dict(ok=base['ok'], n_used=base['n_used'])
        if base['ok']:
            bs = []
            for _ in range(B):
                cnt = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[inv].astype(float)
                r = Cn.pooled_velocity_audit(V, a - 1, b - 1, tol=TOL, w=cnt)
                if r['ok']: bs.append([r['count'], r['min_sv'], r['eig2'][0], r['eig2'][1], float(r['definite'])])
            bs = np.array(bs)
            res.update(count=base['count'], definite=base['definite'], definite_boot_frac=float(bs[:, 4].mean()), min_sv=base['min_sv'], eig2=base['eig2'], r2=base['r2'],
                       count_boot_frac_ge1=float((bs[:, 0] >= 1).mean()), min_sv_ci=np.percentile(bs[:, 1], [2.5, 97.5]).tolist(),
                       eig2_max_ci=np.percentile(bs[:, 2], [2.5, 97.5]).tolist(),
                       mu_implied_least_dissipated=float((1 - np.sqrt(base['eig2'][0])) / DT))
        else:
            res['reason'] = base.get('reason')
        S[f'w{a}_{b}'] = res
    return S


def summary(rec, g):
    S = {'pooled': pooled(rec, g)}
    for k, v in rec.items():
        if k.startswith('_'): continue
        S[k] = boot_cluster(v, g, np.nanmedian)
    return S


if __name__ == '__main__':
    out = dict(T0S=T0S, KC=KC, windows=WINDOWS, tol=TOL, simulators={}, models={})
    raw = {}
    te = split('test')
    for nm, sch in SIMS.items():
        rec, g = collect(lambda idx, T0: sim_positions(te['states'][idx, T0], sch), te, nm)
        out['simulators'][nm] = summary(rec, g); out['simulators'][nm]['n'] = int(len(g)); raw[nm] = (rec, g)
        print(nm, len(g), {k: np.round(out['simulators'][nm][k][0], 3) for k in ['ratio_k5', 'ratio_k20', 'ratio_k30']}, {w: (p.get('count'), p.get('definite'), np.round(p.get('min_sv', np.nan), 3)) for w, p in out['simulators'][nm]['pooled'].items()}, flush=True)
    for name, path in model_paths_all().items():
        m = load(path); ep = data_for(name, 'test')
        rec, g = collect(lambda idx, T0: model_positions(m, ep, idx, T0), ep, name)
        out['models'][name] = summary(rec, g); out['models'][name]['n'] = int(len(g)); raw[name] = (rec, g)
        print(name, len(g), {k: np.round(out['models'][name][k][0], 3) for k in ['ratio_k5', 'ratio_k20', 'ratio_k30', 'retained_speed_k39']}, {w: (p.get('count'), p.get('definite'), np.round(p.get('min_sv', np.nan), 3)) for w, p in out['models'][name]['pooled'].items()}, flush=True)
    H = {}
    for k in [f'ratio_k{k}' for k in HORIZONS] + ['retained_speed_k39']:
        H[k] = two_level_cluster([raw[f'trained_s{s}'][0][k] for s in range(3)], [raw[f'trained_s{s}'][1] for s in range(3)], np.nanmedian)
    out['across_seeds'] = H
    np.savez_compressed(f'{OUT}/novel_system_parts/conservation_raw.npz', **{f'{n}|{k}': v for n, (r, g) in raw.items() for k, v in list(r.items()) + [('episode', g)] if not k.startswith('_')})
    json.dump(out, open(f'{OUT}/novel_system_parts/conservation.json', 'w'), indent=1)
    print(json.dumps(H, indent=0))
